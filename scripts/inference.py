"""
scripts/inference.py

ref 영상 얼굴/립이 자연스럽게 움직이면서 새 오디오로 립싱크

사용법:
    CUDA_VISIBLE_DEVICES=2 nohup python3 -u scripts/inference.py \
        --ref_dir   /media/HDD/ihjung/HDTF/processed/WDA_HillaryClinton_000 \
        --audio_dir /media/HDD/ihjung/HDTF/processed/WRA_ShelleyMooreCapito0_000 \
        --ckpt      results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt \
        --device    cuda:0 > /dev/null 2>&1 &

저장:
    results/inference_out/
    ├── inference.log
    ├── {ref}_{audio}_lip.mp4
    ├── {ref}_{audio}_face.mp4
    └── {ref}_{audio}_combined.mp4
"""

import sys
import argparse
import logging
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, "/home/ihjung/2026/ADLip2")
import scipy.io.wavfile as wavfile

SILENCE_THRESHOLD = 200  # 에너지 threshold

def get_silence_mask(audio_dir, n_frames, fps=25):
    """프레임별 무음 여부 반환 [n_frames] bool"""
    wav_path = Path(audio_dir) / "audio.wav"
    if not wav_path.exists():
        return None
    sr, audio = wavfile.read(str(wav_path))
    audio = audio.astype(float)
    hop = sr // fps
    mask = []
    for i in range(n_frames):
        seg = audio[i*hop:(i+1)*hop]
        energy = abs(seg).mean() if len(seg) > 0 else 0
        mask.append(energy < SILENCE_THRESHOLD)
    return mask
from utils.blend_utils import paste_lips_to_face_blended

from models.vae_wrapper import VAEWrapper
from models.generator   import TemporalLipGenerator

N_FRAMES   = 16
VIDEO_FPS  = 25
LIP_SIZE   = 96
FACE_SIZE  = 256
AUDIO_HALF = 2
ENCODE_BATCH = 64   # VAE encode 배치 크기


# ── 오디오 window ─────────────────────────────────────────────────
def get_audio_windows(af: np.ndarray, start: int, n: int, device) -> torch.Tensor:
    windows = []
    for i in range(N_FRAMES):
        idx  = min(start + i, n - 1)
        idxs = np.clip(np.arange(idx - AUDIO_HALF, idx + AUDIO_HALF + 1), 0, n - 1)
        windows.append(af[idxs])
    return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(0).to(device)


# ── 이미지 로드 헬퍼 ──────────────────────────────────────────────
def read_img(path: Path, size: int) -> torch.Tensor:
    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    return torch.tensor(img).permute(2,0,1).float() / 127.5 - 1.0


def load_face_window(face_paths: list, start: int, n: int, device) -> torch.Tensor:
    imgs = []
    for i in range(N_FRAMES):
        idx = min(start + i, n - 1)
        imgs.append(read_img(face_paths[idx], FACE_SIZE))
    return torch.stack(imgs).to(device)  # [16, 3, 256, 256]


# ── VAE decode ────────────────────────────────────────────────────
def decode_seq(vae, z: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = z.shape
    imgs = vae.decode(z.reshape(b * t, c, h, w))
    return imgs.reshape(b, t, *imgs.shape[1:])


# ── 립 → 풀페이스 paste ───────────────────────────────────────────
def paste_to_full_face(
    face_frames: torch.Tensor,  # [16, 3, 256, 256]
    pred_lips:   torch.Tensor,  # [16, 3, 96, 96]
    lip_meta:    np.ndarray,    # [16, 6]
) -> torch.Tensor:
    result = face_frames.clone()
    for f in range(N_FRAMES):
        valid, _, x1, y1, x2, y2 = lip_meta[f].tolist()
        if valid != 1:
            continue
        x1i = max(0,   min(255, int(x1)))
        x2i = max(1,   min(256, int(x2)))
        y1i = max(0,   min(255, int(y1)))
        y2i = max(1,   min(256, int(y2)))
        if y2i <= y1i or x2i <= x1i:
            continue
        resized = F.interpolate(
            pred_lips[f:f+1],
            size=(y2i - y1i, x2i - x1i),
            mode="bilinear", align_corners=False,
        )[0]
        result[f, :, y1i:y2i, x1i:x2i] = resized
    return result


def to_uint8(t: torch.Tensor) -> np.ndarray:
    return ((t.clamp(-1, 1) + 1) / 2 * 255).permute(1,2,0).cpu().numpy().astype(np.uint8)


# ── 영상 저장 + 오디오 mux ────────────────────────────────────────
def write_silent(frames: list, path: Path, W: int, H: int):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(path), fourcc, VIDEO_FPS, (W, H))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def mux_audio(silent: Path, wav: Path, out_path: Path, info_fn) -> bool:
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent),
        "-i", str(wav),
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        info_fn(f"  [ffmpeg 오류] {e.stderr.decode()[:200]}")
        return False


# ── 메인 ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir",   required=True)
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--cfg",    default="/home/ihjung/2026/ADLip2/configs/train_syncnet.yaml")
    parser.add_argument("--ckpt",   default="/home/ihjung/2026/ADLip2/results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out",    default="/home/ihjung/2026/ADLip2/results/inference_out")
    args = parser.parse_args()

    cfg       = OmegaConf.load(args.cfg)
    device    = torch.device(args.device)
    ref_dir   = Path(args.ref_dir)
    audio_dir = Path(args.audio_dir)
    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(out_dir / "inference.log"),
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    def info(msg):
        print(msg, flush=True)
        logger.info(msg)

    info(f"ref   : {ref_dir.name}")
    info(f"audio : {audio_dir.name}")
    info(f"ckpt  : {args.ckpt}")

    # ── VAE ──────────────────────────────────────────────────────
    info("VAE 로드...")
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1, 3, LIP_SIZE, LIP_SIZE).to(device))
        _, C, H, W = z_dummy.shape
    info(f"latent: {z_dummy.shape}")

    # ── Generator ────────────────────────────────────────────────
    info("Generator 로드...")
    model = TemporalLipGenerator(
        latent_dim=C, spatial_len=H*W, audio_in=384,
        audio_len=cfg.model.audio_len, n_frames=N_FRAMES,
        dim=cfg.model.dim, num_heads=cfg.model.num_heads,
        spatial_layers=cfg.model.spatial_layers,
        temporal_layers=cfg.model.temporal_layers,
        ffn_dim_ratio=cfg.model.ffn_dim_ratio,
        dropout=cfg.model.dropout, alpha=cfg.model.alpha,
    ).to(device)

    raw = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd  = raw["model"] if "model" in raw else raw
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    info(f"checkpoint loaded | missing={len(missing)} unexpected={len(unexpected)}")
    ref_scale = cfg.model.get("ref_scale", 1.0)

    # ── ref 데이터 준비 ───────────────────────────────────────────
    lip_paths  = sorted((ref_dir / "frames").glob("*.png"))
    face_paths = sorted((ref_dir / "face_frames").glob("*.png"))
    ref_meta   = np.load(str(ref_dir / "lip_meta.npy"))   # [T, 6]
    n_ref      = min(len(lip_paths), len(face_paths), len(ref_meta))
    info(f"ref 프레임 수: {n_ref}")

    # ── ref 립 전체 VAE encode → 캐시 ────────────────────────────
    # [n_ref, C, H, W] on CPU  (메모리: n_ref * 4 * 12 * 12 * 4byte ≈ 수MB)
    info("ref 립 전체 VAE encode 중 (캐시)...")
    all_z_ref = []
    with torch.no_grad():
        for i in range(0, n_ref, ENCODE_BATCH):
            batch = []
            for j in range(i, min(i + ENCODE_BATCH, n_ref)):
                batch.append(read_img(lip_paths[j], LIP_SIZE))
            batch = torch.stack(batch).to(device)   # [B, 3, 96, 96]
            z     = vae.encode(batch)               # [B, C, H, W]
            all_z_ref.append(z.cpu())
            if i % 500 == 0:
                info(f"  {i}/{n_ref}...")

    all_z_ref = torch.cat(all_z_ref, dim=0)  # [n_ref, C, H, W]
    info(f"z_ref 캐시 완료: {all_z_ref.shape}")

    # ── 오디오 데이터 ─────────────────────────────────────────────
    audio_feature = np.load(str(audio_dir / "audio_feature.npy"))  # [T, 384]
    wav_path      = audio_dir / "audio.wav"
    n_audio       = len(audio_feature)
    info(f"오디오: {n_audio}프레임 ({n_audio / VIDEO_FPS:.1f}s)")

    if not wav_path.exists():
        info("  경고: audio.wav 없음 → 무음 저장")
        wav_path = None

    # ── 슬라이딩 윈도우 inference ────────────────────────────────
    n_windows       = (n_audio - N_FRAMES) // N_FRAMES + 1
    # ref가 audio보다 짧으면 loop
    n_ref_usable    = max(1, n_ref - N_FRAMES)

    info(f"총 {n_windows}개 윈도우 inference 시작...")

    all_lip_frames  = []
    all_face_frames = []

    with torch.no_grad():
        for win_idx in range(n_windows):
            t_audio = win_idx * N_FRAMES          # 오디오 프레임 시작
            t_ref   = (win_idx * N_FRAMES) % n_ref_usable  # ref 프레임 시작 (loop)

            # z_ref: 캐시에서 슬라이스
            z_window = all_z_ref[t_ref : t_ref + N_FRAMES].to(device)
            z_ref    = z_window.unsqueeze(0) * ref_scale  # [1, 16, C, H, W]

            # 오디오
            audios = get_audio_windows(audio_feature, t_audio, n_audio, device)

            # inference
            z_out, _ = model(z_ref, audios)
            pred      = decode_seq(vae, z_out)[0]   # [16, 3, 96, 96]

            # face + lip_meta (t_ref 기준)
            face_frs  = load_face_window(face_paths, t_ref, n_ref, device)
            lip_meta  = ref_meta[t_ref : t_ref + N_FRAMES]  # [16, 6]

            pasted = paste_to_full_face(face_frs, pred, lip_meta)

            for f in range(N_FRAMES):
                all_lip_frames.append(to_uint8(pred[f]))
                all_face_frames.append(to_uint8(pasted[f]))

            if win_idx % 50 == 0:
                info(f"  [{win_idx}/{n_windows}] t_audio={t_audio} t_ref={t_ref}")

    total = len(all_lip_frames)
    info(f"생성 완료: {total}프레임 ({total / VIDEO_FPS:.1f}s)")

    # ── 저장 ─────────────────────────────────────────────────────
    stem = f"{ref_dir.name[:20]}_{audio_dir.name[:20]}"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        # lip
        lip_silent = tmp / "lip.mp4"
        write_silent(all_lip_frames, lip_silent, LIP_SIZE, LIP_SIZE)

        # face
        face_silent = tmp / "face.mp4"
        write_silent(all_face_frames, face_silent, FACE_SIZE, FACE_SIZE)

        # combined (좌: 립 upscale / 우: 얼굴)
        comb_silent = tmp / "combined.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        comb_w = cv2.VideoWriter(
            str(comb_silent), fourcc, VIDEO_FPS, (FACE_SIZE * 2, FACE_SIZE)
        )
        for lip, face in zip(all_lip_frames, all_face_frames):
            lip_up   = cv2.resize(lip, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LANCZOS4)
            combined = np.concatenate([lip_up, face], axis=1)
            comb_w.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        comb_w.release()

        # 오디오 mux
        for silent, suffix in [
            (lip_silent,  "_lip.mp4"),
            (face_silent, "_face.mp4"),
            (comb_silent, "_combined.mp4"),
        ]:
            out_path = out_dir / f"{stem}{suffix}"
            if wav_path:
                ok = mux_audio(silent, wav_path, out_path, info)
                if not ok:
                    import shutil; shutil.copy(silent, out_path)
            else:
                import shutil; shutil.copy(silent, out_path)
            info(f"saved: {out_path.name}")

    info(f"\n완료. 저장 위치: {out_dir}")


if __name__ == "__main__":
    main()