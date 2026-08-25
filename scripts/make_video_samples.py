"""
scripts/make_video_samples.py

사용법:
    CUDA_VISIBLE_DEVICES=2 nohup python3 -u scripts/make_video_samples.py \
        --ckpt results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt \
        --device cuda:0 > /dev/null 2>&1 &

로그:
    results/video_check/make_video.log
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

from models.vae_wrapper import VAEWrapper
from models.generator   import TemporalLipGenerator

# ── 상수 ─────────────────────────────────────────────────────────
N_FRAMES    = 16
VIDEO_FPS   = 10        # 느리게 재생
ORIG_FPS    = 25        # 원본 영상 fps (오디오 타이밍용)
LOOP        = 5         # 반복 횟수
LIP_SIZE    = 96
FACE_SIZE   = 256
AUDIO_HALF  = 2

SAMPLES = [
    ("WDA_HillaryClinton_000", 68,  648, 826, "Clinton"),
    ("RD_Radio5_000",          660, 6,   608, "Radio5"),
    ("RD_Radio27_000",         1,   13,  131, "Radio27"),
]


# ── 데이터 로드 ───────────────────────────────────────────────────
def load_lip_window(frame_dir: Path, start: int, n: int, device) -> torch.Tensor:
    imgs = []
    for i in range(N_FRAMES):
        idx = min(start + i, n - 1)
        img = cv2.imread(str(frame_dir / f"{idx:05d}.png"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (LIP_SIZE, LIP_SIZE))
        imgs.append(torch.tensor(img).permute(2,0,1).float() / 127.5 - 1.0)
    return torch.stack(imgs).unsqueeze(0).to(device)


def load_face_window(face_dir: Path, start: int, n: int, device) -> torch.Tensor:
    imgs = []
    for i in range(N_FRAMES):
        idx = min(start + i, n - 1)
        img = cv2.imread(str(face_dir / f"{idx:05d}.png"))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (FACE_SIZE, FACE_SIZE))
        imgs.append(torch.tensor(img).permute(2,0,1).float() / 127.5 - 1.0)
    return torch.stack(imgs).to(device)


def get_audio_windows(af: np.ndarray, start: int, n: int, device) -> torch.Tensor:
    windows = []
    for i in range(N_FRAMES):
        idx  = min(start + i, n - 1)
        idxs = np.clip(np.arange(idx - AUDIO_HALF, idx + AUDIO_HALF + 1), 0, n - 1)
        windows.append(af[idxs])
    return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(0).to(device)


# ── VAE encode/decode ─────────────────────────────────────────────
def encode_seq(vae, lips: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = lips.shape
    z = vae.encode(lips.reshape(b * t, c, h, w))
    return z.reshape(b, t, *z.shape[1:])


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


# ── 무음 mp4 저장 ─────────────────────────────────────────────────
def write_silent_mp4(
    lip_frames:  list,
    face_frames: list,
    path: Path,
    label: str = "",
):
    """좌: 립크롭(upscale) / 우: 풀페이스 → [256, 512, 3]"""
    H      = FACE_SIZE
    lip_up = [cv2.resize(f, (H, H), interpolation=cv2.INTER_NEAREST) for f in lip_frames]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(path), fourcc, VIDEO_FPS, (H * 2, H))

    for _ in range(LOOP):
        for lip, face in zip(lip_up, face_frames):
            frame = np.concatenate([lip, face], axis=1).copy()
            if label:
                cv2.putText(frame, label, (6, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    out.release()


# ── 오디오 mux ────────────────────────────────────────────────────
def find_audio(video_dir: Path) -> Path | None:
    """video_dir 안에서 오디오 파일 탐색"""
    for name in ["audio.wav", "audio.mp3", "audio.aac"]:
        p = video_dir / name
        if p.exists():
            return p
    return None


def mux_audio(silent_mp4: Path, wav_path: Path, frame_start: int, out_path: Path, log):
    """
    silent_mp4  : 무음 영상
    wav_path    : 전체 오디오 파일
    frame_start : 원본에서 시작 프레임 (t)
    out_path    : 오디오 포함 최종 영상
    """
    start_sec    = frame_start / ORIG_FPS
    clip_sec     = N_FRAMES    / ORIG_FPS          # 0.64s
    video_dur    = N_FRAMES * LOOP / VIDEO_FPS     # 8.0s (loop * 16프레임 / 10fps)
    loop_count   = int(np.ceil(video_dur / clip_sec)) + 1

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent_mp4),
        "-ss", f"{start_sec:.4f}",
        "-t",  f"{clip_sec:.4f}",
        "-i",  str(wav_path),
        "-filter_complex", f"[1:a]aloop=loop={loop_count}:size=999999[a]",
        "-map", "0:v",
        "-map", "[a]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-t",   f"{video_dur:.4f}",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except subprocess.CalledProcessError as e:
        log(f"  [ffmpeg 오류] {e.stderr.decode()[:200]}")
        return False


# ── 메인 ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg",    default="/home/ihjung/2026/ADLip2/configs/train_syncnet.yaml")
    parser.add_argument("--ckpt",   default="/home/ihjung/2026/ADLip2/results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out",    default="/home/ihjung/2026/ADLip2/results/video_check")
    args = parser.parse_args()

    cfg     = OmegaConf.load(args.cfg)
    device  = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(out_dir / "make_video.log"),
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()

    def info(msg):
        print(msg, flush=True)
        logger.info(msg)

    info(f"ckpt : {args.ckpt}")
    info(f"out  : {out_dir}")

    # VAE
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1, 3, 96, 96).to(device))
        _, C, H, W = z_dummy.shape
    info(f"latent: {z_dummy.shape}")

    # Generator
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
    info(f"loaded | missing={len(missing)} unexpected={len(unexpected)}")

    ref_scale = cfg.model.get("ref_scale", 1.0)
    info(f"ref_scale: {ref_scale}")

    # ── 샘플별 처리 ───────────────────────────────────────────────
    with torch.no_grad():
        for video_name, t, j_A, j_B, label in SAMPLES:
            info(f"\n[{label}] {video_name}  t={t}  j_A={j_A}")
            base = Path(cfg.data.root) / video_name
            af   = np.load(str(base / "audio_feature.npy"))
            meta = np.load(str(base / "lip_meta.npy"))
            n    = len(af)

            wav_path   = find_audio(base)
            has_audio  = wav_path is not None
            info(f"  audio: {wav_path if has_audio else '없음 (무음으로 저장)'}")

            lip_meta_t  = meta[t : t + N_FRAMES]
            target_lips = load_lip_window(base / "frames",       t,   n, device)
            ref_lips_A  = load_lip_window(base / "frames",       j_A, n, device)
            face_frames = load_face_window(base / "face_frames",  t,   n, device)
            audios      = get_audio_windows(af, t,                     n, device)
            zero_audio  = torch.zeros_like(audios)
            audio_neg   = get_audio_windows(af, min(t + 100, n - N_FRAMES), n, device)

            z_A = encode_seq(vae, ref_lips_A) * ref_scale

            z_out_A,    _ = model(z_A, audios)
            z_out_zero, _ = model(z_A, zero_audio)
            z_out_neg,  _ = model(z_A, audio_neg)

            pred_A    = decode_seq(vae, z_out_A)[0]
            pred_zero = decode_seq(vae, z_out_zero)[0]
            pred_neg  = decode_seq(vae, z_out_neg)[0]

            variants = {
                "predA": (pred_A,    f"{label} predA"),
                "zero":  (pred_zero, f"{label} zero audio"),
                "neg":   (pred_neg,  f"{label} neg audio"),
                "gt":    (target_lips[0], f"{label} GT"),
            }

            for tag, (pred, vlabel) in variants.items():
                lip_np  = [to_uint8(pred[f]) for f in range(N_FRAMES)]

                if tag == "gt":
                    # GT는 face에 paste 안 하고 원본 face 그대로
                    face_np = [to_uint8(face_frames[f]) for f in range(N_FRAMES)]
                else:
                    pasted  = paste_to_full_face(face_frames, pred, lip_meta_t)
                    face_np = [to_uint8(pasted[f]) for f in range(N_FRAMES)]

                # 무음 mp4 먼저 임시 저장
                final_path = out_dir / f"{label}_{tag}.mp4"

                if has_audio:
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    write_silent_mp4(lip_np, face_np, tmp_path, label=vlabel)
                    ok = mux_audio(tmp_path, wav_path, t, final_path, log=info)
                    tmp_path.unlink(missing_ok=True)
                    if not ok:
                        # ffmpeg 실패 시 무음으로 fallback
                        write_silent_mp4(lip_np, face_np, final_path, label=vlabel)
                else:
                    write_silent_mp4(lip_np, face_np, final_path, label=vlabel)

                info(f"  saved: {final_path.name}")

    info(f"\n완료. 저장 위치: {out_dir}")


if __name__ == "__main__":
    main()