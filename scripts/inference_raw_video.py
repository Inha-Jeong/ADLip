"""
raw mp4 전처리 + Shelley 오디오로 립싱크 생성

사용법:
    python3 scripts/inference_raw_video.py \
        --video     /home/ihjung/2026/ADLip2/00001.mp4 \
        --audio_dir /media/HDD/ihjung/HDTF/processed/WRA_ShelleyMooreCapito0_000 \
        --ckpt      results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt \
        --device    cuda:0
"""
import sys, argparse, subprocess, logging, math, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from omegaconf import OmegaConf

sys.path.insert(0, "/home/ihjung/2026/ADLip2")
sys.path.insert(0, "/home/ihjung/2026/ADLip2")   # preprocess.py 위치

from models.vae_wrapper import VAEWrapper
from models.generator   import TemporalLipGenerator

N_FRAMES   = 16
VIDEO_FPS  = 25
LIP_SIZE   = 96
FACE_SIZE  = 256
AUDIO_HALF = 2
PAD        = 10

LIP_LANDMARKS = [
    61,185,40,39,37,0,267,269,270,409,
    291,375,321,405,314,17,84,181,91,146
]
LEFT_EYE  = 33
RIGHT_EYE = 263


# ── 전처리 ────────────────────────────────────────────────────────
def preprocess(video_path: Path, out_dir: Path, info):
    """
    frames/       ← lip crop 96×96 (affine aligned)
    face_frames/  ← full face 256×256 (affine aligned)
    lip_meta.npy  ← [N, 6] = [valid, frame_idx, x1, y1, x2, y2] (256×256 기준)
    frame_indices.npy
    """
    frames_dir = out_dir / "frames"
    face_dir   = out_dir / "face_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    face_dir.mkdir(parents=True, exist_ok=True)

    face_mesh_video = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1,
        refine_landmarks=True, min_detection_confidence=0.5,
    )
    face_mesh_static = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1,
        refine_landmarks=True, min_detection_confidence=0.5,
    )

    cap       = cv2.VideoCapture(str(video_path))
    total     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info(f"영상: {total}프레임")

    frame_idx     = 0
    saved_indices = []
    lip_meta_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = face_mesh_video.process(rgb)

        if result.multi_face_landmarks:
            lm = result.multi_face_landmarks[0].landmark
            h, w = frame.shape[:2]

            # affine alignment
            lx = int(lm[LEFT_EYE].x * w);  ly = int(lm[LEFT_EYE].y * h)
            rx = int(lm[RIGHT_EYE].x * w); ry = int(lm[RIGHT_EYE].y * h)
            angle = math.degrees(math.atan2(ry - ly, rx - lx))
            M     = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            aligned = cv2.warpAffine(frame, M, (w, h))

            # aligned face → 256×256
            face_256 = cv2.resize(aligned, (FACE_SIZE, FACE_SIZE))
            cv2.imwrite(str(face_dir / f"{frame_idx:05d}.png"), face_256)

            # lip landmark on 256×256
            res2 = face_mesh_static.process(
                cv2.cvtColor(face_256, cv2.COLOR_BGR2RGB)
            )
            if res2.multi_face_landmarks:
                lm2 = res2.multi_face_landmarks[0].landmark
                xs  = [int(lm2[i].x * FACE_SIZE) for i in LIP_LANDMARKS]
                ys  = [int(lm2[i].y * FACE_SIZE) for i in LIP_LANDMARKS]
                x1  = max(0,         min(xs) - PAD)
                x2  = min(FACE_SIZE, max(xs) + PAD)
                y1  = max(0,         min(ys) - PAD)
                y2  = min(FACE_SIZE, max(ys) + PAD)

                if x2 > x1 and y2 > y1:
                    lip = face_256[y1:y2, x1:x2]
                    lip = cv2.resize(lip, (LIP_SIZE, LIP_SIZE))
                    cv2.imwrite(str(frames_dir / f"{frame_idx:05d}.png"), lip)
                    lip_meta_list.append([1, frame_idx, x1, y1, x2, y2])
                    saved_indices.append(frame_idx)
                    frame_idx += 1
                    continue

        # fallback: invalid
        cv2.imwrite(str(frames_dir / f"{frame_idx:05d}.png"),
                    np.zeros((LIP_SIZE, LIP_SIZE, 3), np.uint8))
        cv2.imwrite(str(face_dir / f"{frame_idx:05d}.png"),
                    np.zeros((FACE_SIZE, FACE_SIZE, 3), np.uint8))
        lip_meta_list.append([0, frame_idx, 0, 0, 0, 0])
        frame_idx += 1

    cap.release()
    face_mesh_video.close()
    face_mesh_static.close()

    np.save(str(out_dir / "lip_meta.npy"),      np.array(lip_meta_list))
    np.save(str(out_dir / "frame_indices.npy"),  np.array(saved_indices))
    info(f"전처리 완료: {frame_idx}프레임 (valid={len(saved_indices)})")
    return frame_idx


# ── 데이터 로드 헬퍼 ──────────────────────────────────────────────
def load_frames(paths, start, n, size, device):
    imgs = []
    for i in range(N_FRAMES):
        idx = min(start + i, n - 1)
        img = cv2.imread(str(paths[idx]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size))
        imgs.append(torch.tensor(img).permute(2,0,1).float() / 127.5 - 1.0)
    return torch.stack(imgs).to(device)


def get_audio_windows(af, start, n, device):
    windows = []
    for i in range(N_FRAMES):
        idx  = min(start + i, n - 1)
        idxs = np.clip(np.arange(idx - AUDIO_HALF, idx + AUDIO_HALF + 1), 0, n-1)
        windows.append(af[idxs])
    return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(0).to(device)


def encode_seq(vae, lips):
    b, t, c, h, w = lips.shape
    z = vae.encode(lips.reshape(b*t, c, h, w))
    return z.reshape(b, t, *z.shape[1:])

def decode_seq(vae, z):
    b, t, c, h, w = z.shape
    imgs = vae.decode(z.reshape(b*t, c, h, w))
    return imgs.reshape(b, t, *imgs.shape[1:])


def paste_to_full_face(face_frames, pred_lips, lip_meta):
    result = face_frames.clone()
    for f in range(N_FRAMES):
        valid, _, x1, y1, x2, y2 = lip_meta[f].tolist()
        if valid != 1:
            continue
        x1i = max(0,         min(255, int(x1)))
        x2i = max(1,         min(256, int(x2)))
        y1i = max(0,         min(255, int(y1)))
        y2i = max(1,         min(256, int(y2)))
        if y2i <= y1i or x2i <= x1i:
            continue
        resized = F.interpolate(
            pred_lips[f:f+1],
            size=(y2i - y1i, x2i - x1i),
            mode="bilinear", align_corners=False,
        )[0]
        result[f, :, y1i:y2i, x1i:x2i] = resized
    return result


def to_uint8(t):
    return ((t.clamp(-1,1)+1)/2*255).permute(1,2,0).cpu().numpy().astype(np.uint8)


def write_silent(frames, path, W, H):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(path), fourcc, VIDEO_FPS, (W, H))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def mux_audio(silent, wav, out_path, info):
    cmd = ["ffmpeg","-y","-loglevel","error",
           "-i", str(silent), "-i", str(wav),
           "-c:v","copy","-c:a","aac","-shortest", str(out_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except Exception as e:
        info(f"ffmpeg 오류: {e}"); return False


# ── 메인 ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",     required=True)
    parser.add_argument("--audio_dir", required=True)
    parser.add_argument("--cfg",  default="/home/ihjung/2026/ADLip2/configs/train_syncnet.yaml")
    parser.add_argument("--ckpt", default="/home/ihjung/2026/ADLip2/results/batch2_alpha0.35_sync0.15_20260502_214513/best.pt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out",  default="/home/ihjung/2026/ADLip2/results/raw_inference")
    args = parser.parse_args()

    cfg       = OmegaConf.load(args.cfg)
    device    = torch.device(args.device)
    video_path = Path(args.video)
    audio_dir  = Path(args.audio_dir)
    out_dir    = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(out_dir / "inference.log"), level=logging.INFO,
        format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    def info(msg): print(msg, flush=True); logger.info(msg)

    # 전처리
    prep_dir = out_dir / "preprocessed" / video_path.stem
    if not (prep_dir / "lip_meta.npy").exists():
        info("전처리 시작...")
        preprocess(video_path, prep_dir, info)
    else:
        info("전처리 캐시 사용")

    # 데이터 경로
    lip_paths  = sorted((prep_dir / "frames").glob("*.png"))
    face_paths = sorted((prep_dir / "face_frames").glob("*.png"))
    lip_meta   = np.load(str(prep_dir / "lip_meta.npy"))
    n_ref      = min(len(lip_paths), len(face_paths), len(lip_meta))
    info(f"ref 프레임: {n_ref}")

    audio_feature = np.load(str(audio_dir / "audio_feature.npy"))
    wav_path      = audio_dir / "audio.wav"
    n_audio       = len(audio_feature)
    info(f"오디오: {n_audio}프레임 ({n_audio/VIDEO_FPS:.1f}s)")

    # VAE
    info("VAE 로드...")
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters(): p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1,3,96,96).to(device))
        _, C, H, W = z_dummy.shape

    # Generator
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
    model.load_state_dict(sd, strict=False)
    model.eval()
    info(f"checkpoint loaded")

    ref_scale    = cfg.model.get("ref_scale", 1.0)
    n_ref_usable = max(1, n_ref - N_FRAMES)

    # ref 전체 VAE encode 캐시
    info("ref 립 VAE encode 캐시...")
    all_z_ref = []
    BATCH = 64
    with torch.no_grad():
        for i in range(0, n_ref, BATCH):
            batch = []
            for j in range(i, min(i+BATCH, n_ref)):
                img = cv2.imread(str(lip_paths[j]))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (LIP_SIZE, LIP_SIZE))
                batch.append(torch.tensor(img).permute(2,0,1).float() / 127.5 - 1.0)
            z = vae.encode(torch.stack(batch).to(device))
            all_z_ref.append(z.cpu())
    all_z_ref = torch.cat(all_z_ref, dim=0)
    info(f"z_ref 캐시: {all_z_ref.shape}")

    # 추론
    n_windows = (n_audio - N_FRAMES) // N_FRAMES + 1
    info(f"총 {n_windows}개 윈도우 inference...")

    all_lip_frames  = []
    all_face_frames = []

    with torch.no_grad():
        for win_idx in range(n_windows):
            t_audio = win_idx * N_FRAMES
            t_ref   = (win_idx * N_FRAMES) % n_ref_usable

            z_window = all_z_ref[t_ref:t_ref+N_FRAMES].to(device)
            z_ref_t  = z_window.unsqueeze(0) * ref_scale

            audios   = get_audio_windows(audio_feature, t_audio, n_audio, device)
            z_out, _ = model(z_ref_t, audios)
            pred     = decode_seq(vae, z_out)[0]

            face_frs = load_frames(face_paths, t_ref, n_ref, FACE_SIZE, device)
            meta     = lip_meta[t_ref:t_ref+N_FRAMES]
            pasted   = paste_to_full_face(face_frs, pred, meta)

            for f in range(N_FRAMES):
                all_lip_frames.append(to_uint8(pred[f]))
                all_face_frames.append(to_uint8(pasted[f]))

            if win_idx % 50 == 0:
                info(f"  [{win_idx}/{n_windows}]")

    total = len(all_lip_frames)
    info(f"생성 완료: {total}프레임 ({total/VIDEO_FPS:.1f}s)")

    # 저장
    stem = f"{video_path.stem}_{audio_dir.name}"
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        lip_silent  = tmp / "lip.mp4"
        face_silent = tmp / "face.mp4"
        comb_silent = tmp / "combined.mp4"

        write_silent(all_lip_frames,  lip_silent,  LIP_SIZE,  LIP_SIZE)
        write_silent(all_face_frames, face_silent, FACE_SIZE, FACE_SIZE)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cw = cv2.VideoWriter(str(comb_silent), fourcc, VIDEO_FPS, (FACE_SIZE*2, FACE_SIZE))
        for lip, face in zip(all_lip_frames, all_face_frames):
            lip_up = cv2.resize(lip, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LANCZOS4)
            cw.write(cv2.cvtColor(np.concatenate([lip_up, face], axis=1), cv2.COLOR_RGB2BGR))
        cw.release()

        for silent, suffix in [
            (lip_silent,  "_lip.mp4"),
            (face_silent, "_face.mp4"),
            (comb_silent, "_combined.mp4"),
        ]:
            out_path = out_dir / f"{stem}{suffix}"
            if wav_path.exists():
                ok = mux_audio(silent, wav_path, out_path, info)
                if not ok:
                    import shutil; shutil.copy(silent, out_path)
            else:
                import shutil; shutil.copy(silent, out_path)
            info(f"saved: {out_path.name}")

    info(f"\n완료: {out_dir}")


if __name__ == "__main__":
    main()
