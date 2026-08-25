"""
Stage3 평가 스크립트 - Reference Leakage 분석

실험:
  A. Same audio, different ref   → audio-driven 검증
  B. Same ref, different audio   → ref leakage 검증  
  C. Zero audio                  → silence 처리 검증

사용법:
    python3 scripts/inference_eval.py \
        --ref_dir   /media/HDD/ihjung/HDTF/processed/WDA_HillaryClinton_000 \
        --ckpt_ref16 results/stage3_v2_ref16_.../best.pt \
        --ckpt_ref1  results/stage3_v2_ref1_.../best.pt \
        --cfg_ref16  configs/train_stage3_v2_ref16.yaml \
        --cfg_ref1   configs/train_stage3_v2_ref1.yaml \
        --out        results/eval_stage3 \
        --device     cuda:0
"""

import sys, argparse, logging, random, subprocess, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, "/home/ihjung/2026/ADLip2")

from models.vae_wrapper import VAEWrapper
from models.generator   import TemporalLipGenerator

N_FRAMES     = 16
VIDEO_FPS    = 25
LIP_SIZE     = 96
FACE_SIZE    = 256
AUDIO_HALF   = 2
ENCODE_BATCH = 64

SHELLEY_DIR = Path("/media/HDD/ihjung/HDTF/processed/WRA_ShelleyMooreCapito0_000")
RADIO5_WAV  = Path("/media/HDD/ihjung/HDTF/processed/RD_Radio5_000/audio.wav")
RADIO5_AF   = Path("/media/HDD/ihjung/HDTF/processed/RD_Radio5_000/audio_feature.npy")


# ── helpers ───────────────────────────────────────────────────────
def read_img(path, size):
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return torch.tensor(cv2.resize(img, (size, size))).permute(2,0,1).float() / 127.5 - 1.0

def get_audio_windows(af, start, n, device):
    windows = []
    for i in range(N_FRAMES):
        idx  = min(start + i, n - 1)
        idxs = np.clip(np.arange(idx - AUDIO_HALF, idx + AUDIO_HALF + 1), 0, n-1)
        windows.append(af[idxs])
    return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(0).to(device)

def decode_seq(vae, z):
    b, t, c, h, w = z.shape
    imgs = vae.decode(z.reshape(b*t, c, h, w))
    return imgs.reshape(b, t, *imgs.shape[1:])

def paste_to_full_face(face_frs, pred_lips, lip_meta):
    result = face_frs.clone()
    for f in range(N_FRAMES):
        valid, _, x1, y1, x2, y2 = lip_meta[f].tolist()
        if valid != 1: continue
        x1i,x2i = max(0,min(255,int(x1))), max(1,min(256,int(x2)))
        y1i,y2i = max(0,min(255,int(y1))), max(1,min(256,int(y2)))
        if y2i<=y1i or x2i<=x1i: continue
        resized = F.interpolate(pred_lips[f:f+1], size=(y2i-y1i,x2i-x1i),
                                mode="bilinear", align_corners=False)[0]
        result[f,:,y1i:y2i,x1i:x2i] = resized
    return result

def to_uint8(t):
    return ((t.clamp(-1,1)+1)/2*255).permute(1,2,0).cpu().numpy().astype(np.uint8)

def frames_to_combined_mp4(lip_frames, face_frames, path, fps=25):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (FACE_SIZE*2, FACE_SIZE))
    for lip, face in zip(lip_frames, face_frames):
        lip_up = cv2.resize(lip, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_LANCZOS4)
        vw.write(cv2.cvtColor(np.concatenate([lip_up, face], axis=1), cv2.COLOR_RGB2BGR))
    vw.release()

def mux(silent, wav, out):
    cmd = ["ffmpeg","-y","-loglevel","error",
           "-i",str(silent),"-i",str(wav),
           "-c:v","copy","-c:a","aac","-shortest",str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except: return False


# ── 모델 로드 ─────────────────────────────────────────────────────
def load_model(cfg, ckpt_path, device):
    vae = VAEWrapper(cfg.vae.model_name).to(device)
    vae.eval()
    for p in vae.parameters(): p.requires_grad = False

    with torch.no_grad():
        z_dummy = vae.encode(torch.zeros(1,3,96,96).to(device))
        _, C, H, W = z_dummy.shape

    model = TemporalLipGenerator(
        latent_dim=C, spatial_len=H*W, audio_in=384,
        audio_len=cfg.model.audio_len, n_frames=N_FRAMES,
        dim=cfg.model.dim, num_heads=cfg.model.num_heads,
        spatial_layers=cfg.model.spatial_layers,
        temporal_layers=cfg.model.temporal_layers,
        ffn_dim_ratio=cfg.model.ffn_dim_ratio,
        dropout=cfg.model.dropout, alpha=cfg.model.alpha,
    ).to(device)

    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd  = raw["model"] if "model" in raw else raw
    model.load_state_dict(sd, strict=False)
    model.eval()
    return vae, model, C, H, W


# ── ref VAE 캐시 ──────────────────────────────────────────────────
def cache_z_ref(vae, lip_paths, n_ref, device):
    all_z = []
    with torch.no_grad():
        for i in range(0, n_ref, ENCODE_BATCH):
            batch = [read_img(lip_paths[j], LIP_SIZE)
                     for j in range(i, min(i+ENCODE_BATCH, n_ref))]
            z = vae.encode(torch.stack(batch).to(device))
            all_z.append(z.cpu())
    return torch.cat(all_z, dim=0)


# ── 단일 윈도우 inference ─────────────────────────────────────────
def infer_window(model, vae, z_ref_t, audios, face_paths, lip_meta_all,
                 t_ref, n_ref, device, ref_repeat, ref_scale):
    """z_ref_t: [1, 16, C, H, W] already scaled"""
    with torch.no_grad():
        z_out, _ = model(z_ref_t, audios)
        pred     = decode_seq(vae, z_out)[0]   # [16, 3, 96, 96]

    face_imgs = []
    for i in range(N_FRAMES):
        idx = min(t_ref + i, n_ref - 1)
        face_imgs.append(read_img(face_paths[idx], FACE_SIZE))
    face_frs = torch.stack(face_imgs).to(device)
    meta     = lip_meta_all[t_ref:t_ref+N_FRAMES]
    pasted   = paste_to_full_face(face_frs, pred, meta)

    lips  = [to_uint8(pred[f])   for f in range(N_FRAMES)]
    faces = [to_uint8(pasted[f]) for f in range(N_FRAMES)]
    return lips, faces


# ── 실험 실행 ─────────────────────────────────────────────────────
def run_experiment(label, model, vae, all_z_ref, ref_scale, ref_repeat,
                   face_paths, lip_meta_all, n_ref,
                   audio_feature, wav_path,
                   ref_start, out_dir, device, info, suffix):
    n_audio   = len(audio_feature)
    n_windows = (n_audio - N_FRAMES) // N_FRAMES + 1
    C, H, W   = all_z_ref.shape[1], all_z_ref.shape[2], all_z_ref.shape[3]

    if ref_repeat:
        z_single    = all_z_ref[ref_start].unsqueeze(0)
        z_ref_fixed = z_single.expand(N_FRAMES,-1,-1,-1).unsqueeze(0).to(device) * ref_scale

    all_lips, all_faces = [], []
    for win_idx in range(n_windows):
        t_audio    = win_idx * N_FRAMES
        t_ref_face = (win_idx * N_FRAMES) % max(1, n_ref - N_FRAMES)  # face paste는 항상 진행

        if ref_repeat:
            z_ref_t = z_ref_fixed  # model 입력: 1프레임 고정
        else:
            t_ref_model = (ref_start + win_idx*N_FRAMES) % max(1, n_ref-N_FRAMES)
            z_ref_t = all_z_ref[t_ref_model:t_ref_model+N_FRAMES].unsqueeze(0).to(device) * ref_scale

        audios = get_audio_windows(audio_feature, t_audio, n_audio, device)
        lips, faces = infer_window(model, vae, z_ref_t, audios,
                                   face_paths, lip_meta_all, t_ref_face, n_ref,
                                   device, ref_repeat, ref_scale)
        all_lips.extend(lips)
        all_faces.extend(faces)

    out_name = f"stage3_{label}_{suffix}.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "s.mp4"
        frames_to_combined_mp4(all_lips, all_faces, silent)
        final = out_dir / out_name
        if wav_path and Path(wav_path).exists():
            ok = mux(silent, wav_path, final)
            if not ok:
                import shutil; shutil.copy(silent, final)
        else:
            import shutil; shutil.copy(silent, final)
    info(f"saved: {out_name}")
    return final


# ── 메인 ─────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref_dir",    required=True)
    parser.add_argument("--ckpt_ref16", required=True)
    parser.add_argument("--ckpt_ref1",  required=True)
    parser.add_argument("--cfg_ref16",  required=True)
    parser.add_argument("--cfg_ref1",   required=True)
    parser.add_argument("--out",        default="results/eval_stage3")
    parser.add_argument("--device",     default="cuda:0")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--variants", nargs="+", default=["ref16","ref1"], choices=["ref16","ref1"])
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    device  = torch.device(args.device)
    ref_dir = Path(args.ref_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(out_dir / "eval.log"), level=logging.INFO,
        format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True,
    )
    log = logging.getLogger()
    def info(msg): print(msg, flush=True); log.info(msg)

    # ref 데이터
    lip_paths  = sorted((ref_dir / "frames").glob("*.png"))
    face_paths = sorted((ref_dir / "face_frames").glob("*.png"))
    lip_meta   = np.load(str(ref_dir / "lip_meta.npy"))
    n_ref      = min(len(lip_paths), len(face_paths), len(lip_meta))
    info(f"ref: {ref_dir.name} | 프레임: {n_ref}")

    # 오디오
    shelley_af  = np.load(str(SHELLEY_DIR / "audio_feature.npy"))
    shelley_wav = SHELLEY_DIR / "audio.wav"
    radio5_af   = np.load(str(RADIO5_AF))
    radio5_wav  = RADIO5_WAV

    # random ref start 두 개 (Exp A용)
    max_start = max(1, n_ref - N_FRAMES)
    ref_start_A1 = random.randint(0, max_start - 1)
    ref_start_A2 = random.randint(0, max_start - 1)
    while abs(ref_start_A2 - ref_start_A1) < 50:
        ref_start_A2 = random.randint(0, max_start - 1)
    ref_start_B  = random.randint(0, max_start - 1)

    info(f"[랜덤 ref 인덱스]")
    info(f"  ExpA ref1 = frame {ref_start_A1}")
    info(f"  ExpA ref2 = frame {ref_start_A2}")
    info(f"  ExpB/C ref = frame {ref_start_B}")

    all_variants = [
        ("ref16", args.ckpt_ref16, args.cfg_ref16, False),
        ("ref1",  args.ckpt_ref1,  args.cfg_ref1,  True),
    ]
    for variant, ckpt_path, cfg_path, ref_repeat_flag in [v for v in all_variants if v[0] in args.variants]:
        info(f"\n{'='*40}")
        info(f"모델: {variant} | ckpt: {ckpt_path}")
        cfg       = OmegaConf.load(cfg_path)
        ref_scale = cfg.model.get("ref_scale", 1.0)

        vae, model, C, H, W = load_model(cfg, ckpt_path, device)
        info("모델 로드 완료")

        info("ref VAE encode 중...")
        all_z_ref = cache_z_ref(vae, lip_paths, n_ref, device)
        info(f"z_ref: {all_z_ref.shape}")

        # ── Exp A: same audio, different ref ─────────────────────
        info(f"\n[ExpA] same audio, diff ref | ref1={ref_start_A1} ref2={ref_start_A2}")
        run_experiment(f"{variant}_expA_refA", model, vae, all_z_ref, ref_scale,
                       ref_repeat_flag, face_paths, lip_meta, n_ref,
                       shelley_af, shelley_wav, ref_start_A1, out_dir, device, info,
                       f"refstart{ref_start_A1}")
        run_experiment(f"{variant}_expA_refB", model, vae, all_z_ref, ref_scale,
                       ref_repeat_flag, face_paths, lip_meta, n_ref,
                       shelley_af, shelley_wav, ref_start_A2, out_dir, device, info,
                       f"refstart{ref_start_A2}")

        # ── Exp B: same ref, different audio ─────────────────────
        info(f"\n[ExpB] same ref={ref_start_B}, diff audio (Shelley vs Radio5)")
        run_experiment(f"{variant}_expB_shelley", model, vae, all_z_ref, ref_scale,
                       ref_repeat_flag, face_paths, lip_meta, n_ref,
                       shelley_af, shelley_wav, ref_start_B, out_dir, device, info,
                       f"refstart{ref_start_B}")
        run_experiment(f"{variant}_expB_radio5", model, vae, all_z_ref, ref_scale,
                       ref_repeat_flag, face_paths, lip_meta, n_ref,
                       radio5_af, radio5_wav, ref_start_B, out_dir, device, info,
                       f"refstart{ref_start_B}")

        # ── Exp C: zero audio ─────────────────────────────────────
        info(f"\n[ExpC] zero audio | ref={ref_start_B}")
        zero_af = np.zeros_like(shelley_af)
        run_experiment(f"{variant}_expC_zero", model, vae, all_z_ref, ref_scale,
                       ref_repeat_flag, face_paths, lip_meta, n_ref,
                       zero_af, None, ref_start_B, out_dir, device, info,
                       f"refstart{ref_start_B}")

        del vae, model, all_z_ref
        torch.cuda.empty_cache()

    info(f"\n완료: {out_dir}")


if __name__ == "__main__":
    main()
