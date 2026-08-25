"""
usage:
    python3 scripts/hf_inject.py \
        --lip_mp4  results/inference/inference1_clinton/WDA_HillaryClinton_0_WRA_ShelleyMooreCapi_lip.mp4 \
        --ref_dir  /home/ihjung/HDTF_ssd/processed/WDA_HillaryClinton_000/frames \
        --out      results/inference/inference1_hf_clinton \
        --alpha    0.4 \
        --sigma    3.0
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def inject_high_freq(pred, ref, alpha=0.3, sigma=3.0):
    p     = pred.astype(np.float32)
    r     = ref.astype(np.float32)
    ksize = int(sigma * 4) | 1
    p_low = cv2.GaussianBlur(p, (ksize, ksize), sigma)
    r_low = cv2.GaussianBlur(r, (ksize, ksize), sigma)
    p_hf  = p - p_low
    r_hf  = r - r_low
    return np.clip(p_low + (1 - alpha) * p_hf + alpha * r_hf, 0, 255).astype(np.uint8)


def read_video_frames(mp4_path):
    cap    = cv2.VideoCapture(str(mp4_path))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ret, f = cap.read()
        if not ret: break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def write_video(frames, path, fps):
    H, W   = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(path), fourcc, fps, (W, H))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def mux(silent, wav, out_path):
    cmd = ["ffmpeg","-y","-loglevel","error",
           "-i", str(silent), "-i", str(wav),
           "-c:v","copy","-c:a","aac","-shortest", str(out_path)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return True
    except:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lip_mp4", required=True)
    parser.add_argument("--ref_dir", required=True)
    parser.add_argument("--out",     required=True)
    parser.add_argument("--alpha",   type=float, default=0.4)
    parser.add_argument("--sigma",   type=float, default=3.0)
    parser.add_argument("--wav",     default=None)
    args = parser.parse_args()

    out_dir  = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_paths = sorted(Path(args.ref_dir).glob("*.png"))

    print(f"lip mp4 로드 중...")
    pred_frames, fps = read_video_frames(args.lip_mp4)
    n = len(pred_frames)
    print(f"pred: {n}프레임  ref: {len(ref_paths)}장  alpha={args.alpha}  sigma={args.sigma}")

    inject_frames = []
    compare_frames = []

    for i, pred in enumerate(pred_frames):
        ref_img = cv2.cvtColor(
            cv2.imread(str(ref_paths[i % len(ref_paths)])),
            cv2.COLOR_BGR2RGB
        )
        ref_img  = cv2.resize(ref_img, (pred.shape[1], pred.shape[0]))
        enhanced = inject_high_freq(pred, ref_img, args.alpha, args.sigma)
        inject_frames.append(enhanced)
        compare_frames.append(np.concatenate([pred, enhanced], axis=1))
        if i % 200 == 0:
            print(f"  {i}/{n}...", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        for frames, name in [
            (inject_frames,  f"hf_alpha{args.alpha}.mp4"),
            (compare_frames, f"compare_alpha{args.alpha}.mp4"),
        ]:
            silent = tmp / name
            final  = out_dir / name
            write_video(frames, silent, fps)

            wav = args.wav or str(Path(args.lip_mp4).parent /
                  [f for f in Path(args.lip_mp4).parent.iterdir()
                   if f.suffix == ".wav"][-1]) \
                  if any(Path(args.lip_mp4).parent.glob("*.wav")) else None

            if wav and Path(wav).exists():
                ok = mux(silent, wav, final)
                if not ok:
                    import shutil; shutil.copy(silent, final)
            else:
                import shutil; shutil.copy(silent, final)
            print(f"saved: {final.name}")

    print(f"\n완료: {out_dir}")


if __name__ == "__main__":
    main()
