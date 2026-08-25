#/home/ihjung/2026/ADLip2/utils/visualizer.py
import cv2
import numpy as np
import torch
from pathlib import Path

N_FRAMES = 16
CENTER   = N_FRAMES // 2

SAMPLES = [
    ("WDA_HillaryClinton_000", 68,  648, 826, "Clinton"),
    ("RD_Radio5_000",          660, 6,   608, "Radio5"),
    ("RD_Radio27_000",         1,   13,  131, "Radio27"),
]


def save_samples(model, vae, cfg, device, samples_dir, epoch, writer=None):
    ref_scale = cfg.model.get("ref_scale", 1.0)

    # ── 내부 헬퍼 ────────────────────────────────────────────────
    def load_lip_window(frame_dir, start, n):
        imgs = []
        for i in range(N_FRAMES):
            idx = min(start + i, n - 1)
            img = cv2.imread(str(frame_dir / f"{idx:05d}.png"))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (96, 96))
            t   = torch.tensor(img).permute(2,0,1).float().unsqueeze(0).to(device) / 127.5 - 1.0
            imgs.append(t)
        return torch.cat(imgs, dim=0).unsqueeze(0)  # [1, 16, 3, 96, 96]

    def get_audio_windows(af, start, n):
        windows = []
        for i in range(N_FRAMES):
            idx  = min(start + i, n - 1)
            idxs = np.clip(np.arange(idx - 2, idx + 3), 0, n - 1)
            windows.append(af[idxs])
        return torch.tensor(np.stack(windows), dtype=torch.float32).unsqueeze(0).to(device)

    def to_np(t):
        return ((t.clamp(-1, 1) + 1) / 2 * 255).permute(1,2,0).cpu().numpy().astype(np.uint8)

    def put_label(img, text):
        img = img.copy()
        cv2.putText(img, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
        return img

    def label_first(imgs, text):
        imgs = [x.copy() for x in imgs]
        cv2.putText(imgs[0], text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,255,255), 1)
        return imgs

    def enc(lips):
        z = vae.encode(lips.reshape(-1, 3, 96, 96))
        _, C, H, W = z.shape
        return z.reshape(1, N_FRAMES, C, H, W)

    def dec(z):
        b, t, c, h, w = z.shape
        imgs = vae.decode(z.reshape(b * t, c, h, w))
        return imgs.reshape(b, t, *imgs.shape[1:])

    # ── 샘플 생성 ─────────────────────────────────────────────────
    center_rows, seq_rows = [], []

    with torch.no_grad():
        for video_name, t, j_A, j_B, label in SAMPLES:
            base = Path(cfg.data.root) / video_name
            af   = np.load(str(base / "audio_feature.npy"))
            n    = len(af)
            fd   = base / "frames"

            target_lips = load_lip_window(fd, t,   n)
            ref_lips_A  = load_lip_window(fd, j_A, n)
            ref_lips_B  = load_lip_window(fd, j_B, n)
            audios      = get_audio_windows(af, t, n)
            zero_audio  = torch.zeros_like(audios)
            audio_neg   = get_audio_windows(af, min(t + 100, n - N_FRAMES), n)

            # ref_scale 적용 (train과 동일하게)
            z_A = enc(ref_lips_A) * ref_scale
            z_B = enc(ref_lips_B) * ref_scale

            z_out_A,    _ = model(z_A, audios)
            z_out_B,    _ = model(z_B, audios)
            z_out_zero, _ = model(z_A, zero_audio)
            z_out_neg,  _ = model(z_A, audio_neg)

            pred_A    = dec(z_out_A)
            pred_B    = dec(z_out_B)
            pred_zero = dec(z_out_zero)
            pred_neg  = dec(z_out_neg)

            c = CENTER
            center_row = np.concatenate([
                put_label(to_np(target_lips[0, c]), f"GT(f{t+c})"),
                put_label(to_np(ref_lips_A[0, c]),  f"RefA(f{j_A+c})"),
                put_label(to_np(ref_lips_B[0, c]),  f"RefB(f{j_B+c})"),
                put_label(to_np(pred_A[0, c]),       "PredA"),
                put_label(to_np(pred_B[0, c]),       "PredB"),
                put_label(to_np(pred_zero[0, c]),    "PredZero"),
                put_label(to_np(pred_neg[0, c]),     "PredNeg"),
            ], axis=1)
            center_rows.append(center_row)

            rows = [
                label_first([to_np(target_lips[0, f]) for f in range(N_FRAMES)], f"GT   f{t}~{t+15}"),
                label_first([to_np(ref_lips_A[0, f])  for f in range(N_FRAMES)], f"RefA f{j_A}~{j_A+15}"),
                label_first([to_np(ref_lips_B[0, f])  for f in range(N_FRAMES)], f"RefB f{j_B}~{j_B+15}"),
                label_first([to_np(pred_A[0, f])      for f in range(N_FRAMES)], "PredA (RefA+GT audio)"),
                label_first([to_np(pred_B[0, f])      for f in range(N_FRAMES)], "PredB (RefB+GT audio)"),
                label_first([to_np(pred_zero[0, f])   for f in range(N_FRAMES)], "PredZero (RefA+zero)"),
                label_first([to_np(pred_neg[0, f])    for f in range(N_FRAMES)], "PredNeg (RefA+neg)"),
            ]
            seq_rows.append(np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0))

    # ── 저장 ─────────────────────────────────────────────────────
    center_img = cv2.cvtColor(np.concatenate(center_rows, axis=0), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(samples_dir / f"center_epoch_{epoch:04d}.png"), center_img)

    for block, (_, _, _, _, name) in zip(seq_rows, SAMPLES):
        cv2.imwrite(
            str(samples_dir / f"seq_{name}_epoch_{epoch:04d}.png"),
            cv2.cvtColor(block, cv2.COLOR_RGB2BGR),
        )

    if writer is not None:
        t_img = torch.tensor(cv2.cvtColor(center_img, cv2.COLOR_BGR2RGB)).permute(2,0,1).float() / 255.0
        writer.add_image("sample/center", t_img, epoch)
        for block, (_, _, _, _, name) in zip(seq_rows, SAMPLES):
            writer.add_image(
                f"sample/seq_{name}",
                torch.tensor(block).permute(2,0,1).float() / 255.0,
                epoch,
            )

    print(f"  samples saved: epoch {epoch}", flush=True)