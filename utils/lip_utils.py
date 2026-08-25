#/home/ihjung/2026/ADLip2/utils/lip_utils.py
import torch
import torch.nn.functional as F

N_FRAMES = 16


def encode_seq(vae, lips: torch.Tensor) -> torch.Tensor:
    """lips [B, T, 3, H, W] → z [B, T, C, h, w]"""
    b, t, c, h, w = lips.shape
    z = vae.encode(lips.reshape(b * t, c, h, w))
    return z.reshape(b, t, *z.shape[1:])


def decode_seq(vae, z: torch.Tensor) -> torch.Tensor:
    """z [B, T, C, h, w] → imgs [B, T, 3, H, W]"""
    b, t, c, h, w = z.shape
    imgs = vae.decode(z.reshape(b * t, c, h, w))
    return imgs.reshape(b, t, *imgs.shape[1:])


def crop_mouth(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        return x[:, :, :, 48:96, 16:80]
    elif x.dim() == 4:
        return x[:, :, 48:96, 16:80]
    raise ValueError(f"Unexpected shape: {x.shape}")


def paste_lips_to_face(
    face_window: torch.Tensor,  # [B, 48, 128, 256]
    pred_lips:   torch.Tensor,  # [B, 16, 3, 96, 96]
    lip_bbox:    torch.Tensor,  # [B, 16, 6]
) -> torch.Tensor:
    result = face_window.clone()
    B = result.shape[0]

    for b in range(B):
        for f in range(N_FRAMES):
            valid, _, x1, y1, x2, y2 = lip_bbox[b, f].tolist()
            if valid != 1:
                continue
            y1h = max(0,   min(127, int(y1) - 128))
            y2h = max(1,   min(128, int(y2) - 128))
            x1i = max(0,   min(255, int(x1)))
            x2i = max(1,   min(256, int(x2)))
            if y2h <= y1h or x2i <= x1i:
                continue
            lip_resized = F.interpolate(
                pred_lips[b, f:f+1],
                size=(y2h - y1h, x2i - x1i),
                mode="bilinear", align_corners=False,
            )[0]
            ch_start = f * 3
            result[b, ch_start:ch_start+3, y1h:y2h, x1i:x2i] = lip_resized

    return result