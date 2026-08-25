"""
utils/blend_utils.py
Semantic feather blending for lip-sync paste
"""
import cv2
import numpy as np
import torch
import mediapipe as mp

N_FRAMES  = 16
FACE_SIZE = 256

LIP_LANDMARKS = [
    61,185,40,39,37,0,267,269,270,409,
    291,375,321,405,314,17,84,181,91,146
]

# ── FaceMesh 싱글턴 ───────────────────────────────────────────────
_face_mesh = None

def get_face_mesh():
    global _face_mesh
    if _face_mesh is None:
        _face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.5,
        )
    return _face_mesh


# ── Lip polygon mask ─────────────────────────────────────────────
def get_lip_mask(face_np, dilate=15, blur_k=31):
    """
    face_np : [H, W, 3] uint8 BGR
    returns : float32 [H, W] soft mask (0~1)
              None if detection failed
    """
    H, W = face_np.shape[:2]
    result = get_face_mesh().process(cv2.cvtColor(face_np, cv2.COLOR_BGR2RGB))

    if not result.multi_face_landmarks:
        return None

    lm  = result.multi_face_landmarks[0].landmark
    pts = np.array(
        [[int(lm[i].x * W), int(lm[i].y * H)] for i in LIP_LANDMARKS],
        dtype=np.int32,
    )

    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    if dilate > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1)
        )
        mask = cv2.dilate(mask, kernel)

    blur_k = blur_k | 1
    soft   = cv2.GaussianBlur(mask.astype(np.float32) / 255.0,
                               (blur_k, blur_k), 0)
    return soft


# ── Fallback: ellipse mask ────────────────────────────────────────
def get_ellipse_mask(H, W, x1, y1, x2, y2, dilate=15, blur_k=31):
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    aw     = (x2 - x1) // 2 + dilate
    ah     = (y2 - y1) // 2 + dilate
    mask   = np.zeros((H, W), dtype=np.float32)
    cv2.ellipse(mask, (cx, cy), (aw, ah), 0, 0, 360, 1.0, -1)
    blur_k = blur_k | 1
    return cv2.GaussianBlur(mask, (blur_k, blur_k), 0)


# ── 단일 프레임 blending ──────────────────────────────────────────
def blend_lip_to_face_np(face_np, lip_np, x1, y1, x2, y2,
                          dilate=15, blur_k=31):
    """
    face_np : [H, W, 3] uint8 BGR
    lip_np  : [y2-y1, x2-x1, 3] uint8 BGR  (원본 bbox 크기에 맞게 미리 resize)
    """
    # 1. canvas = face 복사 후 bbox 위치에 lip 삽입
    canvas = face_np.copy()
    canvas[y1:y2, x1:x2] = lip_np

    # 2. soft mask (lip polygon → dilate → blur)
    H, W = face_np.shape[:2]
    mask = get_ellipse_mask(H, W, x1, y1, x2, y2, dilate, blur_k)

    mask3  = mask[:, :, np.newaxis]
    result = (mask3 * canvas.astype(np.float32) +
              (1 - mask3) * face_np.astype(np.float32))
    return np.clip(result, 0, 255).astype(np.uint8)


# ── 16-frame batch blending ───────────────────────────────────────
def paste_lips_to_face_blended(face_tensor, pred_lips, lip_meta,
                                dilate=15, blur_k=31):
    """
    face_tensor : [16, 3, 256, 256]  float32 [-1, 1]
    pred_lips   : [16, 3, 96,  96]   float32 [-1, 1]
    lip_meta    : [16, 6]  numpy or torch (valid, _, x1, y1, x2, y2)
    returns     : [16, 3, 256, 256]  float32 [-1, 1]
    """
    def to_np(t):
        return ((t.clamp(-1, 1) + 1) / 2 * 255)\
               .permute(1, 2, 0).cpu().numpy().astype(np.uint8)

    def to_tensor(arr, device):
        return torch.tensor(arr).permute(2, 0, 1).float().to(device) / 127.5 - 1.0

    if isinstance(lip_meta, torch.Tensor):
        lip_meta = lip_meta.cpu().numpy()

    result = face_tensor.clone()
    device = face_tensor.device

    for f in range(min(N_FRAMES, face_tensor.shape[0])):
        valid, _, x1, y1, x2, y2 = lip_meta[f].tolist()
        if valid != 1:
            continue

        x1i = max(0,   min(255, int(x1)))
        x2i = max(1,   min(256, int(x2)))
        y1i = max(0,   min(255, int(y1)))
        y2i = max(1,   min(256, int(y2)))
        if y2i <= y1i or x2i <= x1i:
            continue

        face_np = to_np(face_tensor[f])
        lip_np  = cv2.resize(
            cv2.cvtColor(to_np(pred_lips[f]), cv2.COLOR_RGB2BGR),
            (x2i - x1i, y2i - y1i)
        )

        blended = blend_lip_to_face_np(
            cv2.cvtColor(face_np, cv2.COLOR_RGB2BGR),
            lip_np, x1i, y1i, x2i, y2i,
            dilate=dilate, blur_k=blur_k,
        )
        result[f] = to_tensor(
            cv2.cvtColor(blended, cv2.COLOR_BGR2RGB), device
        )

    return result