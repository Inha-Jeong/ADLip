import sys, cv2
import numpy as np
from pathlib import Path
import mediapipe as mp

sys.path.insert(0, "/home/ihjung/2026/ADLip2")

DATA_ROOT   = Path("/media/HDD/ihjung/HDTF/processed")
TOP_K       = 20
SAMPLE_STEP = 3
UPPER_INNER = [82, 13, 312, 81, 311]
LOWER_INNER = [87, 14, 317, 178, 402]
MOUTH_LEFT  = 78
MOUTH_RIGHT = 308


def get_mouth_opening(landmarks, img_h, img_w):
    upper_y     = np.mean([landmarks[i].y * img_h for i in UPPER_INNER])
    lower_y     = np.mean([landmarks[i].y * img_h for i in LOWER_INNER])
    mouth_width = abs(landmarks[MOUTH_LEFT].x * img_w - landmarks[MOUTH_RIGHT].x * img_w)
    return abs(lower_y - upper_y) / (mouth_width + 1e-6)


def process_video(video_dir, face_mesh):
    face_dir  = video_dir / "face_frames"
    lip_dir   = video_dir / "frames"
    meta_path = video_dir / "lip_meta.npy"

    if not face_dir.exists() or not meta_path.exists():
        return None, None
    if not lip_dir.exists() or not any(lip_dir.glob("*.png")):
        return None, None

    face_paths = sorted(face_dir.glob("*.png"))
    lip_meta   = np.load(str(meta_path))
    n          = min(len(face_paths), len(lip_meta))
    if n < 50:
        return None, None

    openings = {}
    for i in range(0, n, SAMPLE_STEP):
        if lip_meta[i, 0] != 1:
            continue
        img = cv2.imread(str(face_paths[i]))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(gray, cv2.CV_64F).var() < 50:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w    = img_rgb.shape[:2]
        result  = face_mesh.process(img_rgb)
        if not result.multi_face_landmarks:
            continue
        lm = result.multi_face_landmarks[0].landmark
        openings[i] = get_mouth_opening(lm, h, w)

    if not openings:
        return None, None

    sorted_frames = sorted(openings.items(), key=lambda x: x[1])
    k             = min(TOP_K, len(sorted_frames))
    candidates    = [idx for idx, _ in sorted_frames[:k]]
    min_opening   = sorted_frames[0][1]
    return candidates, min_opening


def main():
    videos = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()])
    print(f"총 {len(videos)}개 비디오", flush=True)

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    success = skip = 0
    for i, video_dir in enumerate(videos):
        cache_path = video_dir / "closed_candidates.npy"
        score_path = video_dir / "closed_min_score.npy"

        if cache_path.exists() and score_path.exists():
            success += 1
            continue

        candidates, min_opening = process_video(video_dir, face_mesh)

        if candidates is None:
            candidates  = [0]
            min_opening = 999.0
            skip += 1
        else:
            success += 1

        np.save(str(cache_path), np.array(candidates))
        np.save(str(score_path), np.array(min_opening))

        if i % 10 == 0:
            s = f"{min_opening:.3f}" if min_opening != 999.0 else "fallback"
            print(f"  [{i}/{len(videos)}] {video_dir.name} | opening={s} | n={len(candidates)}", flush=True)

    face_mesh.close()
    print(f"\n완료: success={success} skip={skip}", flush=True)


if __name__ == "__main__":
    main()
