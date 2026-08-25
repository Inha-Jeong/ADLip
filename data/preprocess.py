# /home/ihjung/2026/ADLip/data/preprocess.py

import os
import cv2
import math
import librosa
import numpy as np
import mediapipe as mp
import subprocess
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoFeatureExtractor, WhisperModel

# 립 랜드마크 인덱스
LIP_LANDMARKS = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146
]

# 눈 랜드마크 (아핀 변환용)
LEFT_EYE  = 33
RIGHT_EYE = 263


# ──────────────────────────────────────────
# 오디오 추출
# ──────────────────────────────────────────
def extract_audio(video_path, out_path):
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-ar", "16000", "-ac", "1",
        "-vn", str(out_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


# ──────────────────────────────────────────
# 아핀 변환 + 립 크롭
# ──────────────────────────────────────────
def align_and_crop_lip(frame, landmarks, face_mesh_static, img_size=96, pad=10):
    h, w = frame.shape[:2]

    lx = int(landmarks[LEFT_EYE].x * w)
    ly = int(landmarks[LEFT_EYE].y * h)
    rx = int(landmarks[RIGHT_EYE].x * w)
    ry = int(landmarks[RIGHT_EYE].y * h)

    angle = math.degrees(math.atan2(ry - ly, rx - lx))
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    aligned = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR)

    # 매번 새로 만들지 않고 받아온 인스턴스 재사용
    result = face_mesh_static.process(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))

    if not result.multi_face_landmarks:
        return None

    lm = result.multi_face_landmarks[0].landmark
    xs = [int(lm[i].x * w) for i in LIP_LANDMARKS]
    ys = [int(lm[i].y * h) for i in LIP_LANDMARKS]

    x1 = max(0, min(xs) - pad)
    x2 = min(w, max(xs) + pad)
    y1 = max(0, min(ys) - pad)
    y2 = min(h, max(ys) + pad)

    lip = aligned[y1:y2, x1:x2]
    if lip.size == 0:
        return None

    return cv2.resize(lip, (img_size, img_size))


# ──────────────────────────────────────────
# Whisper feature 추출기
# ──────────────────────────────────────────
class WhisperFeatureExtractor:
    def __init__(self, model_name="openai/whisper-tiny", device="cuda"):
        self.device = device
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WhisperModel.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def extract(self, wav_path, fps=25):
        audio, sr = librosa.load(wav_path, sr=16000)
        assert sr == 16000

        # 30초 단위로 분할 (Whisper 입력 제한)
        segment_length = 30 * sr
        segments = [audio[i:i + segment_length]
                    for i in range(0, len(audio), segment_length)]

        all_features = []
        for seg in segments:
            inp = self.feature_extractor(
                seg, return_tensors="pt", sampling_rate=sr
            ).input_features.to(self.device)
            feat = self.model.encoder(inp).last_hidden_state  # [1, T, 384]
            all_features.append(feat)

        whisper_feature = torch.cat(all_features, dim=1)  # [1, T_total, 384]

        # 실제 오디오 길이에 맞게 trim
        audio_fps = 50
        actual_length = math.floor((len(audio) / sr) * audio_fps)
        whisper_feature = whisper_feature[:, :actual_length, :]  # [1, T, 384]

        # 프레임별 feature 슬라이싱
        # whisper 50fps, 영상 25fps → 프레임 i = whisper token i*2
        whisper_idx_multiplier = audio_fps / fps
        num_frames = math.floor((len(audio) / sr) * fps)

        frame_features = []
        for i in range(num_frames):
            idx = min(
                math.floor(i * whisper_idx_multiplier),
                whisper_feature.shape[1] - 1
            )
            frame_features.append(whisper_feature[0, idx, :].cpu().numpy())

        return np.array(frame_features)  # [num_frames, 384]


# ──────────────────────────────────────────
# 영상 하나 처리
# ──────────────────────────────────────────
def process_video(video_path, out_dir, whisper_extractor, img_size=96):
    video_path = Path(video_path)
    video_name = video_path.stem
    save_dir   = Path(out_dir) / video_name
    frames_dir = save_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    audio_path = save_dir / "audio.wav"
    extract_audio(video_path, audio_path)

    audio_feature = whisper_extractor.extract(str(audio_path), fps=25)

    mp_face_mesh = mp.solutions.face_mesh

    # video용 (dynamic)
    face_mesh_video = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )
    # 아핀 변환 후 재검출용 (static)
    face_mesh_static = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    cap = cv2.VideoCapture(str(video_path))
    frame_idx = 0
    saved_indices = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = face_mesh_video.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if result.multi_face_landmarks:
            lm  = result.multi_face_landmarks[0].landmark
            lip = align_and_crop_lip(frame, lm, face_mesh_static, img_size=img_size)

            if lip is not None:
                cv2.imwrite(str(frames_dir / f"{frame_idx:05d}.png"), lip)
                saved_indices.append(frame_idx)

        frame_idx += 1

    cap.release()
    face_mesh_video.close()
    face_mesh_static.close()

    saved_indices   = np.array(saved_indices)
    valid_mask      = saved_indices < len(audio_feature)
    valid_indices   = saved_indices[valid_mask]
    aligned_feature = audio_feature[valid_indices]

    np.save(str(save_dir / "audio_feature.npy"), aligned_feature)
    np.save(str(save_dir / "frame_indices.npy"),  valid_indices)

    print(f"{video_name}: frames={len(valid_indices)}, feature={aligned_feature.shape}")
    return len(valid_indices)

# ──────────────────────────────────────────
# 전체 처리
# ──────────────────────────────────────────
# process_all 함수만 수정
def process_all(video_dir, out_dir, img_size=96):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    whisper_extractor = WhisperFeatureExtractor(device=device)

    video_dir = Path(video_dir)
    videos    = sorted(video_dir.glob("*.mp4"))
    print(f"총 {len(videos)}개 영상 처리 시작")

    for video_path in tqdm(videos):
        # 이미 처리된 영상 건너뛰기
        video_name = video_path.stem
        save_dir = Path(out_dir) / video_name
        if (save_dir / "audio_feature.npy").exists():
            print(f"{video_name}: 이미 처리됨, 건너뜀")
            continue

        try:
            process_video(video_path, out_dir, whisper_extractor, img_size=img_size)
        except Exception as e:
            print(f"{video_path.name} 실패: {e}")


if __name__ == "__main__":
    process_all(
        video_dir="/media/HDD/ihjung/HDTF/videos",
        out_dir="/media/HDD/ihjung/HDTF/processed",
        img_size=96
    )