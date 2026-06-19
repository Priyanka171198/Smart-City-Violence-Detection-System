from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import VideoConfig


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm"}


def _open_capture(video_path: str | Path):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required. Install it with: python -m pip install opencv-python") from exc

    path = str(video_path)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")
    return capture


def read_video_frames(video_path: str | Path, num_frames: int) -> np.ndarray:
    import cv2

    capture = _open_capture(video_path)

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        indices = list(range(num_frames))
    else:
        indices = np.linspace(0, max(frame_count - 1, 0), num_frames).astype(int).tolist()

    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    capture.release()

    if not frames:
        raise ValueError(f"No frames could be decoded from: {path}")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return np.stack(frames[:num_frames], axis=0)


def read_video_clip(video_path: str | Path, num_frames: int, center_fraction: float) -> np.ndarray:
    import cv2

    capture = _open_capture(video_path)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        return read_video_frames(video_path, num_frames)

    center_fraction = min(max(center_fraction, 0.0), 1.0)
    center = int(round(center_fraction * max(frame_count - 1, 0)))
    start = max(0, center - num_frames // 2)
    end = min(frame_count - 1, start + num_frames - 1)
    start = max(0, end - num_frames + 1)
    indices = np.linspace(start, end, num_frames).astype(int).tolist()

    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    capture.release()

    if not frames:
        raise ValueError(f"No frames could be decoded from: {video_path}")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return np.stack(frames[:num_frames], axis=0)


def preprocess_frames(frames: np.ndarray, config: VideoConfig) -> torch.Tensor:
    tensor = torch.from_numpy(frames).float() / 255.0
    tensor = tensor.permute(0, 3, 1, 2)
    tensor = F.interpolate(
        tensor,
        size=(config.image_size, config.image_size),
        mode="bilinear",
        align_corners=False,
    )

    mean = torch.tensor(config.mean).view(1, 3, 1, 1)
    std = torch.tensor(config.std).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    return tensor.permute(1, 0, 2, 3).contiguous()


def load_video_tensor(video_path: str | Path, config: VideoConfig) -> torch.Tensor:
    frames = read_video_frames(video_path, config.frames)
    return preprocess_frames(frames, config)


def load_video_clip_tensors(video_path: str | Path, config: VideoConfig, clips: int) -> torch.Tensor:
    if clips <= 1:
        return load_video_tensor(video_path, config).unsqueeze(0)

    fractions = np.linspace(0.15, 0.85, clips)
    tensors = [
        preprocess_frames(read_video_clip(video_path, config.frames, float(fraction)), config)
        for fraction in fractions
    ]
    return torch.stack(tensors, dim=0)
