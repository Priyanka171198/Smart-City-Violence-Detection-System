from pathlib import Path

import torch

from .config import VideoConfig
from .data import CLASS_NAMES
from .model import build_model
from .video import load_video_clip_tensors


def load_checkpoint(checkpoint_path: str | Path, device: str | torch.device = "cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = VideoConfig.from_dict(checkpoint.get("video_config", {}))
    model = build_model(num_classes=len(CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, config


@torch.inference_mode()
def predict_video(
    model: torch.nn.Module,
    video_path: str | Path,
    config: VideoConfig,
    device: str | torch.device = "cpu",
    clips: int = 5,
) -> dict:
    videos = load_video_clip_tensors(video_path, config, clips=clips).to(device)
    logits = model(videos)
    probabilities = torch.softmax(logits, dim=1).mean(dim=0).cpu()
    pred = int(probabilities.argmax().item())
    return {
        "label": CLASS_NAMES[pred],
        "class_index": pred,
        "non_violence_probability": float(probabilities[0].item()),
        "violence_probability": float(probabilities[1].item()),
        "clips": clips,
    }
