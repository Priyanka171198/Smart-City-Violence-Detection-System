import torch

from src.violence_detection.config import VideoConfig
from src.violence_detection.model import build_model


def test_c3d_forward_shape() -> None:
    config = VideoConfig(frames=16, image_size=112)
    model = build_model(num_classes=2)
    x = torch.randn(1, 3, config.frames, config.image_size, config.image_size)
    y = model(x)
    assert y.shape == (1, 2)

