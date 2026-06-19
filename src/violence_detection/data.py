from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from .config import VideoConfig
from .video import VIDEO_EXTENSIONS, load_video_tensor


LABEL_ALIASES = {
    "violence": 1,
    "violent": 1,
    "fight": 1,
    "fights": 1,
    "nonviolence": 0,
    "non-violence": 0,
    "non_violence": 0,
    "normal": 0,
    "nonviolent": 0,
}

CLASS_NAMES = ["NonViolence", "Violence"]


def resolve_dataset_root(data_dir: str | Path) -> Path:
    root = Path(data_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    direct = root / "Real Life Violence Dataset"
    if direct.exists():
        return direct

    nested = root / "real life violence situations" / "Real Life Violence Dataset"
    if nested.exists():
        return nested

    return root


def infer_label(path: Path) -> int | None:
    for parent in [path.parent, *path.parents]:
        name = parent.name.lower().replace(" ", "").replace("_", "").replace("-", "")
        if name in {"violence", "violent", "fight", "fights"}:
            return 1
        if name in {"nonviolence", "normal", "nonviolent"}:
            return 0
    return None


def scan_videos(data_dir: str | Path) -> list[tuple[Path, int]]:
    root = resolve_dataset_root(data_dir)

    samples: list[tuple[Path, int]] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        label = infer_label(path)
        if label is not None:
            samples.append((path, label))

    if not samples:
        raise ValueError(
            f"No labeled videos found under {root}. Expected folders like Violence and NonViolence."
        )
    return samples


def make_splits(
    samples: list[tuple[Path, int]],
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    if val_size < 0 or test_size < 0 or val_size + test_size >= 1:
        raise ValueError("--val-size and --test-size must be non-negative and sum to less than 1")

    rng = random.Random(seed)
    by_label: dict[int, list[tuple[Path, int]]] = {}
    for sample in samples:
        by_label.setdefault(sample[1], []).append(sample)

    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    test: list[tuple[Path, int]] = []

    for label_samples in by_label.values():
        rng.shuffle(label_samples)
        total = len(label_samples)
        test_count = round(total * test_size)
        val_count = round(total * val_size)
        test.extend(label_samples[:test_count])
        val.extend(label_samples[test_count : test_count + val_count])
        train.extend(label_samples[test_count + val_count :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


class ViolenceVideoDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], config: VideoConfig) -> None:
        self.samples = samples
        self.config = config

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        video_path, label = self.samples[index]
        video = load_video_tensor(video_path, self.config)
        return video, torch.tensor(label, dtype=torch.long)
