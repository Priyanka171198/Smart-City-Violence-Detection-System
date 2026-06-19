from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import VideoConfig
from .data import CLASS_NAMES


def accuracy_score(labels: list[int], predictions: list[int]) -> float:
    if not labels:
        return 0.0
    correct = sum(int(label == pred) for label, pred in zip(labels, predictions))
    return correct / len(labels)


def confusion_matrix(labels: list[int], predictions: list[int], num_classes: int) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for label, pred in zip(labels, predictions):
        matrix[label][pred] += 1
    return matrix


def classification_report(labels: list[int], predictions: list[int]) -> str:
    matrix = confusion_matrix(labels, predictions, len(CLASS_NAMES))
    lines = ["class          precision    recall  f1-score   support"]
    for index, name in enumerate(CLASS_NAMES):
        true_positive = matrix[index][index]
        predicted_positive = sum(row[index] for row in matrix)
        actual_positive = sum(matrix[index])
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / actual_positive if actual_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lines.append(f"{name:<14}{precision:>9.4f}{recall:>10.4f}{f1:>10.4f}{actual_positive:>10}")
    return "\n".join(lines)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    losses = []
    predictions = []
    labels = []

    for videos, targets in tqdm(loader, leave=False):
        videos = videos.to(device)
        targets = targets.to(device)

        with torch.set_grad_enabled(is_train):
            logits = model(videos)
            loss = criterion(logits, targets)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        losses.append(float(loss.detach().cpu().item()))
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        labels.extend(targets.detach().cpu().tolist())

    return sum(losses) / max(len(losses), 1), accuracy_score(labels, predictions)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    predictions = []
    labels = []

    for videos, targets in tqdm(loader, leave=False):
        videos = videos.to(device)
        logits = model(videos)
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        labels.extend(targets.cpu().tolist())

    return {
        "accuracy": accuracy_score(labels, predictions),
        "confusion_matrix": confusion_matrix(labels, predictions, len(CLASS_NAMES)),
        "report": classification_report(labels, predictions),
    }


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    video_config: VideoConfig,
    epoch: int,
    val_accuracy: float,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "video_config": video_config.to_dict(),
            "epoch": epoch,
            "val_accuracy": val_accuracy,
            "classes": CLASS_NAMES,
        },
        path,
    )
