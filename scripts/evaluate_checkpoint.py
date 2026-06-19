import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.violence_detection.data import CLASS_NAMES, scan_videos
from src.violence_detection.inference import load_checkpoint, predict_video
from src.violence_detection.training import accuracy_score, classification_report, confusion_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on labeled videos")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=1)
    parser.add_argument("--limit-per-class", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device

    model, config = load_checkpoint(args.checkpoint, device=device)
    samples = scan_videos(args.data_dir)
    selected = []
    counts = {0: 0, 1: 0}
    for path, label in samples:
        if counts[label] < args.limit_per_class:
            selected.append((path, label))
            counts[label] += 1

    labels = []
    predictions = []
    mistakes = []
    for path, label in selected:
        result = predict_video(model, path, config=config, device=device, clips=args.clips)
        pred = int(result["class_index"])
        labels.append(label)
        predictions.append(pred)
        if pred != label:
            mistakes.append(
                {
                    "video": str(path),
                    "true": CLASS_NAMES[label],
                    "predicted": CLASS_NAMES[pred],
                    "violence_probability": round(result["violence_probability"], 4),
                }
            )

    print(
        json.dumps(
            {
                "device": device,
                "clips": args.clips,
                "evaluated": len(selected),
                "accuracy": accuracy_score(labels, predictions),
                "confusion_matrix": confusion_matrix(labels, predictions, len(CLASS_NAMES)),
                "classes": CLASS_NAMES,
                "first_mistakes": mistakes[:10],
            },
            indent=2,
        )
    )
    print(classification_report(labels, predictions))


if __name__ == "__main__":
    main()

