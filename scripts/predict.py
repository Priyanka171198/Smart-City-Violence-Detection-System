import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.violence_detection.inference import load_checkpoint, predict_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict violence in one video")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=5, help="Number of clips to average across the video")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, config = load_checkpoint(args.checkpoint, device=device)
    result = predict_video(model, args.video, config=config, device=device, clips=args.clips)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
