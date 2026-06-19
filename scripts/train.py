import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.violence_detection.config import VideoConfig
from src.violence_detection.data import ViolenceVideoDataset, make_splits, scan_videos
from src.violence_detection.download import download_dataset
from src.violence_detection.model import build_model
from src.violence_detection.training import evaluate, run_epoch, save_checkpoint, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train C3D violence detector")
    parser.add_argument("--data-dir", type=Path, default=None, help="Dataset root directory")
    parser.add_argument("--download", action="store_true", help="Download dataset with kagglehub")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_c3d.pt"))
    parser.add_argument("--dry-run", action="store_true", help="Decode one batch and run one forward pass")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    data_dir = args.data_dir
    if args.download:
        data_dir = download_dataset()
        print("Path to dataset files:", data_dir)
    if data_dir is None:
        raise SystemExit("Pass --data-dir /path/to/dataset or use --download")

    config = VideoConfig(frames=args.frames, image_size=args.image_size)
    samples = scan_videos(data_dir)
    train_samples, val_samples, test_samples = make_splits(
        samples,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    print(
        json.dumps(
            {
                "total": len(samples),
                "train": len(train_samples),
                "val": len(val_samples),
                "test": len(test_samples),
            },
            indent=2,
        )
    )

    train_loader = DataLoader(
        ViolenceVideoDataset(train_samples, config),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ViolenceVideoDataset(val_samples, config),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        ViolenceVideoDataset(test_samples, config),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = select_device() if args.device == "auto" else torch.device(args.device)
    print(f"Using device: {device}")

    model = build_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    if args.dry_run:
        videos, targets = next(iter(train_loader))
        videos = videos.to(device)
        logits = model(videos)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "batch_shape": list(videos.shape),
                    "target_shape": list(targets.shape),
                    "logit_shape": list(logits.shape),
                },
                indent=2,
            )
        )
        return

    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(args.checkpoint, model, config, epoch, val_acc)
            print(f"Saved best checkpoint: {args.checkpoint}")

    best_model = build_model(num_classes=2).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    best_model.load_state_dict(checkpoint["model_state"])
    metrics = evaluate(best_model, test_loader, device)
    print("Test metrics:")
    print(json.dumps({k: v for k, v in metrics.items() if k != "report"}, indent=2))
    print(metrics["report"])


if __name__ == "__main__":
    main()
