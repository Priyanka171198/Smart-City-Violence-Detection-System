import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.violence_detection.download import DATASET_ID, download_dataset


def main() -> None:
    path = download_dataset(DATASET_ID)
    print("Path to dataset files:", path)


if __name__ == "__main__":
    main()
