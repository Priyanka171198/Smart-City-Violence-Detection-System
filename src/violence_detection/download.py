from pathlib import Path


DATASET_ID = "mohamedmustafa/real-life-violence-situations-dataset"


def download_dataset(dataset_id: str = DATASET_ID) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Install kagglehub first: python -m pip install kagglehub") from exc

    return Path(kagglehub.dataset_download(dataset_id))

