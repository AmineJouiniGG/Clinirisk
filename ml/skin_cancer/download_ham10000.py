"""Download HAM10000 from Kaggle using KaggleHub."""

import sys
from pathlib import Path

DATASET_SLUG = "kmader/skin-cancer-mnist-ham10000"


def download(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    try:
        import kagglehub
    except ImportError as error:
        raise RuntimeError(
            "KaggleHub is missing. Install ml/skin_cancer/requirements.txt."
        ) from error

    kagglehub.dataset_download(DATASET_SLUG, output_dir=str(destination))


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/ham10000")
    download(target)
