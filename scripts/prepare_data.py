"""Download TensorFlow flower photos and split into data/train and data/test."""

from __future__ import annotations

import random
import shutil
import tarfile
from pathlib import Path

from tensorflow.keras.utils import get_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "data" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "test"
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

# Cap per class to keep training fast on CPU while remaining representative
MAX_PER_CLASS = int(__import__("os").getenv("MAX_PER_CLASS", "200"))
TEST_RATIO = 0.2
SEED = 42


def download_flowers() -> Path:
    archive = get_file(
        "flower_photos.tgz",
        "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",
        extract=False,
    )
    archive_path = Path(archive)
    extract_root = archive_path.parent / "flower_photos_extracted"
    photos_dir = extract_root / "flower_photos"
    if not photos_dir.exists():
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(extract_root)
    return photos_dir


def reset_split_dirs() -> None:
    for root in (TRAIN_DIR, TEST_DIR):
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True, exist_ok=True)
        for cls in CLASS_NAMES:
            (root / cls).mkdir(parents=True, exist_ok=True)


def split_dataset(source: Path) -> dict:
    random.seed(SEED)
    reset_split_dirs()
    summary = {}

    for cls in CLASS_NAMES:
        src = source / cls
        images = [
            p
            for p in src.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        random.shuffle(images)
        images = images[:MAX_PER_CLASS]
        n_test = max(1, int(len(images) * TEST_RATIO))
        test_imgs = images[:n_test]
        train_imgs = images[n_test:]

        for p in train_imgs:
            shutil.copy2(p, TRAIN_DIR / cls / p.name)
        for p in test_imgs:
            shutil.copy2(p, TEST_DIR / cls / p.name)

        summary[cls] = {"train": len(train_imgs), "test": len(test_imgs)}
        print(f"{cls}: train={len(train_imgs)} test={len(test_imgs)}")

    return summary


def main() -> None:
    print("Downloading flower dataset (one-time)...")
    photos = download_flowers()
    print(f"Source: {photos}")
    summary = split_dataset(photos)
    print("Done.", summary)


if __name__ == "__main__":
    main()
