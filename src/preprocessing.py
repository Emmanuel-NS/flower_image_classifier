"""Image preprocessing utilities for the flower classification pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image to RGB."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def load_image(path: str | Path) -> Image.Image:
    """Load an image from disk as RGB."""
    return ensure_rgb(Image.open(path))


def resize_image(image: Image.Image, size: Tuple[int, int] = IMG_SIZE) -> Image.Image:
    """Resize using bilinear resampling."""
    return image.resize(size, Image.BILINEAR)


def normalize_image(image: Image.Image) -> np.ndarray:
    """
    Resize and scale pixel values to [0, 1].

    Returns:
        float32 array with shape (H, W, 3)
    """
    resized = resize_image(ensure_rgb(image), IMG_SIZE)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return array


def preprocess_for_model(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """
    Prepare a single image for model inference.

    Accepts a PIL image, file path, or numpy array and returns a batch
    tensor with shape (1, 224, 224, 3).
    """
    if isinstance(image, (str, Path)):
        image = load_image(image)
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        image = Image.fromarray(image)
        image = ensure_rgb(image)

    array = normalize_image(image)
    return np.expand_dims(array, axis=0)


def is_image_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in ALLOWED_EXTENSIONS


def list_images(directory: str | Path, recursive: bool = True) -> List[Path]:
    """List image files under a directory."""
    root = Path(directory)
    if not root.exists():
        return []
    pattern = "**/*" if recursive else "*"
    return sorted([p for p in root.glob(pattern) if p.is_file() and is_image_file(p)])


def infer_label_from_path(path: Path, class_names: Sequence[str] = CLASS_NAMES) -> Optional[str]:
    """Infer class label from a parent folder name."""
    for part in path.parts:
        if part.lower() in {c.lower() for c in class_names}:
            # return canonical casing
            for c in class_names:
                if c.lower() == part.lower():
                    return c
    return None


def load_labeled_dataset(
    root: str | Path,
    class_names: Sequence[str] = CLASS_NAMES,
    max_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load images from class subfolders: root/class_name/*.jpg

    Args:
        max_per_class: optional cap per class (keeps cloud retrain memory-safe)

    Returns:
        X: (N, H, W, 3) float32
        y: (N,) integer class indices
        paths: list of file paths as strings
    """
    root = Path(root)
    images: List[np.ndarray] = []
    labels: List[int] = []
    paths: List[str] = []

    for idx, class_name in enumerate(class_names):
        class_dir = root / class_name
        if not class_dir.exists():
            continue
        files = list_images(class_dir, recursive=True)
        if max_per_class is not None:
            files = files[: max(0, int(max_per_class))]
        for img_path in files:
            try:
                arr = normalize_image(load_image(img_path))
                images.append(arr)
                labels.append(idx)
                paths.append(str(img_path))
            except Exception:
                # Skip unreadable/corrupt files during bulk loads
                continue

    if not images:
        return (
            np.empty((0, *IMG_SIZE, 3), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            [],
        )

    return np.stack(images), np.asarray(labels, dtype=np.int32), paths


def save_uploaded_image(file_bytes: bytes, destination: str | Path) -> Path:
    """Persist uploaded bytes as an image file after basic validation."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    from io import BytesIO

    image = ensure_rgb(Image.open(BytesIO(file_bytes)))
    # always store as JPEG for consistency
    if destination.suffix.lower() not in ALLOWED_EXTENSIONS:
        destination = destination.with_suffix(".jpg")
    image.save(destination, format="JPEG", quality=95)
    return destination


def class_distribution(root: str | Path, class_names: Sequence[str] = CLASS_NAMES) -> dict:
    """Count images per class under a dataset root."""
    root = Path(root)
    counts = {}
    for name in class_names:
        counts[name] = len(list_images(root / name))
    return counts


def merge_dataset_stats(*roots: str | Path) -> dict:
    """Sum class counts across several roots."""
    totals = {name: 0 for name in CLASS_NAMES}
    for root in roots:
        for name, count in class_distribution(root).items():
            totals[name] += count
    return totals
