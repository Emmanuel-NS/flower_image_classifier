"""CLI trigger for model retraining (same path used by the API button)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import DEFAULT_MODEL_PATH, retrain_from_directories  # noqa: E402
from preprocessing import CLASS_NAMES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrain flower classifier from disk data")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from scratch instead of continuing from flower_classifier.h5",
    )
    args = parser.parse_args()

    train_dir = PROJECT_ROOT / "data" / "train"
    retrain_dir = PROJECT_ROOT / "data" / "retrain"
    for c in CLASS_NAMES:
        (retrain_dir / c).mkdir(parents=True, exist_ok=True)

    print("Retraining with dirs:", train_dir, retrain_dir)
    metrics = retrain_from_directories(
        data_dirs=[train_dir, retrain_dir],
        output_path=DEFAULT_MODEL_PATH,
        epochs=args.epochs,
        use_existing_as_pretrained=not args.no_pretrained,
    )
    print("Saved:", DEFAULT_MODEL_PATH)
    for k in ["accuracy", "loss", "precision", "recall", "f1_score", "n_train"]:
        print(f"  {k}: {metrics.get(k)}")


if __name__ == "__main__":
    main()
