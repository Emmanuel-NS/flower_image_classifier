"""Train the flower classifier and save models/flower_classifier.h5."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model import DEFAULT_MODEL_PATH, evaluate_model, save_model, train_model  # noqa: E402
from preprocessing import load_labeled_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--pretrained",
        type=str,
        default=None,
        help="Optional existing .h5 checkpoint to continue training from",
    )
    args = parser.parse_args()

    train_dir = PROJECT_ROOT / "data" / "train"
    test_dir = PROJECT_ROOT / "data" / "test"

    if not any(train_dir.glob("**/*.*")):
        raise SystemExit("No training data found. Run: python scripts/prepare_data.py")

    print("Training model...")
    model, metrics = train_model(
        train_dir=train_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pretrained_path=args.pretrained,
    )

    if any(test_dir.glob("**/*.*")):
        X_test, y_test, _ = load_labeled_dataset(test_dir)
        test_metrics = evaluate_model(model, X_test, y_test)
        metrics["test"] = test_metrics
        print(
            "Test metrics:",
            {k: test_metrics[k] for k in ["accuracy", "loss", "precision", "recall", "f1_score"]},
        )

    path = save_model(model, DEFAULT_MODEL_PATH, metrics=metrics)
    print(f"Saved model to {path}")
    print(
        "Val metrics:",
        {k: metrics[k] for k in ["accuracy", "loss", "precision", "recall", "f1_score"]},
    )


if __name__ == "__main__":
    main()
