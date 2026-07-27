"""Model creation, persistence, evaluation, and retraining."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from preprocessing import CLASS_NAMES, IMG_SIZE, load_labeled_dataset

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "flower_classifier.h5"
DEFAULT_META_PATH = DEFAULT_MODEL_DIR / "flower_classifier_meta.json"


def set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model(
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = 1e-4,
    dropout_rate: float = 0.3,
    trainable_base: bool = False,
) -> keras.Model:
    """
    Transfer-learning classifier on MobileNetV2.

    Optimization techniques used:
    - Pretrained ImageNet backbone
    - Dropout regularization
    - Adam optimizer
    - Softmax multi-class head
    """
    base = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = trainable_base

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    # MobileNetV2 expects pixels in [-1, 1]
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="flower_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_default_callbacks(patience: int = 3) -> list:
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(1, patience - 1),
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_model(
    train_dir: str | Path,
    val_dir: Optional[str | Path] = None,
    epochs: int = 8,
    batch_size: int = 16,
    validation_split: float = 0.2,
    pretrained_path: Optional[str | Path] = None,
    fine_tune: bool = False,
) -> Tuple[keras.Model, Dict[str, Any]]:
    """
    Train (or continue training) the flower classifier.

    If pretrained_path is provided, that checkpoint is loaded and used as the
    starting point — this is the retraining path required by the assignment.
    """
    set_seeds()
    X, y, _ = load_labeled_dataset(train_dir)
    if len(X) == 0:
        raise ValueError(f"No training images found under {train_dir}")

    if val_dir:
        X_val, y_val, _ = load_labeled_dataset(val_dir)
        X_train, y_train = X, y
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=validation_split,
            random_state=42,
            stratify=y if len(np.unique(y)) > 1 else None,
        )

    if pretrained_path and Path(pretrained_path).exists():
        model = keras.models.load_model(pretrained_path)
        # Keep a lower LR when continuing from a previous checkpoint
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=5e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        if fine_tune:
            for layer in model.layers:
                if isinstance(layer, keras.Model):
                    layer.trainable = True
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-5),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
    else:
        model = build_model(trainable_base=False)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_default_callbacks(),
        verbose=1,
    )

    metrics = evaluate_model(model, X_val, y_val)
    metrics["history"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metrics["n_train"] = int(len(X_train))
    metrics["n_val"] = int(len(X_val))
    metrics["trained_at"] = datetime.now(timezone.utc).isoformat()
    return model, metrics


def evaluate_model(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute accuracy, loss, precision, recall, F1 and a classification report."""
    if len(X) == 0:
        return {
            "accuracy": 0.0,
            "loss": None,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "classification_report": {},
        }

    loss, accuracy = model.evaluate(X, y, verbose=0)
    probs = model.predict(X, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    present = sorted(set(y.tolist()) | set(y_pred.tolist()))
    labels = present
    names = [class_names[i] for i in labels if i < len(class_names)]

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "keras_accuracy": float(accuracy),
        "loss": float(loss),
        "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y,
            y_pred,
            labels=labels,
            target_names=names,
            zero_division=0,
            output_dict=True,
        ),
    }


def save_model(
    model: keras.Model,
    path: str | Path = DEFAULT_MODEL_PATH,
    metrics: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)

    meta = {
        "class_names": CLASS_NAMES,
        "img_size": list(IMG_SIZE),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "model_path": str(path),
        "metrics": metrics or {},
    }
    meta_path = path.with_name(path.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> keras.Model:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train the model first "
            "(run scripts/train_model.py or use the retrain endpoint)."
        )
    return keras.models.load_model(path)


def load_metadata(path: str | Path = DEFAULT_META_PATH) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        # fall back to sibling of default model
        alt = Path(DEFAULT_MODEL_PATH).with_name("flower_classifier_meta.json")
        path = alt if alt.exists() else path
    if not path.exists():
        return {"class_names": CLASS_NAMES, "metrics": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def retrain_from_directories(
    data_dirs: Sequence[str | Path],
    output_path: str | Path = DEFAULT_MODEL_PATH,
    epochs: int = 5,
    batch_size: int = 16,
    use_existing_as_pretrained: bool = True,
    max_per_class: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Retrain using one or more dataset roots (existing train data + uploads).

    Images are expected under <root>/<class_name>/*.jpg

    Set max_per_class (e.g. 15-25) on memory-limited hosts like Streamlit Cloud.
    """
    import gc

    arrays = []
    labels = []
    for d in data_dirs:
        X, y, _ = load_labeled_dataset(d, max_per_class=max_per_class)
        if len(X):
            arrays.append(X)
            labels.append(y)

    if not arrays:
        raise ValueError("No images available for retraining.")

    X = np.concatenate(arrays, axis=0)
    y = np.concatenate(labels, axis=0)

    set_seeds()
    # Need at least 2 samples to split; otherwise train on all
    if len(X) < 5:
        X_train, y_train = X, y
        X_val, y_val = X, y
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if len(np.unique(y)) > 1 else None,
        )

    # Free the full array if split made copies
    del arrays, labels
    gc.collect()

    pretrained = Path(output_path) if use_existing_as_pretrained else None
    if pretrained and pretrained.exists():
        model = keras.models.load_model(pretrained)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=5e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
    else:
        model = build_model()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=max(1, min(batch_size, len(X_train))),
        callbacks=get_default_callbacks(patience=2),
        verbose=1,
    )

    metrics = evaluate_model(model, X_val, y_val)
    metrics["history"] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metrics["n_train"] = int(len(X_train))
    metrics["n_val"] = int(len(X_val))
    metrics["trained_at"] = datetime.now(timezone.utc).isoformat()
    metrics["retrain"] = True
    metrics["max_per_class"] = max_per_class

    # Prefer writable cloud path if repo models/ is locked
    out = Path(output_path)
    try:
        save_model(model, out, metrics=metrics)
    except Exception:
        fallback = Path("/tmp") / out.name
        save_model(model, fallback, metrics=metrics)
        metrics["model_path_fallback"] = str(fallback)

    # Release graph memory
    del model, X, y, X_train, y_train, X_val, y_val, history
    keras.backend.clear_session()
    gc.collect()
    return metrics
