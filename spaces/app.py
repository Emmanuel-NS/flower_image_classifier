"""Hugging Face Spaces / Streamlit Cloud entrypoint (local in-process API logic)."""

from __future__ import annotations

import io
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
# Space layout: app.py at root with src/, models/, data/ beside it
for candidate in (ROOT, ROOT.parent):
    if (candidate / "src").exists():
        sys.path.insert(0, str(candidate / "src"))
        PROJECT_ROOT = candidate
        break
else:
    PROJECT_ROOT = ROOT
    sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from model import DEFAULT_MODEL_PATH, load_metadata, retrain_from_directories  # noqa: E402
from prediction import invalidate_model_cache, predict_image  # noqa: E402
from preprocessing import (  # noqa: E402
    CLASS_NAMES,
    class_distribution,
    merge_dataset_stats,
    save_uploaded_image,
)

# Prefer Space-bundled model path
MODEL_PATH = PROJECT_ROOT / "models" / "flower_classifier.h5"
if MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = MODEL_PATH  # used by prediction helpers via env override below
    os.environ["MODEL_PATH"] = str(MODEL_PATH)

TRAIN_DIR = PROJECT_ROOT / "data" / "train"
TEST_DIR = PROJECT_ROOT / "data" / "test"
RETRAIN_DIR = PROJECT_ROOT / "data" / "retrain"
APP_START = time.time()

FEATURE_STORIES = {
    "Class frequency": (
        "How many images exist per flower type? Imbalanced classes can bias the model "
        "toward majority flowers."
    ),
    "Mean color channels": (
        "Average R/G/B intensities per class: warmer flowers skew higher in red."
    ),
    "Brightness distribution": (
        "Mean brightness by class shows lighting differences that affect CNN features."
    ),
}

st.set_page_config(page_title="Flower Classifier MLOps", page_icon="🌸", layout="wide")


def ensure_dirs():
    for d in (TRAIN_DIR, TEST_DIR, RETRAIN_DIR):
        d.mkdir(parents=True, exist_ok=True)
        for c in CLASS_NAMES:
            (RETRAIN_DIR / c).mkdir(parents=True, exist_ok=True)


def sidebar():
    st.sidebar.title("Flower Classifier")
    st.sidebar.caption("Cloud demo (in-process model)")
    up = time.time() - APP_START
    st.sidebar.success("Status: online")
    st.sidebar.info(f"Uptime: {int(up // 3600)}h {int((up % 3600) // 60)}m {int(up % 60)}s")
    st.sidebar.write(f"Model present: {MODEL_PATH.exists()}")


def page_predict():
    st.header("Model Prediction")
    st.write("Upload a flower image to get the predicted class.")
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if not uploaded:
        st.info("Select an image to run prediction.")
        return
    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Input image", use_column_width=True)
    if st.button("Predict", type="primary"):
        try:
            result = predict_image(uploaded.getvalue(), model_path=MODEL_PATH)
            with col2:
                st.subheader(result["predicted_class"].title())
                st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                probs = pd.Series(result["probabilities"]).sort_values(ascending=True)
                fig, ax = plt.subplots(figsize=(5, 3))
                probs.plot(kind="barh", ax=ax, color="#2a9d8f")
                ax.set_xlabel("Probability")
                ax.set_title("Class probabilities")
                st.pyplot(fig)
                plt.close(fig)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def _mean_rgb_and_brightness(root: Path):
    import numpy as np

    rows = []
    for cls in CLASS_NAMES:
        folder = root / cls
        if not folder.exists():
            continue
        for fp in list(folder.glob("*"))[:40]:
            try:
                arr = np.asarray(Image.open(fp).convert("RGB").resize((64, 64)), dtype=np.float32)
                rows.append(
                    {
                        "class": cls,
                        "r": float(arr[:, :, 0].mean()),
                        "g": float(arr[:, :, 1].mean()),
                        "b": float(arr[:, :, 2].mean()),
                        "brightness": float(arr.mean()),
                    }
                )
            except Exception:
                continue
    return pd.DataFrame(rows)


def page_visualizations():
    st.header("Data Visualizations")
    train_counts = class_distribution(TRAIN_DIR)
    st.subheader("1. Class frequency")
    st.write(FEATURE_STORIES["Class frequency"])
    fig1, ax1 = plt.subplots(figsize=(7, 3.5))
    ax1.bar(list(train_counts.keys()), list(train_counts.values()), color="#264653")
    ax1.set_ylabel("Image count")
    ax1.set_title("Training set class distribution")
    st.pyplot(fig1)
    plt.close(fig1)

    feat_df = _mean_rgb_and_brightness(TRAIN_DIR)
    if feat_df.empty:
        st.warning("No training images found for RGB/brightness charts.")
        return

    st.subheader("2. Mean color channels (R / G / B)")
    st.write(FEATURE_STORIES["Mean color channels"])
    color_means = feat_df.groupby("class")[["r", "g", "b"]].mean()
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    color_means.plot(kind="bar", ax=ax2, color=["#e76f51", "#2a9d8f", "#457b9d"])
    ax2.set_ylabel("Mean intensity (0–255)")
    ax2.set_title("Average RGB by flower class")
    st.pyplot(fig2)
    plt.close(fig2)

    st.subheader("3. Brightness distribution")
    st.write(FEATURE_STORIES["Brightness distribution"])
    fig3, ax3 = plt.subplots(figsize=(7, 3.5))
    for cls in CLASS_NAMES:
        subset = feat_df.loc[feat_df["class"] == cls, "brightness"]
        if len(subset):
            ax3.hist(subset, bins=12, alpha=0.45, label=cls)
    ax3.set_xlabel("Mean brightness")
    ax3.set_ylabel("Image count")
    ax3.legend()
    st.pyplot(fig3)
    plt.close(fig3)

    meta = load_metadata(MODEL_PATH.with_name("flower_classifier_meta.json"))
    m = meta.get("metrics", {})
    if m:
        st.subheader("Latest model metrics")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m.get('accuracy', 0):.3f}")
        c2.metric("Precision", f"{m.get('precision', 0):.3f}")
        c3.metric("Recall", f"{m.get('recall', 0):.3f}")
        c4.metric("F1", f"{m.get('f1_score', 0):.3f}")


def page_upload_retrain():
    st.header("Upload Data & Trigger Retraining")
    st.info(
        "Cloud-safe retrain: uses your uploads + a small sample of training images "
        "(not the full dataset) so Streamlit Cloud does not run out of memory."
    )
    ensure_dirs()
    label = st.selectbox("Class label for uploaded images", CLASS_NAMES)
    files = st.file_uploader(
        "Bulk upload (multiple images)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )
    if st.button("Upload for retraining") and files:
        saved = 0
        errors = []
        for f in files:
            try:
                dest = RETRAIN_DIR / label / f"{int(time.time() * 1000)}_{f.name}"
                save_uploaded_image(f.getvalue(), dest)
                saved += 1
            except Exception as exc:
                errors.append(f"{f.name}: {exc}")
        if saved:
            st.success(f"Saved {saved} image(s) for class `{label}`.")
        if errors:
            st.warning("Some files failed:\n" + "\n".join(errors[:5]))

    retrain_counts = class_distribution(RETRAIN_DIR)
    st.subheader("Uploaded retrain counts")
    st.dataframe(
        pd.DataFrame({"class": list(retrain_counts.keys()), "count": list(retrain_counts.values())}),
        use_container_width=True,
    )

    epochs = st.slider("Retrain epochs", 1, 2, 1)
    if st.button("Trigger Retraining", type="primary"):
        if sum(retrain_counts.values()) == 0:
            st.warning("Upload at least one image before retraining.")
            return
        with st.spinner("Retraining (memory-safe mode, ~1–3 minutes)..."):
            try:
                # Small caps keep Streamlit Cloud under RAM limits
                metrics = retrain_from_directories(
                    data_dirs=[TRAIN_DIR, RETRAIN_DIR],
                    output_path=MODEL_PATH,
                    epochs=epochs,
                    batch_size=4,
                    use_existing_as_pretrained=True,
                    max_per_class=12,
                )
                invalidate_model_cache()
                st.success("Retraining finished.")
                st.json(
                    {
                        k: metrics.get(k)
                        for k in [
                            "accuracy",
                            "loss",
                            "precision",
                            "recall",
                            "f1_score",
                            "n_train",
                            "max_per_class",
                        ]
                    }
                )
                st.caption(
                    "Retrain continued from the existing pretrained .h5 checkpoint "
                    "using uploaded images + a capped training sample."
                )
            except Exception as exc:
                st.error(
                    "Retrain failed (often due to Cloud memory limits). "
                    f"Details: {exc}"
                )
                st.info(
                    "Demo tip: show Upload success + this message, then retrain locally "
                    "with `python scripts/retrain.py` if Cloud keeps failing."
                )


def page_uptime():
    st.header("Model / App Uptime")
    up = time.time() - APP_START
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", "ok" if MODEL_PATH.exists() else "degraded")
    c2.metric("Uptime (s)", f"{up:.0f}")
    c3.metric("Model loaded", str(MODEL_PATH.exists()))
    st.json(
        {
            "uptime_seconds": round(up, 2),
            "model_path": str(MODEL_PATH),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


def main():
    ensure_dirs()
    sidebar()
    page = st.sidebar.radio(
        "Navigate",
        ["Predict", "Visualizations", "Upload & Retrain", "Uptime"],
    )
    if page == "Predict":
        page_predict()
    elif page == "Visualizations":
        page_visualizations()
    elif page == "Upload & Retrain":
        page_upload_retrain()
    else:
        page_uptime()


if __name__ == "__main__":
    main()
