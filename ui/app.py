"""Streamlit UI: prediction, visualizations, upload, retrain, uptime."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

st.set_page_config(
    page_title="Flower Classifier MLOps",
    page_icon="🌸",
    layout="wide",
)

FEATURE_STORIES = {
    "Class frequency": (
        "How many images exist per flower type? Imbalanced classes can bias the model "
        "toward majority flowers (e.g. dandelion vs tulips)."
    ),
    "Mean color channels": (
        "Average R/G/B intensities per class tell a visual story: sunflowers skew warmer "
        "(higher red/yellow), while foliage-heavy classes push green higher."
    ),
    "Brightness distribution": (
        "Mean pixel brightness by class shows lighting conditions in the dataset. "
        "Very dark or washed-out groups are harder to classify and may need augmentation."
    ),
}


def api_get(path: str, timeout: float = 3.0):
    """Short default timeout so a busy/retraining API cannot freeze the UI."""
    try:
        r = requests.get(f"{API_URL}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(path: str, **kwargs):
    try:
        r = requests.post(f"{API_URL}{path}", timeout=kwargs.pop("timeout", 60), **kwargs)
        if r.status_code >= 400:
            return None, r.text
        return r.json(), None
    except Exception as exc:
        return None, str(exc)


def sidebar_status():
    st.sidebar.title("Flower Classifier")
    st.sidebar.caption(f"API: `{API_URL}`")
    st.sidebar.caption("Prefer http://localhost:8501 (faster than tunnel)")

    # Cache sidebar probes briefly so navigation does not wait on the API every click
    now = time.time()
    cached = st.session_state.get("_sidebar_status")
    if cached and now - cached["ts"] < 8:
        health, uptime, err = cached["health"], cached["uptime"], cached["err"]
    else:
        health, err = api_get("/health", timeout=1.5)
        uptime, _ = api_get("/uptime", timeout=1.5) if not err else (None, None)
        st.session_state["_sidebar_status"] = {
            "ts": now,
            "health": health,
            "uptime": uptime,
            "err": err,
        }

    if err:
        st.sidebar.warning("API busy or offline (UI still works for navigation)")
        st.sidebar.caption(str(err)[:120])
        if st.sidebar.button("Retry API status"):
            st.session_state.pop("_sidebar_status", None)
            st.rerun()
    else:
        st.sidebar.success(f"Status: {health.get('status', 'unknown')}")
        if uptime:
            st.sidebar.info(f"Uptime: {uptime.get('uptime_human', 'n/a')}")
        st.sidebar.write(f"Model present: {health.get('model_loaded')}")


def page_predict():
    st.header("Model Prediction")
    st.write("Upload a single flower image. The model returns the predicted class and confidence.")

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is None:
        st.info("Select an image to run prediction.")
        return

    image = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Input image", use_column_width=True)

    if st.button("Predict", type="primary"):
        with st.spinner("Running prediction..."):
            files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/jpeg")}
            result, err = api_post("/predict", files=files, timeout=90)
        with col2:
            if err:
                st.error(err)
                st.caption("If retraining is running, wait for it to finish, then try again.")
            else:
                st.subheader(result["predicted_class"].title())
                st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
                probs = pd.Series(result["probabilities"]).sort_values(ascending=True)
                fig, ax = plt.subplots(figsize=(5, 3))
                probs.plot(kind="barh", ax=ax, color="#2a9d8f")
                ax.set_xlabel("Probability")
                ax.set_title("Class probabilities")
                st.pyplot(fig)
                plt.close(fig)


@st.cache_data(show_spinner=False, ttl=300)
def _mean_rgb_and_brightness(root: str, per_class: int = 12):
    """Compute simple visual features from on-disk images for storytelling charts."""
    import numpy as np

    root_path = Path(root)
    rows = []
    for cls in CLASS_NAMES:
        folder = root_path / cls
        if not folder.exists():
            continue
        files = list(folder.glob("*"))[:per_class]
        for fp in files:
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
    st.write(
        "Three interpretable features derived from the image dataset. "
        "Each chart answers a concrete question about class balance and visual appearance."
    )

    stats, err = api_get("/dataset/stats", timeout=2.0)
    if err:
        # Local folder counts so charts still render if API is busy
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from preprocessing import class_distribution as local_counts

        st.warning(f"API busy — using local data counts. ({err[:80]})")
        stats = {"train": local_counts(PROJECT_ROOT / "data" / "train")}

    # Feature 1 — class frequency
    st.subheader("1. Class frequency")
    st.write(FEATURE_STORIES["Class frequency"])
    train_df = pd.DataFrame(
        {"class": list(stats["train"].keys()), "count": list(stats["train"].values())}
    )
    fig1, ax1 = plt.subplots(figsize=(7, 3.5))
    ax1.bar(train_df["class"], train_df["count"], color="#264653")
    ax1.set_ylabel("Image count")
    ax1.set_title("Training set class distribution")
    st.pyplot(fig1)
    plt.close(fig1)
    st.caption(
        "Story: check whether any flower class dominates training. "
        f"Largest class count = {train_df['count'].max()}, smallest = {train_df['count'].min()}."
    )

    # Feature 2 & 3 from pixel statistics (cached)
    train_root = PROJECT_ROOT / "data" / "train"
    with st.spinner("Loading chart features..."):
        feat_df = _mean_rgb_and_brightness(str(train_root), per_class=12)
    if feat_df.empty:
        st.warning("No training images found on disk for RGB/brightness charts.")
        return

    st.subheader("2. Mean color channels (R / G / B)")
    st.write(FEATURE_STORIES["Mean color channels"])
    color_means = feat_df.groupby("class")[["r", "g", "b"]].mean()
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    color_means.plot(kind="bar", ax=ax2, color=["#e76f51", "#2a9d8f", "#457b9d"])
    ax2.set_ylabel("Mean intensity (0–255)")
    ax2.set_title("Average RGB by flower class")
    ax2.legend(title="Channel")
    st.pyplot(fig2)
    plt.close(fig2)
    warmest = color_means["r"].idxmax()
    st.caption(
        f"Story: warmer petals tend to raise the red channel — here **{warmest}** "
        "has the highest mean red intensity among sampled images."
    )

    st.subheader("3. Brightness distribution")
    st.write(FEATURE_STORIES["Brightness distribution"])
    fig3, ax3 = plt.subplots(figsize=(7, 3.5))
    for cls in CLASS_NAMES:
        subset = feat_df.loc[feat_df["class"] == cls, "brightness"]
        if len(subset):
            ax3.hist(subset, bins=12, alpha=0.45, label=cls)
    ax3.set_xlabel("Mean brightness")
    ax3.set_ylabel("Image count")
    ax3.set_title("Brightness histograms by class")
    ax3.legend()
    st.pyplot(fig3)
    plt.close(fig3)
    brightest = feat_df.groupby("class")["brightness"].mean().idxmax()
    st.caption(
        f"Story: exposure differs by class — **{brightest}** images are brightest on average, "
        "which can help (or confuse) the CNN depending on background lighting."
    )

    metrics, m_err = api_get("/metrics")
    if not m_err and metrics.get("metrics"):
        st.subheader("Latest model metrics")
        m = metrics["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{m.get('accuracy', 0):.3f}")
        c2.metric("Precision", f"{m.get('precision', 0):.3f}")
        c3.metric("Recall", f"{m.get('recall', 0):.3f}")
        c4.metric("F1", f"{m.get('f1_score', 0):.3f}")


def page_upload_retrain():
    st.header("Upload Data & Trigger Retraining")
    st.write(
        "Upload multiple labeled images for retraining. Files are saved to disk and recorded "
        "in SQLite. Then press **Trigger Retraining** to continue training from the existing model."
    )

    label = st.selectbox("Class label for uploaded images", CLASS_NAMES)
    files = st.file_uploader(
        "Bulk upload (multiple images)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
    )

    if st.button("Upload for retraining") and files:
        multipart = [
            ("files", (f.name, f.getvalue(), f.type or "image/jpeg")) for f in files
        ]
        data = {"class_label": label}
        try:
            r = requests.post(f"{API_URL}/upload", files=multipart, data=data, timeout=120)
            if r.status_code >= 400:
                st.error(r.text)
            else:
                payload = r.json()
                st.success(f"Saved {payload.get('saved_count', 0)} image(s) for class `{label}`.")
                st.json(payload)
        except Exception as exc:
            st.error(str(exc))

    stats, err = api_get("/dataset/stats")
    if not err:
        st.subheader("Uploaded retrain counts")
        st.dataframe(
            pd.DataFrame(
                {
                    "class": list(stats["retrain_uploads"].keys()),
                    "count": list(stats["retrain_uploads"].values()),
                }
            ),
            use_container_width=True,
        )

    st.divider()
    epochs = st.slider("Retrain epochs", min_value=1, max_value=5, value=2)
    if st.button("Trigger Retraining", type="primary"):
        result, err = api_post("/retrain", params={"epochs": epochs}, timeout=10)
        if err:
            st.error(err)
        else:
            st.success(result.get("message", "Retraining started."))
            st.info("UI stays usable while training runs. Refresh status below in a bit.")
            st.json(result)
            st.session_state.pop("_sidebar_status", None)

    status, s_err = api_get("/retrain/status", timeout=2.0)
    if not s_err:
        st.subheader("Retrain status")
        st.write(f"Running: {status.get('running')}")
        if status.get("last_error"):
            st.error(status["last_error"])
        if status.get("last_result"):
            st.write("Last successful metrics:")
            st.json(
                {
                    k: status["last_result"].get(k)
                    for k in ["accuracy", "loss", "precision", "recall", "f1_score", "n_train"]
                }
            )

    runs, r_err = api_get("/training-runs")
    if not r_err:
        st.subheader("Training run history (database)")
        st.dataframe(pd.DataFrame(runs.get("runs", [])), use_container_width=True)


def page_uptime():
    st.header("Model / API Uptime")
    health, err = api_get("/health")
    uptime, u_err = api_get("/uptime")
    if err or u_err:
        st.error(err or u_err)
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", health.get("status", "n/a"))
    c2.metric("Uptime", uptime.get("uptime_human", "n/a"))
    c3.metric("Model loaded", str(health.get("model_loaded")))
    st.json({"health": health, "uptime": uptime})


def main():
    sidebar_status()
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
