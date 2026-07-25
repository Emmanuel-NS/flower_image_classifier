"""
Locust load test against the prediction API.

Usage:
  # with API running on localhost:8000
  locust -f locust/locustfile.py --host http://localhost:8000

Headless example (flood simulation):
  locust -f locust/locustfile.py --host http://localhost:8000 \\
    --headless -u 50 -r 10 -t 2m --csv locust/results/run
"""

from __future__ import annotations

import io
import os
import random
from pathlib import Path

from locust import HttpUser, between, task
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "test"
CLASS_NAMES = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]


def _collect_samples(limit: int = 40):
    paths = []
    for cls in CLASS_NAMES:
        folder = SAMPLE_DIR / cls
        if folder.exists():
            paths.extend(list(folder.glob("*"))[:10])
    return paths[:limit]


SAMPLES = _collect_samples()


def _synthetic_jpeg_bytes() -> bytes:
    img = Image.new(
        "RGB",
        (224, 224),
        color=(
            random.randint(40, 220),
            random.randint(40, 220),
            random.randint(40, 220),
        ),
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class PredictUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(5)
    def predict(self):
        if SAMPLES:
            path = random.choice(SAMPLES)
            with open(path, "rb") as f:
                files = {"file": (path.name, f.read(), "image/jpeg")}
        else:
            files = {"file": ("synth.jpg", _synthetic_jpeg_bytes(), "image/jpeg")}
        self.client.post("/predict", files=files, name="/predict")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")

    @task(1)
    def uptime(self):
        self.client.get("/uptime", name="/uptime")
