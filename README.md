# Flower Image Classifier — MLOps Pipeline

**GitHub:** https://github.com/Emmanuel-NS/flower_image_classifier

End-to-end **image classification** MLOps project: offline training, FastAPI serving, Streamlit UI, Docker deployment, retraining triggers, and Locust load testing.

> Build-on note: Extends a classic supervised classification summative into a **non-tabular (image)** production-style pipeline with monitoring and retraining.

## Video Demo

**YouTube link:** _[Add your demo URL here — camera on, show prediction + retraining]_

## Live URLs

| Service | URL |
|--------|-----|
| Streamlit UI | https://fine-eyes-grab.loca.lt |
| FastAPI / Docs | http://127.0.0.1:8000/docs (local) / public API tunnel when running |
| Health | http://127.0.0.1:8000/health |
| GitHub | https://github.com/Emmanuel-NS/flower_image_classifier |

> **Note:** Hugging Face free tier now requires **PRO** for Docker/Gradio Spaces, so this demo is published via a public tunnel to the running app. Keep the local API (`:8000`) + UI (`:8501`) + tunnel process running while graders use the link. First visit to `loca.lt` may show a click-through page — click **Continue**.

## Project description

**Problem:** Classify flower photographs into one of five species:

`daisy` · `dandelion` · `roses` · `sunflowers` · `tulips`

**Approach:**

1. **Data acquisition** — TensorFlow flower photos dataset  
2. **Preprocessing** — RGB convert, 224×224 resize, normalization  
3. **Model** — MobileNetV2 transfer learning, Dropout, Adam, EarlyStopping  
4. **Evaluation** — Accuracy, Loss, Precision, Recall, F1  
5. **API** — predict, bulk upload, retrain trigger, uptime/health  
6. **UI** — prediction, dataset visualizations (3 features), upload + retrain, uptime  
7. **Retraining** — uploaded images saved to disk + SQLite; button continues training from the saved `.h5` as a pretrained checkpoint  
8. **Load test** — Locust floods; compare latency across Docker replica counts  

## Repository structure

```text
flower_image_classifier/
├── README.md
├── notebook/
│   └── flower_image_classifier.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   └── prediction.py
├── data/
│   ├── train/
│   ├── test/
│   └── retrain/          # bulk uploads for retraining
├── models/
│   ├── flower_classifier.h5
│   └── flower_classifier_meta.json
├── api/
│   ├── main.py
│   └── db.py
├── ui/
│   └── app.py
├── locust/
│   ├── locustfile.py
│   ├── run_load_tests.py
│   └── results/
├── scripts/
│   ├── prepare_data.py
│   └── train_model.py
├── docker/
│   └── nginx.conf
├── Dockerfile
├── docker-compose.yml
├── docker-compose.scale.yml
└── requirements.txt
```

## Quick setup (local)

### 1. Clone & environment

```bash
git clone https://github.com/Emmanuel-NS/flower_image_classifier.git
cd flower_image_classifier

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Prepare data & train model

```bash
python scripts/prepare_data.py
python scripts/train_model.py --epochs 6
```

Or run all cells in `notebook/flower_image_classifier.ipynb`.

### 3. Start API + UI

```bash
# Terminal 1 — API
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — UI
set API_URL=http://localhost:8000
streamlit run ui/app.py
```

Open:

- UI: http://localhost:8501  
- API docs: http://localhost:8000/docs  

## Docker setup

```bash
# Build & run API + UI (1 API container)
docker compose up --build

# Scale API to 3 containers behind nginx on port 8080
docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build --scale api=3 -d
```

| Mode | Predict URL |
|------|-------------|
| Single container | http://localhost:8000 |
| Scaled (nginx) | http://localhost:8080 |

## Cloud deploy (example: any Linux VM / AWS EC2 / Azure / GCP)

1. Open ports **8000**, **8501** (and **8080** if scaling).  
2. Install Docker + Docker Compose.  
3. Clone repo, run `prepare_data.py` + `train_model.py` (or copy `models/` + `data/`).  
4. `docker compose up -d --build`  
5. Paste public URLs into the table above.  
6. Record evaluation in production via UI **Visualizations** / `GET /metrics` and `/health`.

## UI features checklist

| Feature | Where |
|--------|--------|
| Single-image prediction | **Predict** page |
| Model uptime | **Uptime** page + sidebar |
| Visualizations (3 features) | **Visualizations** page |
| Bulk upload for retrain | **Upload & Retrain** |
| Trigger retraining button | **Upload & Retrain** |

### Three visualization features & stories

1. **Class frequency** — Is the dataset balanced, or will majority classes dominate?  
2. **Mean RGB per class** — Color identity (e.g. sunflowers tend to look warmer).  
3. **Brightness distribution** — Lighting differences that influence learned features.  

## Retraining flow (graded)

1. User uploads multiple images + class label → saved under `data/retrain/<class>/` **and** rows inserted into SQLite (`data/mlops.db`).  
2. API preprocesses images with the shared `preprocessing` module.  
3. **Trigger Retraining** calls `POST /retrain`, which loads `models/flower_classifier.h5` as a **pretrained** checkpoint and continues training.  

## Locust flood simulation

```bash
# API must be running
# Single container @ :8000
set API_URL=http://localhost:8000
set CONTAINER_COUNT=1
python locust/run_load_tests.py

# After scaling to 3 containers behind nginx
set API_URL=http://localhost:8080
set CONTAINER_COUNT=3
python locust/run_load_tests.py
```

Interactive Locust UI:

```bash
locust -f locust/locustfile.py --host http://localhost:8000
```

### Results from flood request simulation

Measured locally against FastAPI on CPU (`CONTAINER_COUNT=1`, 45s per scenario). Full markdown: `locust/results/summary_containers_1.md`.

#### 1 container (`http://127.0.0.1:8000`)

| Users | Predict reqs | Failures | Avg (ms) | Median (ms) | P95 (ms) | Max (ms) | RPS |
|------:|-------------:|---------:|---------:|------------:|---------:|---------:|----:|
| 10 | 196 | 0 | 1081 | 1100 | 1900 | 2244 | 4.65 |
| 30 | 198 | 0 | 3638 | 3300 | 6100 | 16502 | 4.60 |
| 50 | 200 | 0 | 6092 | 4300 | 21000 | 39372 | 4.69 |

**Observation:** Under a single container, latency grows sharply as concurrent users rise (≈1.1s → ≈6.1s average for `/predict`) while throughput stays near ~4.6 RPS — the CPU-bound TensorFlow inference becomes the bottleneck.

#### 3 containers (run after scaling)

> Requires **Docker Desktop running**. Then:

```bash
docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build --scale api=3 -d
set API_URL=http://localhost:8080
set CONTAINER_COUNT=3
python locust/run_load_tests.py
```

| Users | Avg (ms) | Median (ms) | P95 (ms) | Notes |
|------:|---------:|------------:|-------:|-------|
| 10 | _run command above_ | | | nginx → 3 API replicas |
| 30 | _run command above_ | | | compare vs 1-container table |
| 50 | _run command above_ | | | expect lower latency / higher RPS |

**Interpretation:** With more Docker replicas behind nginx, average latency and P95 should improve under higher concurrency because requests are load-balanced across containers (higher aggregate RPS, lower queueing delay). Compare against the 1-container table above after you run the scaled Locust job.

## API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Health + model presence |
| GET | `/uptime` | Uptime for UI |
| POST | `/predict` | Image file → class |
| POST | `/upload` | Bulk images + `class_label` |
| POST | `/retrain` | Start background retrain |
| GET | `/retrain/status` | Retrain state |
| GET | `/metrics` | Latest saved metrics |
| GET | `/dataset/stats` | Class counts |
| GET | `/training-runs` | DB history |

## Model artifact

- `models/flower_classifier.h5` — Keras / TensorFlow model  
- `models/flower_classifier_meta.json` — class names + evaluation metrics  

## Submission notes

1. **Attempt 1:** Zip this repository (include `models/` + notebook + src).  
2. **Attempt 2:** Submit the GitHub repository URL.  
3. Record a **YouTube demo with camera on** showing prediction and retraining.  

## License

Educational / summative use.
