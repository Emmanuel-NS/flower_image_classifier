FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY api ./api
COPY src ./src
COPY ui ./ui
COPY models ./models
COPY data/train ./data/train
COPY data/test ./data/test
COPY docker/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh \
    && chmod +x /entrypoint.sh \
    && mkdir -p data/retrain data/uploads \
    && for c in daisy dandelion roses sunflowers tulips; do mkdir -p "data/retrain/$c" "data/uploads/$c"; done

ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV SERVICE=api
ENV PORT=8000
ENV API_URL=http://127.0.0.1:8000

EXPOSE 8000 8501

CMD ["/entrypoint.sh"]
