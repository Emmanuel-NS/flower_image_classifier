FROM python:3.11-slim

WORKDIR /app

# System deps for Pillow / OpenCV-headless wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV API_URL=http://api:8000

EXPOSE 8000 8501

# Default: API. Override in compose for UI.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
