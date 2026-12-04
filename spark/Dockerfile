FROM python:3.12-slim

# Java 21 (LTS, supported by Spark 4.3) for the local-mode Spark driver; found on PATH,
# so the image builds on both arm64 and amd64 hosts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-21-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIT_PYTHON_REFRESH=quiet \
    RAW_DIR=/data/raw \
    LAKE_DIR=/data/lake

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 spark
USER spark

# Download the raw data (skipped if present), then build the lake (skipped if current).
CMD ["sh", "-c", "python download.py && python etl.py"]
