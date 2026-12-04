FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 1000 mlflow && mkdir /mlartifacts && chown mlflow /mlartifacts
USER mlflow
EXPOSE 5000

HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=10 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)"

# Runs (params, metrics) and the model registry live in Postgres; artifacts (models, reports)
# are stored in /mlartifacts and served through this server, so clients need no shared disk.
# --allowed-hosts: MLflow 3 checks the Host header; other containers call it as "mlflow:5000".
CMD ["sh", "-c", "exec mlflow server --host 0.0.0.0 --port 5000 --workers 2 \
  --backend-store-uri postgresql+psycopg2://${POSTGRES_USER}:${POSTGRES_PASSWORD}@db:5432/mlflow \
  --artifacts-destination /mlartifacts --serve-artifacts \
  --allowed-hosts 'mlflow,mlflow:*,localhost,localhost:*,127.0.0.1,127.0.0.1:*'"]
