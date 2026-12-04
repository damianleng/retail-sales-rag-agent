"""Runtime settings, read once from environment variables (see .env.example)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Local runs read the project's .env. Set SKIP_DOTENV=1 to use only the process environment
# (Docker Compose passes variables directly; tests that must not touch the API key use it too).
if os.getenv("SKIP_DOTENV") != "1":
    load_dotenv()


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@dataclass(frozen=True)
class Settings:
    # --- Claude ---------------------------------------------------------------
    # Cost policy: Claude Haiku 5.5 only ($0.10 / $0.50 per million input / output tokens).
    claude_model: str = "claude-haiku-5-5"
    # Effort is the token lever (Haiku thinks adaptively). medium = Haiku's default, used for
    # the multi-step agent; low for single calls that only format or answer from given data.
    claude_effort: str = os.getenv("CLAUDE_EFFORT", "medium")
    claude_effort_simple: str = os.getenv("CLAUDE_EFFORT_SIMPLE", "low")
    # Upper bound per response (thinking + answer); only generated tokens are billed.
    claude_max_tokens: int = int(os.getenv("CLAUDE_MAX_TOKENS", "8000"))
    agent_max_steps: int = int(os.getenv("AGENT_MAX_STEPS", "12"))

    # --- Parquet lake queried through DuckDB --------------------------------------
    lake_dir: str = os.getenv("LAKE_DIR", "/lake")
    sql_timeout_s: float = float(os.getenv("SQL_TIMEOUT_S", "20"))
    sql_max_rows: int = int(os.getenv("SQL_MAX_ROWS", "50"))
    duckdb_memory_limit: str = os.getenv("DUCKDB_MEMORY_LIMIT", "2GB")

    # --- PostgreSQL + pgvector ----------------------------------------------------
    pg_host: str = os.getenv("POSTGRES_HOST", "db")
    pg_port: int = int(os.getenv("POSTGRES_PORT", "5432"))
    pg_db: str = os.getenv("POSTGRES_DB", "sales")
    pg_user: str = os.getenv("POSTGRES_USER", "sales")
    pg_password: str = os.getenv("POSTGRES_PASSWORD", "sales")

    # --- Retrieval ------------------------------------------------------------------
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    embedding_cache_dir: str | None = os.getenv("FASTEMBED_CACHE_PATH") or None
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "4"))

    # --- MLflow (which run's forecasts are served) ------------------------------------
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    forecast_model_name: str = os.getenv("FORECAST_MODEL_NAME", "demand_forecaster")
    forecast_alias: str = os.getenv("FORECAST_ALIAS", "champion")

    # --- API ----------------------------------------------------------------------------
    cors_origins: list[str] = field(
        default_factory=lambda: _csv(os.getenv("CORS_ORIGINS", "http://localhost:3000"))
    )
    log_runs: bool = os.getenv("LOG_RUNS", "true").lower() in ("1", "true", "yes")

    @property
    def pg_dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_db} "
            f"user={self.pg_user} password={self.pg_password}"
        )


settings = Settings()
