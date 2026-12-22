from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_SEARCH_QUERIES: tuple[str, ...] = (
    "Data Engineer",
    "DWH",
    "Analytics Engineer",
    "BI разработчик",
    "Инженер данных",
    "Аналитик DWH",
)

_PLACEHOLDER_VALUES = {
    "",
    "your_bucket_name",
    "your_access_key",
    "your_secret_key",
}


class Settings(BaseSettings):
    """Centralized configuration loaded from OS env variables and `.env`.

    `pydantic-settings` automatically maps each field name (case-insensitively)
    to the matching environment variable — e.g. `s3_bucket` reads `S3_BUCKET`
    from OS env first, then from `<project_root>/.env`, and only uses the field
    default if neither is set.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Storage switch: "local" for instant laptop dev, "s3" for Yandex S3 / MinIO
    storage_backend: Literal["local", "s3"] = "local"
    local_data_dir: Path = PROJECT_ROOT / "data"

    # S3-compatible object storage (Yandex Object Storage or MinIO)
    s3_endpoint_url: str = "https://storage.yandexcloud.net"
    s3_region: str = "ru-central1"
    s3_bucket: str = ""
    s3_access_key: str = Field(default="", repr=False)
    s3_secret_key: str = Field(default="", repr=False)

    # Apache Iceberg Lakehouse Settings
    iceberg_catalog_name: str = "lakehouse"
    iceberg_jdbc_url: str = ""
    iceberg_jdbc_user: str = ""
    iceberg_jdbc_password: str = Field(default="", repr=False)
    iceberg_warehouse: str = ""
    jar_cache_dir: Path = Path.home() / ".cache" / "job-market-dwh" / "jars"

    # Reference FX rates for analytical RUB normalization in Silver
    fx_usd_rub: float = Field(default=100.0, gt=0)
    fx_eur_rub: float = Field(default=106.0, gt=0)

    # AI Enrichment & Minimal API Embeddings
    ai_provider: Literal["rule_based", "gigachat"] = "rule_based"
    # "hash" builds deterministic 1024d vectors for 0 RUB; "gigachat" calls /api/v1/embeddings
    embedding_provider: Literal["hash", "gigachat"] = "hash"
    gigachat_credentials: str = Field(default="", repr=False)
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_oauth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    gigachat_base_url: str = "https://api.giga.chat/api/v1"
    gigachat_chat_model: str = "GigaChat-2"
    gigachat_embedding_model: str = "Embeddings"
    # Sber endpoints use Russian MinTsifry CA; False avoids cert errors on Linux out of the box
    gigachat_verify_ssl: bool = False
    ai_request_delay_sec: float = 0.5

    # HTTP & rate-limit settings
    http_timeout_sec: float = 20.0
    habr_request_delay_sec: float = 0.35
    user_agent: str = "JobMarketLakehouse/0.1 (+https://github.com/Kariandrrr)"

    # Quarantine circuit breaker thresholds
    quarantine_warn_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    quarantine_fail_rate: float = Field(default=0.30, ge=0.0, le=1.0)

    # Optional Telegram notifications (leave empty to disable)
    telegram_bot_token: str = Field(default="", repr=False)
    telegram_chat_id: str = ""

    @model_validator(mode="after")
    def validate_s3_settings_when_enabled(self) -> "Settings":
        if self.storage_backend == "s3":
            missing = [
                env_name
                for env_name, val in (
                    ("S3_BUCKET", self.s3_bucket),
                    ("S3_ACCESS_KEY", self.s3_access_key),
                    ("S3_SECRET_KEY", self.s3_secret_key),
                )
                if val.strip() in _PLACEHOLDER_VALUES
            ]
            if missing:
                joined = ", ".join(missing)
                raise ValueError(
                    f"STORAGE_BACKEND='s3' requires real values in .env / env for: {joined}"
                )
        if (
            self.ai_provider == "gigachat" or self.embedding_provider == "gigachat"
        ) and not self.gigachat_credentials.strip():
            raise ValueError(
                "AI_PROVIDER='gigachat' / EMBEDDING_PROVIDER='gigachat' requires "
                "GIGACHAT_CREDENTIALS in .env / environment."
            )
        return self

    def resolved_bronze_root(self) -> str:
        """Return Spark-compatible URI to the root `bronze/vacancies` prefix."""
        if self.storage_backend == "s3":
            return f"s3a://{self.s3_bucket}/bronze/vacancies"
        return f"file://{(self.local_data_dir.resolve() / 'bronze' / 'vacancies')}"

    def resolved_iceberg_warehouse(self) -> str:
        """Return Spark-compatible URI for the Apache Iceberg warehouse root"""
        if self.iceberg_warehouse.strip():
            return self.iceberg_warehouse.strip()
        if self.storage_backend == "s3":
            return f"s3a://{self.s3_bucket}/warehouse"
        wh_path = self.local_data_dir.resolve() / "warehouse"
        wh_path.mkdir(parents=True, exist_ok=True)
        return f"file://{wh_path}"

    def resolved_iceberg_url(self) -> str:
        """Return ACID JDBC catalog URI (defaults to lightweight local SQLite file)."""
        if self.iceberg_jdbc_url.strip():
            return self.iceberg_jdbc_url.strip()
        db_dir = self.local_data_dir.resolve()
        db_dir.mkdir(parents=True, exist_ok=True)
        return f"jdbc:sqlite:{db_dir / 'iceberg_catalog.db'}"


settings = Settings()
