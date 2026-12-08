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
    s3_access_key: str = ""
    s3_secret_key: str = ""

    http_timeout_sec: float = 20.0
    habr_request_delay_sec: float = 0.35
    user_agent: str = "JobMarketLakehouse/0.1 (+https://github.com/Kariandrrr)"

    # Quarantine circuit breaker thresholds
    quarantine_warn_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    quarantine_fail_rate: float = Field(default=0.30, ge=0.0, le=1.0)

    # Optional Telegram notifications (leave empty to disable)
    telegram_bot_token: str = ""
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
        return self


settings = Settings()
