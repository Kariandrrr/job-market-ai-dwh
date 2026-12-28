from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from typing import Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMBEDDING_DIM: int = 1024

RoleFamily = Literal[
    "data_engineer",
    "dwh_developer",
    "analytics_engineer",
    "bi_developer",
    "data_analyst",
    "ml_engineer",
    "other",
]
GradeAI = Literal["intern", "junior", "middle", "senior", "lead", "unknown"]
WorkFormatAI = Literal["remote", "hybrid", "office", "unknown"]


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [round(x / norm, 7) for x in vec]


class VacancyAIEnrichment(BaseModel):
    """Validated AI enrichment record keyed by deterministic `description_hash`."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    description_hash: str = Field(min_length=64, max_length=64)
    role_family: RoleFamily = "other"
    grade_ai: GradeAI = "unknown"
    work_format_ai: WorkFormatAI = "unknown"
    min_experience_years: int | None = Field(default=None, ge=0, le=20)
    higher_education_required: bool = False
    tech_stack_canonical: list[str] = Field(default_factory=list)
    summary_short: str = Field(min_length=10, max_length=500)

    ai_provider: str = Field(min_length=2)
    embedding_provider: str = Field(min_length=2)
    embedding: list[float]
    enriched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("role_family", mode="before")
    @classmethod
    def normalize_role_family(cls, value: object) -> str:
        if value is None:
            return "other"
        if not isinstance(value, str):
            raise TypeError("role_family must be a string")
        cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
        if "|" in cleaned or "/" in cleaned:
            cleaned = re.split(r"[|/]", cleaned)[0].strip()
        canonical = {
            "data_engineer",
            "dwh_developer",
            "analytics_engineer",
            "bi_developer",
            "data_analyst",
            "ml_engineer",
            "other",
        }
        if cleaned in canonical:
            return cleaned
        aliases = {
            "de": "data_engineer",
            "big_data_engineer": "data_engineer",
            "etl_developer": "dwh_developer",
            "dwh_engineer": "dwh_developer",
            "database_developer": "dwh_developer",
            "bi_analyst": "bi_developer",
            "product_analyst": "data_analyst",
            "business_analyst": "data_analyst",
            "system_analyst": "data_analyst",
            "data_scientist": "ml_engineer",
            "ds": "ml_engineer",
            "ai_engineer": "ml_engineer",
            "mlops_engineer": "ml_engineer",
        }
        return aliases.get(cleaned, "other")

    @field_validator("grade_ai", mode="before")
    @classmethod
    def normalize_grade(cls, value: object) -> str:
        if value is None:
            return "unknown"
        if not isinstance(value, str):
            raise TypeError("grade_ai must be a string")
        cleaned = value.strip().lower().rstrip("+")
        if "|" in cleaned or "/" in cleaned:
            cleaned = re.split(r"[|/]", cleaned)[0].strip().rstrip("+")
        aliases = {
            "": "unknown",
            "any": "unknown",
            "trainee": "intern",
            "jr": "junior",
            "mid": "middle",
            "sr": "senior",
            "team_lead": "lead",
            "teamlead": "lead",
            "tech_lead": "lead",
            "architect": "lead",
        }
        return aliases.get(cleaned, cleaned)

    @field_validator("work_format_ai", mode="before")
    @classmethod
    def normalize_work_format(cls, value: object) -> str:
        if value is None:
            return "unknown"
        if not isinstance(value, str):
            raise TypeError("work_format_ai must be a string")
        cleaned = value.strip().lower()
        if any(sep in cleaned for sep in ("|", "/", ",")):
            parts = {p.strip() for p in re.split(r"[|/,]", cleaned)}
            for preferred in ("remote", "hybrid", "office"):
                if preferred in parts:
                    return preferred
            return "unknown"
        return cleaned or "unknown"

    @field_validator("enriched_at", mode="before")
    @classmethod
    def ensure_utc_timestamp(cls, value: datetime | str) -> datetime:
        if isinstance(value, str):
            dt = datetime.fromisoformat(value.strip())
        elif isinstance(value, datetime):
            dt = value
        else:
            raise TypeError(f"Unsupported enriched_at type: {type(value)!r}")
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

    field_validator("min_experiece_years", mode="before")

    @classmethod
    def normalize_experience(cls, value: object) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            years = int(round(float(value)))
            return max(0, min(20, years))
        if isinstance(value, str):
            m = re.search(r"\d+", value)
            return max(0, min(20, int(m.group(0)))) if m else None
        return None

    @model_validator(mode="after")
    def validate_skills_and_embedding(self) -> VacancyAIEnrichment:
        if len(self.embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected embedding length {EMBEDDING_DIM}, got {len(self.embedding)}"
            )
        if not all(math.isfinite(x) for x in self.embedding):
            raise ValueError("Embedding contains NaN or infinite values")

        self.embedding = l2_normalize(self.embedding)

        seen: set[str] = set()
        deduped: list[str] = []
        for item in self.tech_stack_canonical:
            s = str(item).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                deduped.append(s)
        self.tech_stack_canonical = deduped[:25]
        return self


AI_ENRICHMENT_ARROW_SCHEMA = pa.schema(
    [
        pa.field("description_hash", pa.string(), nullable=False),
        pa.field("role_family", pa.string(), nullable=False),
        pa.field("grade_ai", pa.string(), nullable=False),
        pa.field("work_format_ai", pa.string(), nullable=False),
        pa.field("min_experience_years", pa.int32()),
        pa.field("higher_education_required", pa.bool_(), nullable=False),
        pa.field("tech_stack_canonical", pa.list_(pa.string()), nullable=False),
        pa.field("summary_short", pa.string(), nullable=False),
        pa.field("ai_provider", pa.string(), nullable=False),
        pa.field("embedding_provider", pa.string(), nullable=False),
        pa.field("embedding", pa.list_(pa.float32(), EMBEDDING_DIM), nullable=False),
        pa.field("enriched_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)
