import hashlib
import html
import re
from datetime import UTC, datetime
from typing import ClassVar, Literal

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RecordSource = Literal["trudvsem", "habr_career"]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")

def clean_html_text(raw:str) -> str:
    """Strip HTML tags, decode HTML entities, and normalize whitespace"""
    unescaped = html.unescape(raw)
    without_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", without_tags).strip()


def compute_text_sha256(clean_text: str) -> str:
    return hashlib.sha256(clean_text.lower().encode("utf-8")).hexdigest()


class VacancyBronzeRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    record_source: RecordSource
    source_vacancy_id: str = Field(min_length=1)
    url: str = Field(min_length=8)
    title: str = Field(min_length=2)

    employer_id: str = Field(min_length=1)
    employer_name: str = Field(min_length=1)
    employer_inn: str | None = None
    employer_accredited_it: bool | None = None

    location_name: str | None = None
    is_remote_declared: bool = False
    employment_type: str | None = None
    schedule_type: str | None = None
    qualification_declared: str | None = None
    education_required: str | None = None

    salary_from: float | None = Field(default=None, ge=0)
    salary_to: float | None = Field(default=None, ge=0)
    salary_currency: str | None = None
    salary_is_gross: bool | None = None

    skills_raw: list[str] = Field(default_factory=list)
    description_raw: str = Field(min_length=10)
    description_clean: str = ""
    description_hash: str = ""

    published_at: datetime
    is_archived: bool = False
    logical_date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    ingested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    _CURRENCY_ALIASES: ClassVar[dict[str, str]] = {
        "RUR": "RUB",
        "RUB": "RUB",
        "РУБ": "RUB",
        "РУБ.": "RUB",
        "USD": "USD",
        "$": "USD",
        "ДОЛЛАР": "USD",
        "ДОЛЛАРОВ": "USD",
        "EUR": "EUR",
        "€": "EUR",
        "ЕВРО": "EUR",
        "EURO": "EUR",
    }

    @field_validator("salary_currency")
    @classmethod
    def normalize_currency(cls, value: str | None ) -> str|None:
        if value is None or not value.strip():
            return None
        upper = value.strip().upper()
        return cls._CURRENCY_ALIASES.get(upper, upper)


    @field_validator("published_at", mode="before")
    @classmethod
    def ensure_timezone_aware(cls, value: datetime | str) -> datetime:
        if isinstance(value, str):
            # Support ISO strings with +0300 / Z / date-only YYYY-MM-DD
            normalized = value.strip()
            if "T" not in normalized and " " not in normalized:
                dt = datetime.strptime(normalized, "%Y-%m-%d").replace(tzinfo=UTC)
            else:
                dt = datetime.fromisoformat(normalized)
        elif isinstance(value, datetime):
            dt = value
        else:
            raise TypeError(f"Unsupported published_at type: {type(value)!r}")

        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)


    @model_validator(mode="after")
    def validate_salary_and_compute_hash(self) -> "VacancyBronzeRecord":
        if (
                self.salary_from is not None
                and self.salary_to is not None
                and 0 < self.salary_to < self.salary_from
        ):
            raise ValueError(
                f"Invalid salary range: salary_from ({self.salary_from}) "
                f"> salary_to ({self.salary_to})"
            )

        cleaned = clean_html_text(self.description_raw)
        if len(cleaned) < 15:
            raise ValueError("Cleaned description is too short (< 15 chars)")

        self.description_clean = cleaned
        self.description_hash = compute_text_sha256(cleaned)

        seen: set[str] = set()
        deduped_skills: list[str] = []
        for skill in self.skills_raw:
            s = skill.strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                deduped_skills.append(s)
        self.skills_raw = deduped_skills
        return self


# Explicit PyArrow schema guarantees stable Parquet column types across daily partitions
BRONZE_ARROW_SCHEMA = pa.schema(
    [
        pa.field("record_source", pa.string(), nullable=False),
        pa.field("source_vacancy_id", pa.string(), nullable=False),
        pa.field("url", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("employer_id", pa.string(), nullable=False),
        pa.field("employer_name", pa.string(), nullable=False),
        pa.field("employer_inn", pa.string(), nullable=True),
        pa.field("employer_accredited_it", pa.bool_(), nullable=True),
        pa.field("location_name", pa.string(), nullable=True),
        pa.field("is_remote_declared", pa.bool_(), nullable=False),
        pa.field("employment_type", pa.string(), nullable=True),
        pa.field("schedule_type", pa.string(), nullable=True),
        pa.field("qualification_declared", pa.string(), nullable=True),
        pa.field("education_required", pa.string(), nullable=True),
        pa.field("salary_from", pa.float64(), nullable=True),
        pa.field("salary_to", pa.float64(), nullable=True),
        pa.field("salary_currency", pa.string(), nullable=True),
        pa.field("salary_is_gross", pa.bool_(), nullable=True),
        pa.field("skills_raw", pa.list_(pa.string()), nullable=False),
        pa.field("description_raw", pa.string(), nullable=False),
        pa.field("description_clean", pa.string(), nullable=False),
        pa.field("description_hash", pa.string(), nullable=False),
        pa.field("published_at", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("is_archived", pa.bool_(), nullable=False),
        pa.field("logical_date", pa.string(), nullable=False),
        pa.field("ingested_at", pa.timestamp("us", tz="UTC"), nullable=False),
    ]
)