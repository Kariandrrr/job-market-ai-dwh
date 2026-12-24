"""Unit tests for Stage 3 incremental AI enrichment, anti-hallucination Quarantine,
`description_hash` caching, GigaChat JSON parsing, and cosine similarity search.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from job_dwh.config import Settings
from job_dwh.contracts.vacancy_ai import EMBEDDING_DIM, VacancyAIEnrichment
from job_dwh.contracts.vacancy_raw import BRONZE_ARROW_SCHEMA, VacancyBronzeRecord
from job_dwh.enrichment.enrich_vacancies import run_ai_enrichment, search_similar_vacancies
from job_dwh.enrichment.gigachat_client import parse_llm_json_object


def _write_sample_bronze(
    data_dir: Path,
    dt: str,
    records: list[dict[str, Any]],
) -> None:
    """Write validated Bronze Parquet records into a local test partition."""
    validated = [VacancyBronzeRecord.model_validate(r).model_dump() for r in records]
    part_dir = data_dir / "bronze" / "vacancies" / f"dt={dt}" / "source=habr_career"
    target = part_dir / "part-000.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(validated, schema=BRONZE_ARROW_SCHEMA)
    pq.write_table(table, target, compression="snappy")


def _bronze_dict(**overrides: Any) -> dict[str, Any]:
    """Build a baseline valid Bronze vacancy dictionary for AI enrichment tests."""
    base: dict[str, Any] = {
        "record_source": "habr_career",
        "source_vacancy_id": "vac-1",
        "url": "https://career.habr.com/vacancies/1",
        "title": "Junior Data Engineer (DWH)",
        "employer_id": "emp-1",
        "employer_name": "DataPlatform Corp",
        "employer_inn": None,
        "employer_accredited_it": True,
        "location_name": "Moscow",
        "is_remote_declared": True,
        "employment_type": "full_time",
        "schedule_type": "remote",
        "qualification_declared": "Junior",
        "education_required": "среднее профессиональное",
        "salary_from": 120000.0,
        "salary_to": 170000.0,
        "salary_currency": "RUB",
        "salary_is_gross": False,
        "skills_raw": ["SQL", "Python", "PySpark", "Airflow", "dbt"],
        "description_raw": (
            "<p>Building DWH pipelines with SQL, Python, PySpark, Apache Airflow, "
            "ClickHouse, and dbt. Remote work, от 1 года опыта.</p>"
        ),
        "published_at": "2026-12-20T10:00:00+03:00",
        "is_archived": False,
        "logical_date": "2026-12-21",
    }
    base.update(overrides)
    return base


def test_parse_llm_json_strips_markdown_code_fences() -> None:
    """Verify markdown ```json fences and wrapper text are stripped cleanly."""
    raw = (
        "Here is the extracted JSON:\n"
        '```json\n{"role_family": "data_engineer", "grade_ai": "junior"}\n```'
    )
    parsed = parse_llm_json_object(raw)
    assert parsed == {"role_family": "data_engineer", "grade_ai": "junior"}


def test_ai_contract_normalizes_unit_vector_and_rejects_wrong_dimension() -> None:
    """Verify VacancyAIEnrichment enforces exact 1024d length and L2 unit normalization."""
    raw_vec = [3.0, 4.0] + [0.0] * (EMBEDDING_DIM - 2)
    rec = VacancyAIEnrichment.model_validate(
        {
            "description_hash": "a" * 64,
            "role_family": "Data_Engineer",
            "grade_ai": "jr",
            "work_format_ai": "REMOTE",
            "min_experience_years": 1,
            "higher_education_required": False,
            "tech_stack_canonical": ["SQL", "sql", "PySpark"],
            "summary_short": "Junior Data Engineer building ETL and DWH marts.",
            "ai_provider": "rule_based:v1",
            "embedding_provider": "hash:1024d",
            "embedding": raw_vec,
        }
    )
    assert rec.grade_ai == "junior"
    assert rec.work_format_ai == "remote"
    assert rec.tech_stack_canonical == ["SQL", "PySpark"]
    norm = math.sqrt(sum(x * x for x in rec.embedding))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)

    with pytest.raises(ValueError, match="Expected embedding length"):
        VacancyAIEnrichment.model_validate(
            {
                **rec.model_dump(),
                "embedding": [1.0, 2.0, 3.0],
            }
        )


def test_incremental_description_hash_cache_skips_already_enriched_vacancies(
    tmp_path: Path,
) -> None:
    """Verify unchanged description_hash records hit the cache on Day 2 with 0 new API calls."""
    cfg = Settings(
        storage_backend="local",
        local_data_dir=tmp_path,
        ai_provider="rule_based",
        embedding_provider="hash",
    )

    # Day 1: 2 unique vacancy descriptions
    _write_sample_bronze(
        tmp_path,
        dt="2026-12-20",
        records=[
            _bronze_dict(source_vacancy_id="1"),
            _bronze_dict(
                source_vacancy_id="2",
                title="Senior BI Developer (Superset)",
                qualification_declared="Senior",
                skills_raw=["SQL", "Superset", "ClickHouse"],
                description_raw="<p>Designing BI dashboards in Apache Superset on ClickHouse.</p>",
            ),
        ],
    )
    day1 = run_ai_enrichment(logical_date="2026-12-20", cfg=cfg)
    assert day1["newly_enriched"] == 2
    assert day1["cache_hits"] == 0
    assert day1["total_cached"] == 2

    # Day 2: same 2 descriptions + 1 brand-new vacancy -> 2 cache hits, only 1 newly enriched!
    _write_sample_bronze(
        tmp_path,
        dt="2026-12-21",
        records=[
            _bronze_dict(source_vacancy_id="1", logical_date="2026-12-21"),
            _bronze_dict(
                source_vacancy_id="2",
                title="Senior BI Developer (Superset)",
                qualification_declared="Senior",
                skills_raw=["SQL", "Superset", "ClickHouse"],
                description_raw="<p>Designing BI dashboards in Apache Superset on ClickHouse.</p>",
                logical_date="2026-12-21",
            ),
            _bronze_dict(
                source_vacancy_id="3",
                title="Middle Analytics Engineer (dbt)",
                qualification_declared="Middle",
                skills_raw=["SQL", "dbt", "PostgreSQL"],
                description_raw="<p>Modeling Data Vault 2.0 and dimensional marts in dbt.</p>",
                logical_date="2026-12-21",
            ),
        ],
    )
    day2 = run_ai_enrichment(logical_date="2026-12-21", cfg=cfg)
    assert day2["cache_hits"] == 2
    assert day2["newly_enriched"] == 1
    assert day2["total_cached"] == 3


def test_llm_hallucination_routes_to_llm_quarantine_without_dropping_valid_rows(
    tmp_path: Path,
) -> None:
    """Verify hallucinated LLM enums are diverted to stage='llm' Quarantine JSONL."""

    class FakeGigaClient:
        def __init__(self) -> None:
            self.calls = 0

        def extract_vacancy_json(self, row: dict[str, Any]) -> dict[str, Any]:
            self.calls += 1
            if row["source_vacancy_id"] == "bad-llm":
                # Hallucinated invalid grade_ai ('cosmic_overlord') violates Pydantic Literal
                return {
                    "role_family": "data_engineer",
                    "grade_ai": "cosmic_overlord",
                    "work_format_ai": "remote",
                    "min_experience_years": 2,
                    "higher_education_required": False,
                    "tech_stack_canonical": ["SQL"],
                    "summary_short": "Hallucinated grade value from LLM.",
                }
            return {
                "role_family": "data_engineer",
                "grade_ai": "junior",
                "work_format_ai": "remote",
                "min_experience_years": 1,
                "higher_education_required": False,
                "tech_stack_canonical": ["SQL", "Python", "PySpark"],
                "summary_short": "Valid structured extraction from GigaChat.",
            }

        def embed_text(self, text: str) -> list[float]:
            return [1.0] + [0.0] * (EMBEDDING_DIM - 1)

    _write_sample_bronze(
        tmp_path,
        dt="2026-12-21",
        records=[
            _bronze_dict(source_vacancy_id="good-1"),
            _bronze_dict(
                source_vacancy_id="good-2",
                description_raw="<p>Second valid Data Engineer role with Airflow and SQL.</p>",
            ),
            _bronze_dict(
                source_vacancy_id="good-3",
                description_raw="<p>Third valid DWH Engineer role with ClickHouse and dbt.</p>",
            ),
            _bronze_dict(
                source_vacancy_id="bad-llm",
                description_raw="<p>Fourth vacancy triggering an invalid hallucinated grade.</p>",
            ),
        ],
    )

    cfg = Settings(
        storage_backend="local",
        local_data_dir=tmp_path,
        ai_provider="gigachat",
        embedding_provider="hash",
        gigachat_credentials="fake_test_secret",
        ai_request_delay_sec=0.0,
        quarantine_fail_rate=0.40,
    )
    res = run_ai_enrichment(
        logical_date="2026-12-21",
        cfg=cfg,
        giga_client=FakeGigaClient(),  # type: ignore[arg-type]
    )

    assert res["newly_enriched"] == 3
    assert res["quarantined_llm"] == 1
    assert res["quarantine_path"] is not None
    q_lines = Path(res["quarantine_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(q_lines) == 1
    q_obj = json.loads(q_lines[0])
    assert q_obj["stage"] == "llm"
    assert q_obj["source_vacancy_id"] == "bad-llm"


def test_gigachat_402_on_embeddings_falls_back_to_deterministic_vector(
    tmp_path: Path,
) -> None:
    """Verify HTTP 402 on GigaChat /embeddings gracefully falls back to hash:1024d."""

    class FakeGiga402Client:
        def extract_vacancy_json(self, row: dict[str, Any]) -> dict[str, Any]:
            return {
                "role_family": "dwh_developer",
                "grade_ai": "junior",
                "work_format_ai": "remote",
                "min_experience_years": 1,
                "higher_education_required": False,
                "tech_stack_canonical": ["SQL", "dbt"],
                "summary_short": "DWH developer role using SQL and dbt.",
            }

        def embed_text(self, text: str) -> list[float]:
            req = httpx.Request("POST", "https://api.giga.chat/api/v1/embeddings")
            resp = httpx.Response(402, request=req, text="Payment Required")
            raise httpx.HTTPStatusError("402 Payment Required", request=req, response=resp)

    _write_sample_bronze(tmp_path, dt="2026-12-21", records=[_bronze_dict()])
    cfg = Settings(
        storage_backend="local",
        local_data_dir=tmp_path,
        ai_provider="gigachat",
        embedding_provider="gigachat",
        gigachat_credentials="fake_test_secret",
        ai_request_delay_sec=0.0,
    )

    res = run_ai_enrichment(
        logical_date="2026-12-21",
        cfg=cfg,
        giga_client=FakeGiga402Client(),  # type: ignore[arg-type]
    )
    assert res["newly_enriched"] == 1
    cached = pq.read_table(res["cache_path"]).to_pylist()
    assert cached[0]["embedding_provider"] == "hash:1024d"


def test_semantic_similarity_ranks_matching_data_engineer_vacancy_first(
    tmp_path: Path,
) -> None:
    """Verify cosine similarity search ranks Data Engineer above unrelated roles and filters SPO."""
    cfg = Settings(
        storage_backend="local",
        local_data_dir=tmp_path,
        ai_provider="rule_based",
        embedding_provider="hash",
    )
    _write_sample_bronze(
        tmp_path,
        dt="2026-12-21",
        records=[
            _bronze_dict(
                source_vacancy_id="de-spo",
                title="Junior Data Engineer (PySpark, Airflow, ClickHouse)",
                education_required="среднее профессиональное",
                skills_raw=["SQL", "Python", "PySpark", "Apache Airflow", "ClickHouse"],
                description_raw=(
                    "<p>Building ETL pipelines on Python, SQL, PySpark, Apache Airflow, "
                    "and ClickHouse. Remote format.</p>"
                ),
            ),
            _bronze_dict(
                source_vacancy_id="de-uni",
                title="Data Engineer (strictly university degree)",
                education_required="высшее",
                skills_raw=["SQL", "Python", "PySpark"],
                description_raw=(
                    "<p>Требуется высшее техническое образование. Разработка ETL на PySpark.</p>"
                ),
            ),
            _bronze_dict(
                source_vacancy_id="qa-other",
                title="Manual QA Tester (Mobile iOS/Android)",
                education_required=None,
                skills_raw=["TestRail", "Charles", "Postman"],
                description_raw=(
                    "<p>Ручное тестирование мобильных приложений iOS и Android в офисе.</p>"
                ),
            ),
        ],
    )
    run_ai_enrichment(logical_date="2026-12-21", cfg=cfg)

    matches = search_similar_vacancies(
        query_text="Junior Data Engineer Python SQL PySpark Apache Airflow ClickHouse",
        top_k=3,
        spo_only=True,
        cfg=cfg,
    )
    # `de-uni` is filtered out by spo_only=True; `de-spo` must rank #1 well ahead of `qa-other`!
    assert len(matches) == 2
    assert matches[0]["role_family"] == "data_engineer"
    assert matches[0]["higher_education_required"] is False
    assert matches[0]["similarity"] > matches[1]["similarity"]
