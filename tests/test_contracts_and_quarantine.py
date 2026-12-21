"""Unit tests for Stage 1 Bronze contracts, Quarantine circuit breaker, Bulkhead isolation,
serverless entrypoint routing, and the S3 Data Freshness SLA monitor.
"""

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from job_dwh.clients.s3 import ObjectStorage
from job_dwh.config import Settings
from job_dwh.contracts.vacancy_raw import (
    BRONZE_ARROW_SCHEMA,
    VacancyBronzeRecord,
    clean_html_text,
    compute_text_sha256,
)
from job_dwh.ingestion.ingest_jobs import _validate_batch
from job_dwh.quarantine.writer import QuarantineBuffer, QuarantineThresholdExceeded


def _sample_valid_dict(**overrides: Any) -> dict[str, Any]:
    """Build a minimal valid Bronze vacancy payload with optional field overrides."""
    base: dict[str, Any] = {
        "record_source": "habr_career",
        "source_vacancy_id": "1000169941",
        "url": "https://career.habr.com/vacancies/1000169941",
        "title": "Data Engineer (DWH)",
        "employer_id": "1000121804",
        "employer_name": "ViTech Analytics",
        "employer_inn": None,
        "employer_accredited_it": True,
        "location_name": "Moscow",
        "is_remote_declared": True,
        "employment_type": "full_time",
        "schedule_type": "remote",
        "qualification_declared": "Junior",
        "education_required": None,
        "salary_from": 110000.0,
        "salary_to": 160000.0,
        "salary_currency": "rur",
        "salary_is_gross": False,
        "skills_raw": ["SQL", "ClickHouse", "sql", "dbt"],
        "description_raw": (
            "<p>Building an analytical data warehouse on <b>ClickHouse</b> and dbt.</p>"
        ),
        "published_at": "2026-11-27T11:02:21+03:00",
        "is_archived": False,
        "logical_date": "2026-11-29",
    }
    base.update(overrides)
    return base


def test_html_cleaning_and_deterministic_sha256() -> None:
    """Verify HTML stripping and case/whitespace-insensitive SHA-256 hashing."""
    html_a = "<p>Hiring a <strong>Data Engineer</strong> &amp; DWH developer!</p>"
    html_b = "  hiring a   data engineer & DWH developer! \n\t "

    clean_a = clean_html_text(html_a)
    clean_b = clean_html_text(html_b)

    assert clean_a == "Hiring a Data Engineer & DWH developer!"
    assert compute_text_sha256(clean_a) == compute_text_sha256(clean_b)


def test_valid_contract_normalizes_currency_and_skills() -> None:
    """Verify currency normalization (RUR -> RUB), skill deduplication, and UTC awareness."""
    record = VacancyBronzeRecord.model_validate(_sample_valid_dict())

    assert record.salary_currency == "RUB"
    assert record.skills_raw == ["SQL", "ClickHouse", "dbt"]
    assert (
        record.description_clean == "Building an analytical data warehouse on ClickHouse and dbt."
    )
    assert len(record.description_hash) == 64
    assert record.published_at.tzinfo is not None


def test_inverted_salary_and_short_description_route_to_quarantine() -> None:
    """Verify invalid records are diverted to Quarantine JSONL without dropping valid rows."""
    q = QuarantineBuffer(stage="ingestion", logical_date="2026-11-29", fail_rate=0.80)

    good = _sample_valid_dict(source_vacancy_id="1")
    bad_salary = _sample_valid_dict(
        source_vacancy_id="2",
        salary_from=250000.0,
        salary_to=100000.0,
    )
    bad_desc = _sample_valid_dict(
        source_vacancy_id="3",
        description_raw="<p>Too short</p>",
    )

    candidates = [(good, good), (bad_salary, bad_salary), (bad_desc, bad_desc)]
    valid_rows = _validate_batch("habr_career", candidates, quarantine=q)

    assert len(valid_rows) == 1
    assert q.valid_count == 1
    assert q.rejected_count == 2
    assert {r.source_vacancy_id for r in q.records} == {"2", "3"}

    jsonl_lines = q.to_jsonl_bytes().decode("utf-8").strip().splitlines()
    assert len(jsonl_lines) == 2
    parsed_first = json.loads(jsonl_lines[0])
    assert parsed_first["stage"] == "ingestion"
    assert "salary_from" in parsed_first["error_reason"]


def test_circuit_breaker_trips_above_fail_rate() -> None:
    """Verify QuarantineBuffer raises QuarantineThresholdExceeded when error_rate > fail_rate."""
    q = QuarantineBuffer(stage="ingestion", logical_date="2026-11-29", fail_rate=0.30)
    q.mark_valid()
    q.add_rejected("trudvsem", {"id": "bad-1"}, "missing title", source_vacancy_id="bad-1")

    # 1 out of 2 failed = 50% > 30% fail_rate
    with pytest.raises(QuarantineThresholdExceeded):
        q.check_circuit_breaker()


def test_local_parquet_storage_roundtrip(tmp_path: Path) -> None:
    """Verify Parquet serialization strictly preserves BRONZE_ARROW_SCHEMA."""
    cfg = Settings(storage_backend="local", local_data_dir=tmp_path)
    storage = ObjectStorage(cfg=cfg)

    rec = VacancyBronzeRecord.model_validate(_sample_valid_dict())
    key = "bronze/vacancies/dt=2026-11-29/source=habr_career/part-000.parquet"
    written_path = storage.put_parquet(key, [rec.model_dump()], schema=BRONZE_ARROW_SCHEMA)

    table = pq.read_table(written_path)
    assert table.num_rows == 1
    assert table.schema.equals(BRONZE_ARROW_SCHEMA)
    assert table.column("description_hash")[0].as_py() == rec.description_hash


def test_settings_loads_env_and_fails_fast_on_incomplete_s3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Settings rejects placeholder S3 credentials when STORAGE_BACKEND='s3'."""
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "your_bucket_name")
    monkeypatch.setenv("S3_ACCESS_KEY", "")
    monkeypatch.setenv("S3_SECRET_KEY", "")

    with pytest.raises(ValueError, match="S3_BUCKET"):
        Settings(_env_file=None)

    monkeypatch.setenv("S3_BUCKET", "karina-job-dwh-2026")
    monkeypatch.setenv("S3_ACCESS_KEY", "YCAJ_REAL_KEY")
    monkeypatch.setenv("S3_SECRET_KEY", "YCM_REAL_SECRET")

    cfg = Settings(_env_file=None)
    assert cfg.storage_backend == "s3"
    assert cfg.s3_bucket == "karina-job-dwh-2026"


def test_bulkhead_isolates_geo_blocked_source_and_saves_healthy_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP timeout on one source is isolated via Bulkhead and sends a degraded alert."""
    import httpx

    from job_dwh.ingestion import ingest_jobs

    sent_alerts: list[str] = []

    def fake_fetch(
        source: str,
        queries: tuple[str, ...],
        logical_date: str,
        max_per_query: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if source == "trudvsem":
            raise httpx.ReadTimeout("Geo-filtered timeout from foreign CI runner")
        good = _sample_valid_dict(logical_date=logical_date)
        return [(good, good)]

    monkeypatch.setattr(ingest_jobs, "_fetch_for_source", fake_fetch)
    monkeypatch.setattr(
        ingest_jobs,
        "send_telegram_alert",
        lambda msg, cfg=None: sent_alerts.append(msg) or True,
    )

    cfg = Settings(storage_backend="local", local_data_dir=tmp_path)
    res = ingest_jobs.run_daily_ingestion(
        logical_date="2026-12-17",
        sources=("trudvsem", "habr_career"),
        cfg=cfg,
    )

    assert res["valid_total"] == 1
    assert res["is_degraded"] is True
    assert res["missing_sources"] == ["trudvsem"]
    assert res["counts_by_source"] == {"trudvsem": 0, "habr_career": 1}
    assert "trudvsem" in res["failed_sources"]
    assert "habr_career" in res["bronze_paths"]
    assert len(sent_alerts) == 1
    assert "⚠️ [job-market-dwh] DEGRADED INGESTION" in sent_alerts[0]
    assert "--dt 2026-12-17 --sources trudvsem" in sent_alerts[0]


def test_silent_empty_source_triggers_degraded_alert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 200 OK with zero valid rows triggers a degraded completeness alert."""
    from job_dwh.ingestion import ingest_jobs

    sent_alerts: list[str] = []

    def fake_fetch(
        source: str,
        queries: tuple[str, ...],
        logical_date: str,
        max_per_query: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        if source == "trudvsem":
            return []  # HTTP 200 OK, but 0 items returned
        good = _sample_valid_dict(logical_date=logical_date)
        return [(good, good)]

    monkeypatch.setattr(ingest_jobs, "_fetch_for_source", fake_fetch)
    monkeypatch.setattr(
        ingest_jobs,
        "send_telegram_alert",
        lambda msg, cfg=None: sent_alerts.append(msg) or True,
    )

    cfg = Settings(storage_backend="local", local_data_dir=tmp_path)
    res = ingest_jobs.run_daily_ingestion(
        logical_date="2026-12-17",
        sources=("trudvsem", "habr_career"),
        cfg=cfg,
    )

    assert res["is_degraded"] is True
    assert res["empty_sources"] == ["trudvsem"]
    assert res["missing_sources"] == ["trudvsem"]
    assert len(sent_alerts) == 1
    assert "empty API response / 0 valid vacancies" in sent_alerts[0]


def test_yc_handler_routes_custom_sources_and_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Yandex Cloud handler parses JSON event arguments into run_daily_ingestion."""
    from job_dwh.ingestion import yc_handler

    captured: dict[str, Any] = {}

    def fake_run(
        logical_date: str | None = None,
        sources: tuple[str, ...] = (),
        max_per_query: int = 50,
    ) -> dict[str, Any]:
        captured["logical_date"] = logical_date
        captured["sources"] = sources
        captured["max_per_query"] = max_per_query
        return {"valid_total": 42}

    monkeypatch.setattr(yc_handler, "run_daily_ingestion", fake_run)

    resp = yc_handler.handler(
        {"logical_date": "2026-12-17", "sources": ["trudvsem"], "max_per_query": 25},
        context=None,
    )
    assert resp["statusCode"] == 200
    assert resp["body"]["valid_total"] == 42
    assert captured == {
        "logical_date": "2026-12-17",
        "sources": ("trudvsem",),
        "max_per_query": 25,
    }


def test_bronze_sla_monitor_detects_missing_source_partition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Dead Man's Switch SLA monitor flags missing S3/local source partitions."""
    from job_dwh.ingestion import sla_check

    cfg = Settings(storage_backend="local", local_data_dir=tmp_path)
    store = ObjectStorage(cfg=cfg)
    row = VacancyBronzeRecord.model_validate(_sample_valid_dict(logical_date="2026-12-19"))
    store.put_parquet(
        "bronze/vacancies/dt=2026-12-19/source=habr_career/part-000.parquet",
        rows=[row.model_dump()],
        schema=BRONZE_ARROW_SCHEMA,
    )

    sent_alerts: list[str] = []
    monkeypatch.setattr(
        sla_check,
        "send_telegram_alert",
        lambda msg, cfg=None: sent_alerts.append(msg) or True,
    )

    res = sla_check.check_bronze_sla(logical_date="2026-12-19", cfg=cfg)
    assert res["sla_ok"] is False
    assert res["counts_by_source"] == {"habr_career": 1, "getmatch": 0}
    assert res["missing_sources"] == ["getmatch"]
    assert len(sent_alerts) == 1
    assert "Bronze SLA BREACH (2026-12-19)" in sent_alerts[0]
    assert "getmatch: MISSING in S3" in sent_alerts[0]


def test_getmatch_offer_normalization_and_contract() -> None:
    """Verify GetMatch JSON payload maps cleanly into a valid VacancyBronzeRecord."""
    from job_dwh.clients.getmatch import normalize_getmatch_offer

    raw_offer: dict[str, Any] = {
        "id": 34505,
        "position": "Data Warehouse Developer",
        "url": "/vacancies/34505-dwh-developer",
        "published_at": "2026-12-21T09:10:24.875246",
        "is_active": True,
        "salary_hidden": False,
        "salary_display_from": 140000,
        "salary_display_to": 200000,
        "salary_currency": "RUB",
        "salary_taxes": "net",
        "seniority": "middle",
        "company": {
            "id": None,
            "name": "SberTech",
            "url": "/companies/GNRXrNQz-sber",
        },
        "location_requirements": [
            {"city": "Moscow", "format": "remote", "exclude": False},
        ],
        "skills_objects": [
            {"name": "SQL"},
            {"name": "Greenplum"},
            {"name": "PySpark"},
        ],
        "description": (
            "<h2>About the role</h2><p>Designing analytical data marts and ETL pipelines.</p>"
        ),
    }

    mapped = normalize_getmatch_offer(raw_offer, logical_date="2026-12-21")
    record = VacancyBronzeRecord.model_validate(mapped)

    assert record.record_source == "getmatch"
    assert record.source_vacancy_id == "34505"
    assert record.employer_id == "GNRXrNQz-sber"
    assert record.is_remote_declared is True
    assert record.qualification_declared == "middle"
    assert record.salary_from == 140000.0
    assert record.salary_is_gross is False
    assert record.skills_raw == ["SQL", "Greenplum", "PySpark"]
