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
    base: dict[str, Any] = {
        "record_source": "habr_career",
        "source_vacancy_id": "1000169941",
        "url": "https://career.habr.com/vacancies/1000169941",
        "title": "Data Engineer (DWH)",
        "employer_id": "1000121804",
        "employer_name": "Ви.Тех",
        "employer_inn": None,
        "employer_accredited_it": True,
        "location_name": "Москва",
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
        "description_raw": "<p>Строим хранилище данных на <b>ClickHouse</b> и dbt.</p>",
        "published_at": "2026-11-27T11:02:21+03:00",
        "is_archived": False,
        "logical_date": "2026-11-29",
    }
    base.update(overrides)
    return base


def test_html_cleaning_and_deterministic_sha256() -> None:
    html_a = "<p>Ищем <strong>Data Engineer</strong> &amp; DWH разработчика!</p>"
    html_b = "  ищем   data engineer & DWH разработчика! \n\t "

    clean_a = clean_html_text(html_a)
    clean_b = clean_html_text(html_b)

    assert clean_a == "Ищем Data Engineer & DWH разработчика!"
    assert compute_text_sha256(clean_a) == compute_text_sha256(clean_b)


def test_valid_contract_normalizes_currency_and_skills() -> None:
    record = VacancyBronzeRecord.model_validate(_sample_valid_dict())

    assert record.salary_currency == "RUB"
    assert record.skills_raw == ["SQL", "ClickHouse", "dbt"]
    assert record.description_clean == "Строим хранилище данных на ClickHouse и dbt."
    assert len(record.description_hash) == 64
    assert record.published_at.tzinfo is not None


def test_inverted_salary_and_short_description_route_to_quarantine() -> None:
    q = QuarantineBuffer(stage="ingestion", logical_date="2026-11-29", fail_rate=0.80)

    good = _sample_valid_dict(source_vacancy_id="1")
    bad_salary = _sample_valid_dict(
        source_vacancy_id="2",
        salary_from=250000.0,
        salary_to=100000.0,
    )
    bad_desc = _sample_valid_dict(
        source_vacancy_id="3",
        description_raw="<p>Коротко</p>",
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
    q = QuarantineBuffer(stage="ingestion", logical_date="2026-11-29", fail_rate=0.30)
    q.mark_valid()
    q.add_rejected("trudvsem", {"id": "bad-1"}, "missing title", source_vacancy_id="bad-1")

    # 1 out of 2 failed = 50% > 30% fail_rate
    with pytest.raises(QuarantineThresholdExceeded):
        q.check_circuit_breaker()


def test_local_parquet_storage_roundtrip(tmp_path: Path) -> None:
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
    import httpx

    from job_dwh.ingestion import ingest_jobs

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
    monkeypatch.setattr(ingest_jobs, "send_telegram_alert", lambda _msg: False)

    cfg = Settings(storage_backend="local", local_data_dir=tmp_path)
    res = ingest_jobs.run_daily_ingestion(logical_date="2026-12-16", cfg=cfg)

    assert res["valid_total"] == 1
    assert res["counts_by_source"] == {"trudvsem": 0, "habr_career": 1}
    assert "trudvsem" in res["failed_sources"]
    assert "habr_career" in res["bronze_paths"]
