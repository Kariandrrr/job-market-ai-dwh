"""Integration tests for Stage 2 PySpark + Apache Iceberg Silver layer.

Automatically skipped in lightweight GitHub Actions CI (`uv sync --dev` without `pyspark`)
and executed locally when the `lakehouse` optional dependency group is installed.
"""

from __future__ import annotations

import importlib.util
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from job_dwh.config import Settings
from job_dwh.contracts.vacancy_raw import BRONZE_ARROW_SCHEMA, VacancyBronzeRecord

if importlib.util.find_spec("pyspark") is None:
    pytest.skip("pyspark extra is not installed", allow_module_level=True)


def _write_bronze_partition(
    data_dir: Path,
    dt: str,
    source: str,
    records: list[dict[str, Any]],
) -> None:
    """Validate and write a synthetic Bronze Parquet partition for integration testing."""
    validated = [VacancyBronzeRecord.model_validate(r).model_dump() for r in records]
    part_dir = data_dir / "bronze" / "vacancies" / f"dt={dt}" / f"source={source}"
    target = part_dir / "part-000.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(validated, schema=BRONZE_ARROW_SCHEMA)
    pq.write_table(table, target, compression="snappy")


def _base_row(**overrides: Any) -> dict[str, Any]:
    """Build a baseline valid Bronze vacancy record for Silver Iceberg MERGE tests."""
    row: dict[str, Any] = {
        "record_source": "habr_career",
        "source_vacancy_id": "101",
        "url": "https://career.habr.com/vacancies/101",
        "title": "Junior Data Engineer (DWH)",
        "employer_id": "emp-1",
        "employer_name": "Analytics Tech",
        "employer_inn": "7707083893",
        "employer_accredited_it": True,
        "location_name": "Moscow",
        "is_remote_declared": True,
        "employment_type": "full_time",
        "schedule_type": "remote",
        "qualification_declared": "Junior",
        "education_required": None,
        "salary_from": 100000.0,
        "salary_to": 140000.0,
        "salary_currency": "RUB",
        "salary_is_gross": False,
        "skills_raw": ["SQL", "PySpark", "Apache Iceberg"],
        "description_raw": (
            "<p>Designing lakehouse data marts with PySpark and Apache Iceberg.</p>"
        ),
        "published_at": "2026-12-07T10:00:00+03:00",
        "is_archived": False,
        "logical_date": "2026-12-08",
        "ingested_at": datetime(2026, 12, 8, 3, 15, tzinfo=UTC),
    }
    row.update(overrides)
    return row


def test_silver_iceberg_idempotent_merge_and_time_travel(tmp_path: Path) -> None:
    """Verify intra-batch deduplication, idempotent HashDiff MERGE, FX/gross-to-net salary
    normalization, bilingual grade extraction, and Apache Iceberg snapshot Time Travel.
    """
    from job_dwh.lakehouse.bronze_to_silver import run_bronze_to_silver
    from job_dwh.lakehouse.spark_session import build_spark_session

    cfg = Settings(
        storage_backend="local",
        local_data_dir=tmp_path,
        iceberg_catalog_name="test_lh",
        fx_usd_rub=100.0,
    )
    spark = build_spark_session(cfg=cfg, app_name="pytest-silver-iceberg", shuffle_partitions=2)

    try:
        # Day 1 (2026-12-08): 2 distinct vacancies + 1 older duplicate of vacancy 101
        _write_bronze_partition(
            tmp_path,
            dt="2026-12-08",
            source="habr_career",
            records=[
                _base_row(
                    source_vacancy_id="101",
                    salary_from=100000.0,
                    salary_to=140000.0,
                    ingested_at=datetime(2026, 12, 8, 3, 10, tzinfo=UTC),
                ),
                # Newer duplicate in same batch must win Window row_number() deduplication
                _base_row(
                    source_vacancy_id="101",
                    salary_from=110000.0,
                    salary_to=150000.0,
                    ingested_at=datetime(2026, 12, 8, 3, 20, tzinfo=UTC),
                ),
            ],
        )
        _write_bronze_partition(
            tmp_path,
            dt="2026-12-08",
            source="trudvsem",
            records=[
                _base_row(
                    record_source="trudvsem",
                    source_vacancy_id="tv-202",
                    # Specifically exercises Cyrillic title regex ('ведущий' -> 'senior')
                    title="Ведущий инженер данных",
                    qualification_declared=None,
                    salary_from=2000.0,
                    salary_to=2000.0,
                    salary_currency="USD",
                    salary_is_gross=True,  # 2000 * 100 * 0.87 = 174_000 RUB net
                )
            ],
        )

        day1_stats = run_bronze_to_silver(logical_date="2026-12-08", cfg=cfg, spark=spark)[0]
        assert day1_stats.bronze_rows_read == 3
        assert day1_stats.deduped_batch_rows == 2
        assert day1_stats.total_silver_vacancies == 2
        assert day1_stats.total_change_versions == 2
        day1_snapshot = day1_stats.latest_snapshot_id
        assert day1_snapshot is not None

        # Re-run Day 1 to verify strict idempotency: version_num must remain 1
        rerun_stats = run_bronze_to_silver(logical_date="2026-12-08", cfg=cfg, spark=spark)[0]
        assert rerun_stats.total_silver_vacancies == 2
        assert rerun_stats.total_change_versions == 2

        rows_d1 = {
            r["source_vacancy_id"]: r for r in spark.table("test_lh.silver.vacancies").collect()
        }
        assert rows_d1["101"]["grade_normalized"] == "junior"
        assert rows_d1["101"]["salary_mid_rub_net"] == 130000.0
        assert rows_d1["101"]["version_num"] == 1
        assert rows_d1["tv-202"]["grade_normalized"] == "senior"
        assert rows_d1["tv-202"]["salary_mid_rub_net"] == 174000.0

        # Day 2 (2026-12-09): vacancy 101 raises salary -> version 2; tv-202 unchanged -> version 1
        _write_bronze_partition(
            tmp_path,
            dt="2026-12-09",
            source="habr_career",
            records=[
                _base_row(
                    source_vacancy_id="101",
                    salary_from=140000.0,
                    salary_to=180000.0,
                    logical_date="2026-12-09",
                    ingested_at=datetime(2026, 12, 9, 3, 15, tzinfo=UTC),
                )
            ],
        )
        _write_bronze_partition(
            tmp_path,
            dt="2026-12-09",
            source="trudvsem",
            records=[
                _base_row(
                    record_source="trudvsem",
                    source_vacancy_id="tv-202",
                    title="Ведущий инженер данных",
                    qualification_declared=None,
                    salary_from=2000.0,
                    salary_to=2000.0,
                    salary_currency="USD",
                    salary_is_gross=True,
                    logical_date="2026-12-09",
                    ingested_at=datetime(2026, 12, 9, 3, 15, tzinfo=UTC),
                )
            ],
        )

        day2_stats = run_bronze_to_silver(logical_date="2026-12-09", cfg=cfg, spark=spark)[0]
        assert day2_stats.total_silver_vacancies == 2
        # 2 initial states + 1 mutated state for vacancy 101 = 3 change versions
        assert day2_stats.total_change_versions == 3

        rows_d2 = {
            r["source_vacancy_id"]: r for r in spark.table("test_lh.silver.vacancies").collect()
        }
        assert rows_d2["101"]["version_num"] == 2
        assert rows_d2["101"]["first_seen_dt"] == "2026-12-08"
        assert rows_d2["101"]["last_seen_dt"] == "2026-12-09"
        assert rows_d2["101"]["salary_mid_rub_net"] == 160000.0

        assert rows_d2["tv-202"]["version_num"] == 1
        assert rows_d2["tv-202"]["last_seen_dt"] == "2026-12-09"

        # Iceberg Time Travel check: Day 1 snapshot still returns 130_000
        tt_row = spark.sql(
            f"SELECT salary_mid_rub_net, version_num FROM test_lh.silver.vacancies "
            f"VERSION AS OF {day1_snapshot} WHERE source_vacancy_id = '101'"
        ).collect()[0]
        assert tt_row["salary_mid_rub_net"] == 130000.0
        assert tt_row["version_num"] == 1
    finally:
        spark.stop()
