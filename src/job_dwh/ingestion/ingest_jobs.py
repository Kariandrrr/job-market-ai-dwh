import argparse
from datetime import date
from typing import Any

from pydantic import ValidationError

from job_dwh.clients.alerts import send_telegram_alert
from job_dwh.clients.habr_career import fetch_habr_vacancies
from job_dwh.clients.s3 import ObjectStorage
from job_dwh.clients.trudvsem import fetch_trudvsem_vacancies
from job_dwh.config import DEFAULT_SEARCH_QUERIES, Settings, settings
from job_dwh.contracts.vacancy_raw import BRONZE_ARROW_SCHEMA, RecordSource, VacancyBronzeRecord
from job_dwh.quarantine.writer import QuarantineBuffer

AVAILABLE_SOURCES: tuple[RecordSource, ...] = ("trudvsem", "habr_career")


def _validate_batch(
    source: RecordSource,
    candidates: list[tuple[dict[str, Any], dict[str, Any]]],
    quarantine: QuarantineBuffer,
) -> list[dict[str, Any]]:
    valid_rows: list[dict[str, Any]] = []

    for mapped_dict, raw_payload in candidates:
        vac_id = str(mapped_dict.get("source_vacancy_id") or "") or None
        try:
            record = VacancyBronzeRecord.model_validate(mapped_dict)
            valid_rows.append(record.model_dump())
            quarantine.mark_valid()
        except (ValidationError, ValueError, TypeError) as exc:
            quarantine.add_rejected(
                record_source=source,
                raw_payload=raw_payload,
                error=exc,
                source_vacancy_id=vac_id,
            )

    return valid_rows


def run_daily_ingestion(
    logical_date: str | None = None,
    sources: tuple[RecordSource, ...] = AVAILABLE_SOURCES,
    queries: tuple[str, ...] = DEFAULT_SEARCH_QUERIES,
    max_per_query: int = 50,
    cfg: Settings = settings,
) -> dict[str, Any]:
    """Idempotent daily ingestion into Bronze Parquet + Quarantine JSONL.

    Safe to re-run for the same `logical_date`: deterministic object keys are overwritten.
    """
    dt = logical_date or date.today().isoformat()
    storage = ObjectStorage(cfg=cfg)
    quarantine = QuarantineBuffer(
        stage="ingestion",
        logical_date=dt,
        warn_rate=cfg.quarantine_warn_rate,
        fail_rate=cfg.quarantine_fail_rate,
    )

    written_paths: dict[str, str] = {}
    counts_by_source: dict[str, int] = {}

    for source in sources:
        print(f"[{dt}] Fetching source='{source}' across {len(queries)} queries...")
        if source == "trudvsem":
            candidates = fetch_trudvsem_vacancies(
                queries=queries,
                logical_date=dt,
                max_per_query=max_per_query,
            )
        elif source == "habr_career":
            candidates = fetch_habr_vacancies(
                queries=queries,
                logical_date=dt,
                max_per_query=min(max_per_query, 25),
            )
        else:
            raise ValueError(f"Unsupported source: {source}")

        valid_rows = _validate_batch(source=source, candidates=candidates, quarantine=quarantine)
        counts_by_source[source] = len(valid_rows)

        if valid_rows:
            bronze_key = f"bronze/vacancies/dt={dt}/source={source}/part-000.parquet"
            uri = storage.put_parquet(bronze_key, rows=valid_rows, schema=BRONZE_ARROW_SCHEMA)
            written_paths[source] = uri
            print(f"  ✓ Stored {len(valid_rows)} valid '{source}' rows -> {uri}")
        else:
            print(f"  ! Zero valid rows returned for '{source}'")

    # Persist quarantined records BEFORE tripping the circuit breaker so forensic logs survive
    quarantine_uri: str | None = None
    if quarantine.rejected_count > 0:
        q_key = f"quarantine/stage=ingestion/dt={dt}/bad_records.jsonl"
        quarantine_uri = storage.put_bytes(
            q_key,
            quarantine.to_jsonl_bytes(),
            content_type="application/x-ndjson",
        )
        print(
            f"  ! Quarantined {quarantine.rejected_count} invalid record(s) "
            f"({quarantine.error_rate:.1%}) -> {quarantine_uri}"
        )

    warn_triggered = quarantine.check_circuit_breaker()

    summary = (
        f"[job-market-dwh] Ingestion {dt} finished: "
        f"valid={quarantine.valid_count} ({counts_by_source}), "
        f"quarantined={quarantine.rejected_count} ({quarantine.error_rate:.1%})"
    )
    print(summary)

    if warn_triggered:
        send_telegram_alert(f"⚠️ High quarantine rate: {summary}")

    return {
        "logical_date": dt,
        "valid_total": quarantine.valid_count,
        "counts_by_source": counts_by_source,
        "quarantined_total": quarantine.rejected_count,
        "error_rate": quarantine.error_rate,
        "bronze_paths": written_paths,
        "quarantine_path": quarantine_uri,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest IT job vacancies into Bronze Parquet + Quarantine"
    )
    parser.add_argument(
        "--dt",
        default=None,
        help="Logical date YYYY-MM-DD (defaults to today; pass {{ ds }} from Airflow)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=AVAILABLE_SOURCES,
        default=list(AVAILABLE_SOURCES),
        help="Sources to ingest",
    )
    parser.add_argument(
        "--max-per-query",
        type=int,
        default=50,
        help="Max vacancies per search query per source",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_daily_ingestion(
        logical_date=args.dt,
        sources=tuple(args.sources),
        max_per_query=args.max_per_query,
    )
