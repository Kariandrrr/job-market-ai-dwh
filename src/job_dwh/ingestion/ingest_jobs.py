import argparse
from datetime import date
from typing import Any

import httpx
from pydantic import ValidationError

from job_dwh.clients.alerts import emit_github_warning, send_telegram_alert
from job_dwh.clients.getmatch import fetch_getmatch_vacancies
from job_dwh.clients.habr_career import fetch_habr_vacancies
from job_dwh.clients.s3 import ObjectStorage
from job_dwh.clients.trudvsem import fetch_trudvsem_vacancies
from job_dwh.config import DEFAULT_SEARCH_QUERIES, Settings, settings
from job_dwh.contracts.vacancy_raw import BRONZE_ARROW_SCHEMA, RecordSource, VacancyBronzeRecord
from job_dwh.quarantine.writer import QuarantineBuffer, QuarantineThresholdExceeded

# Default cloud-friendly active pair (zero geo-blocking from CI runners).
# `trudvsem` remains supported via `--sources trudvsem` and in historical S3/Iceberg partitions.
DEFAULT_SOURCES: tuple[RecordSource, ...] = ("habr_career", "getmatch")
AVAILABLE_SOURCES: tuple[RecordSource, ...] = ("habr_career", "getmatch", "trudvsem")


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


def _fetch_for_source(
    source: RecordSource,
    queries: tuple[str, ...],
    logical_date: str,
    max_per_query: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if source == "habr_career":
        return fetch_habr_vacancies(
            queries=queries,
            logical_date=logical_date,
            max_per_query=min(max_per_query, 25),
        )
    if source == "getmatch":
        return fetch_getmatch_vacancies(
            queries=queries,
            logical_date=logical_date,
            max_per_query=min(max_per_query * 2, 10),
        )
    if source == "trudvsem":
        return fetch_trudvsem_vacancies(
            queries=queries,
            logical_date=logical_date,
            max_per_query=max_per_query,
        )

    raise ValueError(f"Unsupported source: {source}")


def _build_alert_message(
    dt: str,
    sources: tuple[RecordSource, ...],
    counts_by_source: dict[str, int],
    failed_sources: dict[str, str],
    missing_sources: list[str],
    quarantine: QuarantineBuffer,
    warn_quarantine: bool,
) -> tuple[str, bool]:
    """Format a structured operational message and return `(text, is_degraded)`."""
    is_degraded = bool(missing_sources) or warn_quarantine

    header = (
        f"⚠️ [job-market-dwh] DEGRADED INGESTION ({dt})"
        if is_degraded
        else f"✅ [job-market-dwh] Ingestion OK ({dt})"
    )

    lines = [header]
    for src in sources:
        cnt = counts_by_source.get(src, 0)
        if src in failed_sources:
            lines.append(f"• {src}: 0 rows ❌ ({failed_sources[src]})")
        elif cnt == 0:
            lines.append(f"• {src}: 0 rows ⚠️ (empty API response / 0 valid vacancies)")
        else:
            lines.append(f"• {src}: {cnt} rows ✓")

    lines.append(
        f"Total valid: {quarantine.valid_count} | "
        f"In quarantine: {quarantine.rejected_count} ({quarantine.error_rate:.1%})"
    )

    if missing_sources:
        srcs_arg = " ".join(missing_sources)
        lines.append(
            "Backfill missing source from RU IP:\n"
            f"uv run python -m job_dwh.ingestion.ingest_jobs --dt {dt} --sources {srcs_arg}"
        )

    return "\n".join(lines), is_degraded


def run_daily_ingestion(
    logical_date: str | None = None,
    sources: tuple[RecordSource, ...] = AVAILABLE_SOURCES,
    queries: tuple[str, ...] = DEFAULT_SEARCH_QUERIES,
    max_per_query: int = 50,
    cfg: Settings = settings,
) -> dict[str, Any]:
    """Idempotent daily ingestion into Bronze Parquet + Quarantine JSONL.

    Alerts on 4 distinct operational conditions:
    1. Network/HTTP failure of any individual source (Bulkhead isolation + degraded alert).
    2. Silent zero-row anomaly when an API returns HTTP 200 OK but 0 valid vacancies.
    3. Elevated quarantine rate (> warn_rate, e.g. 5%).
    4. Critical failure (all sources down OR quarantine > fail_rate, e.g. 30%).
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
    failed_sources: dict[str, str] = {}
    empty_sources: list[str] = []

    for source in sources:
        print(f"[{dt}] Fetching source='{source}' across {len(queries)} queries...")
        try:
            candidates = _fetch_for_source(
                source=source,
                queries=queries,
                logical_date=dt,
                max_per_query=max_per_query,
            )
        except httpx.HTTPError as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failed_sources[source] = err_msg
            counts_by_source[source] = 0
            print(
                f"  ⚠ Source '{source}' unreachable ({err_msg}) — "
                "isolated via Bulkhead, continuing with remaining sources."
            )
            continue

        valid_rows = _validate_batch(source=source, candidates=candidates, quarantine=quarantine)
        counts_by_source[source] = len(valid_rows)

        if valid_rows:
            bronze_key = f"bronze/vacancies/dt={dt}/source={source}/part-000.parquet"
            uri = storage.put_parquet(bronze_key, rows=valid_rows, schema=BRONZE_ARROW_SCHEMA)
            written_paths[source] = uri
            print(f"  ✓ Stored {len(valid_rows)} valid '{source}' rows -> {uri}")
        else:
            empty_sources.append(source)
            print(f"  ⚠ Zero valid rows returned for '{source}'!")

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

    missing_sources = [src for src in sources if counts_by_source.get(src, 0) == 0]

    if len(missing_sources) == len(sources) and quarantine.rejected_count == 0:
        alert_msg = (
            f"🚨 [job-market-dwh] CRITICAL: 0 rows from all sources on {dt}!\n"
            f"Errors: {failed_sources or 'empty API response'}"
        )
        emit_github_warning("All Sources Empty or Failed", alert_msg)
        send_telegram_alert(alert_msg, cfg=cfg)
        raise RuntimeError(alert_msg)

    try:
        warn_triggered = quarantine.check_circuit_breaker()
    except QuarantineThresholdExceeded as exc:
        alert_msg = (
            f"🚨 [job-market-dwh] CIRCUIT BREAKER TRIPPED ({dt}): {exc}\n"
            f"Forensic log saved to: {quarantine_uri}"
        )
        emit_github_warning("Quarantine Circuit Breaker", alert_msg)
        send_telegram_alert(alert_msg, cfg=cfg)
        raise

    alert_text, is_degraded = _build_alert_message(
        dt=dt,
        sources=sources,
        counts_by_source=counts_by_source,
        failed_sources=failed_sources,
        missing_sources=missing_sources,
        quarantine=quarantine,
        warn_quarantine=warn_triggered,
    )
    print(alert_text)

    if missing_sources:
        emit_github_warning(
            "Missing Source Data",
            f"Missing data on {dt} for sources: {', '.join(missing_sources)}",
        )

    send_telegram_alert(alert_text, cfg=cfg)

    return {
        "logical_date": dt,
        "valid_total": quarantine.valid_count,
        "counts_by_source": counts_by_source,
        "failed_sources": failed_sources,
        "empty_sources": empty_sources,
        "missing_sources": missing_sources,
        "is_degraded": is_degraded,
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
        default=list(DEFAULT_SOURCES),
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
