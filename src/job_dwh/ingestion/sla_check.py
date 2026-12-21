"""External Dead Man's Switch / Data Freshness SLA Monitor for S3 Bronze.

Inspects physical Parquet partitions `dt=<YYYY-MM-DD>/source=<src>/part-000.parquet`
in S3 (via Parquet footer metadata) after the scheduled ingestion window.
In scheduled mode (`--quiet-when-ok`), stays silent on healthy days to avoid duplicate
Telegram notifications and fires an alert ONLY on an actual SLA breach.
"""

from __future__ import annotations

import argparse
import io
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import boto3
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from job_dwh.clients.alerts import emit_github_warning, send_telegram_alert
from job_dwh.config import Settings, settings
from job_dwh.contracts.vacancy_raw import RecordSource
from job_dwh.ingestion.ingest_jobs import AVAILABLE_SOURCES, DEFAULT_SOURCES

MSK_TZ = ZoneInfo("Europe/Moscow")


def _count_parquet_rows(key: str, cfg: Settings) -> int | None:
    """Return Parquet row count if object exists, or None if partition is missing"""
    clean_key = key.lstrip("/")

    if cfg.storage_backend == "local":
        target: Path = cfg.local_data_dir / clean_key
        if not target.exists():
            return None
        return pq.read_metadata(target).num_rows

    s3 = boto3.client(
        "s3",
        endpoint_url=cfg.s3_endpoint_url,
        region_name=cfg.s3_region,
        aws_access_key_id=cfg.s3_access_key,
        aws_secret_access_key=cfg.s3_secret_key,
    )
    try:
        obj = s3.get_object(Bucket=cfg.s3_bucket, Key=clean_key)
        payload = obj["Body"].read()
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"NoSuchKey", "404", "NotFound"}:
            return None
        raise

    return pq.read_metadata(io.BytesIO(payload)).num_rows


def check_bronze_sla(
    logical_date: str | None = None,
    expected_resources: tuple[RecordSource, ...] = AVAILABLE_SOURCES,
    quite_when_ok: bool = False,
    cfg: Settings = settings,
) -> dict[str, Any]:
    dt = logical_date or datetime.now(MSK_TZ).date().isoformat()

    counts: dict[str, int] = {}
    missing: list[str] = []

    for src in expected_resources:
        key = f"bronze/vacancies/dt={dt}/source={src}/part-000.parquet"
        row_count = _count_parquet_rows(key=key, cfg=cfg)
        if row_count is None or row_count == 0:
            counts[src] = 0
            missing.append(src)
        else:
            counts[src] = row_count

    sla_ok = len(missing) == 0
    header = (
        f"✅ [job-market-dwh] Bronze SLA OK ({dt})"
        if sla_ok
        else f"🚨 [job-market-dwh] Bronze SLA BREACH ({dt})"
    )

    lines = [header]
    for src in expected_resources:
        cnt = counts[src]
        if cnt > 0:
            lines.append(f"• {src}: {cnt} rows in S3 ✓")
        else:
            lines.append(f"• {src}: MISSING in S3 ❌")

    if missing:
        srcs_arg = " ".join(missing)
        lines.append(
            "Backfill command:\n"
            f"uv run python -m job_dwh.ingestion.ingest_jobs --dt {dt} --sources {srcs_arg}"
        )

    message = "\n".join(lines)
    print(message)

    if missing:
        emit_github_warning(
            "Bronze SLA Breach",
            f"Missing S3 partitions on {dt}: {', '.join(missing)}",
        )

    if not (sla_ok and quite_when_ok):
        send_telegram_alert(message, cfg=cfg)

    return {
        "logical_date": dt,
        "sla_ok": sla_ok,
        "counts_by_source": counts,
        "missing_sources": missing,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit S3 Bronze partitions for data freshness SLA and send Telegram report"
    )
    parser.add_argument(
        "--dt",
        default=None,
        help="Logical date YYYY-MM-DD (defaults to today in Europe/Moscow)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=AVAILABLE_SOURCES,
        default=list(DEFAULT_SOURCES),
        help="Expected sources in S3 (defaults to habr_career + getmatch)",
    )
    parser.add_argument(
        "--quiet-when-ok",
        action="store_true",
        help="Send Telegram alert ONLY when an SLA breach is detected (Dead Man's Switch mode)",
    )
    parser.add_argument(
        "--fail-on-missing",
        action="store_true",
        help="Exit with code 1 if any source partition is missing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = check_bronze_sla(
        logical_date=args.dt,
        expected_resources=tuple(args.sources),
        quite_when_ok=args.quiet_when_ok,
    )
    if args.fail_on_missing and not res["sla_ok"]:
        raise SystemExit(1)
