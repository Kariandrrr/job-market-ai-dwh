"""Yandex Cloud Functions entrypoint (`ru-central1` Russian IP)."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from job_dwh.ingestion.ingest_jobs import AVAILABLE_SOURCES, run_daily_ingestion

MSK_TZ = ZoneInfo("Europe/Moscow")


def _extract_payload(event: dict[str, Any] | str | None) -> dict[str, Any]:
    if not event:
        return {}
    if isinstance(event, str):
        try:
            parsed = json.loads(event)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    if isinstance(event, dict) and isinstance(event.get("body"), str) and event["body"].strip():
        try:
            parsed_body = json.loads(event["body"])
            if isinstance(parsed_body, dict):
                return parsed_body
        except json.JSONDecodeError:
            pass
    return event if isinstance(event, dict) else {}


def handler(event: dict[str, Any] | None, context: Any) -> dict[str, Any]:
    payload = _extract_payload(event)
    logical_date: str = payload.get("logical_date") or datetime.now(MSK_TZ).date().isoformat()

    raw_sources = payload.get("sources")
    sources = tuple(raw_sources) if raw_sources else AVAILABLE_SOURCES
    max_per_query = int(payload.get("max_per_query", 50))

    result = run_daily_ingestion(
        logical_date=logical_date,
        sources=sources,
        max_per_query=max_per_query,
    )
    return {
        "statusCode": 200,
        "body": result,
    }
