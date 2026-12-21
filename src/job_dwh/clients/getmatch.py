"""Client for the GetMatch Russian IT job board JSON API (`https://getmatch.ru/api/offers`).
- Open public JSON API (`200 OK` without keys or foreign CI geo-blocking).
- Publishes curated Russian IT & Data vacancies (Sber, Cloud.ru, Magnit Tech, VK, banks)
  with structured net/gross salaries (`RUB`/`USD`/`EUR`), skill tags, seniority,
  remote/hybrid/office formats, and full HTML vacancy descriptions.
"""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from job_dwh.config import settings

GETMATCH_LIST_URL = "https://getmatch.ru/api/offers"
GETMATCH_DETAIL_URL = "https://getmatch.ru/api/offers/{offer_id}"
GETMATCH_PUBLIC_BASE = "https://getmatch.ru"

_CORE_DATA_TERMS_RE = re.compile(
    r"(data\s*engineer|dwh|analytics\s*engineer|bi[-\s/]|etl|elt|хранилищ|"
    r"инженер\s*данных|аналитик\s*данных|data\s*analyst|product\s*analyst|"
    r"продуктовый\s*аналитик|clickhouse|pyspark|airflow|dbt|greenplum|iceberg)",
    re.IGNORECASE,
)
_DATA_ROLE_HINTS = ("data", "dwh", "bi", "аналитик", "инженер", "хранилищ", "etl", "ml")


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@retry(
    retry=retry_if_exception(_is_retryable_error),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_offers_page(client: httpx.Client, limit: int, offset: int) -> dict[str, Any]:
    resp = client.get(GETMATCH_LIST_URL, params={"limit": limit, "offset": offset})
    resp.raise_for_status()
    return resp.json()


@retry(
    retry=retry_if_exception(_is_retryable_error),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_offer_detail(client: httpx.Client, offer_id: int | str) -> dict[str, Any]:
    resp = client.get(GETMATCH_DETAIL_URL.format(offer_id=offer_id))
    resp.raise_for_status()
    return resp.json()


def _matches_queries(offer: dict[str, Any], queries: tuple[str, ...]) -> bool:
    """Return True if an offer matches any target Data/DWH/Analytics search query."""
    title = (offer.get("position") or "").strip()
    title_low = title.lower()
    skills_str = " ".join(
        str(s.get("name") or "") for s in (offer.get("skills_objects") or []) if isinstance(s, dict)
    )
    for q in queries:
        q_low = q.strip().lower()
        if q_low and (q_low in title_low or q_low in skills_str.lower()):
            return True

    if _CORE_DATA_TERMS_RE.search(title):
        return True

    if any(hint in title_low for hint in _DATA_ROLE_HINTS) and _CORE_DATA_TERMS_RE.search(
        skills_str
    ):
        return True

    return False


def _extract_employer_id(company: dict[str, Any]) -> str:
    """Derive a stable business key for Hub_Employer from GetMatch company metadata."""
    if company.get("id") is not None:
        return str(company["id"])
    comp_url = str(company.get("url") or "").strip().rstrip("/")
    if "/" in comp_url:
        slug = comp_url.rsplit("/", 1)[-1].strip()
        if slug:
            return slug

    name = str(company.get("name") or "").strip().lower()
    slug_fallback = re.sub(r"[^a-zа-яё0-9]+", "-", name).strip("-")
    return slug_fallback or "unknown"


def normalize_getmatch_offer(raw_offer: dict[str, Any], logical_date: str) -> dict[str, Any]:
    """Map a GetMatch offer JSON payload to the unified Bronze contract dictionary."""
    offer_id = str(raw_offer.get("id") or "")
    rel_url = str(raw_offer.get("url") or f"/vacancies/{offer_id}")
    full_url = rel_url if rel_url.startswith("http") else f"{GETMATCH_PUBLIC_BASE}{rel_url}"

    company = raw_offer.get("company") or {}
    employer_name = str(company.get("name") or "").strip() or "Hidden Employer"
    employer_id = _extract_employer_id(company)

    locations = [
        loc
        for loc in (raw_offer.get("location_requirements") or [])
        if isinstance(loc, dict) and not loc.get("exclude", False)
    ]
    cities = [str(loc.get("city") or "").strip() for loc in locations if loc.get("city")]
    formats = [
        str(loc.get("format") or "").strip().lower() for loc in locations if loc.get("format")
    ]

    is_remote = "remote" in formats
    if is_remote:
        schedule_type: str | None = "remote"
    elif formats:
        schedule_type = formats[0]
    else:
        schedule_type = None

    sal_hidden = bool(raw_offer.get("salary_hidden"))
    sal_from = None if sal_hidden else raw_offer.get("salary_display_from")
    sal_to = None if sal_hidden else raw_offer.get("salary_display_to")
    has_salary = sal_from is not None or sal_to is not None

    sal_currency = raw_offer.get("salary_currency") if has_salary else None
    taxes = str(raw_offer.get("salary_taxes") or "").strip().lower()
    sal_is_gross: bool | None = (taxes == "gross") if has_salary and taxes else None

    skills = [
        str(s.get("name")).strip()
        for s in (raw_offer.get("skills_objects") or [])
        if isinstance(s, dict) and s.get("name")
    ]

    description_raw = (
        str(raw_offer.get("description") or "").strip()
        or str(raw_offer.get("description_html") or "").strip()
        or str(raw_offer.get("offer_description") or "").strip()
    )
    seniority = raw_offer.get("seniority")
    raw_seniorities = raw_offer.get("seniorities")
    if not seniority and isinstance(raw_seniorities, list) and raw_seniorities:
        seniority = raw_seniorities[0]

    published_at = raw_offer.get("published_at") or logical_date

    return {
        "record_source": "getmatch",
        "source_vacancy_id": offer_id,
        "url": full_url,
        "title": str(raw_offer.get("position") or "").strip(),
        "employer_id": employer_id,
        "employer_name": employer_name,
        "employer_inn": None,
        "employer_accredited_it": None,
        "location_name": ", ".join(dict.fromkeys(cities)) if cities else None,
        "is_remote_declared": is_remote,
        "employment_type": "full_time",
        "schedule_type": schedule_type,
        "qualification_declared": str(seniority).strip() if seniority else None,
        "education_required": None,
        "salary_from": float(sal_from) if sal_from is not None else None,
        "salary_to": float(sal_to) if sal_to is not None else None,
        "salary_currency": sal_currency,
        "salary_is_gross": sal_is_gross,
        "skills_raw": skills,
        "description_raw": description_raw,
        "published_at": published_at,
        "is_archived": not bool(raw_offer.get("is_active", True)),
        "logical_date": logical_date,
    }


def fetch_getmatch_vacancies(
    queries: tuple[str, ...],
    logical_date: str,
    max_per_query: int = 50,
    max_offers: int | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Scan GetMatch offers, filter Data/DWH/Analytics roles, and enrich via detail JSON."""
    limit_offers = max_offers if max_offers is not None else max(max_per_query * 2, 10)
    collected: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    headers = {
        "User-Agent": settings.user_agent,
        "Accept": "application/json",
    }

    page_size = 100
    max_pages = 10

    with httpx.Client(headers=headers, timeout=settings.http_timeout_sec) as client:
        matched_stubs: list[dict[str, Any]] = []

        for page_idx in range(max_pages):
            offset = page_idx * page_size
            payload = _fetch_offers_page(client, limit=page_size, offset=offset)
            offers = payload.get("offers") or []
            if not offers:
                break

            for offer in offers:
                if _matches_queries(offer, queries=queries):
                    matched_stubs.append(offer)
                    if len(matched_stubs) >= limit_offers:
                        break

            if len(matched_stubs) >= limit_offers or len(offers) < page_size:
                break

        for stub in matched_stubs:
            offer_id = str(stub.get("id") or "")
            if not offer_id or offer_id in collected:
                continue

            raw_full = stub
            try:
                time.sleep(min(settings.habr_request_delay_sec, 0.2))
                raw_full = _fetch_offer_detail(client, offer_id=offer_id)
            except httpx.HTTPError:
                raw_full = stub

            mapped = normalize_getmatch_offer(raw_full, logical_date=logical_date)
            collected[offer_id] = (mapped, raw_full)

    return list(collected.values())
