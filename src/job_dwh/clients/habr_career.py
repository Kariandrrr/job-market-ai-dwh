import json
import re
import time
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from tenacity.asyncio import retry_if_exception

from job_dwh.config import settings

HABR_API_URL = "https://career.habr.com/api/frontend/vacancies"
HABR_BASE_URL = "https://career.habr.com"
_JSON_LD_RE = re.compile(
    r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@retry(
    retry=retry_if_exception(_is_retryable_error),
    wait=wait_exponential(multiplier=1, min=1, max=15),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_list_page(client: httpx.Client, query: str, page: int, per_page: int) -> dict[str, Any]:
    resp = client.get(
        HABR_API_URL,
        params={"q": query, "page": page, "per_page": per_page},
        headers={"Accept": "application/json"},
    )
    resp.raise_for_status()
    return resp.json()


@retry(
    retry=_is_retryable_error,
    wait=wait_exponential(multiplier=1, min=1, max=15),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _fetch_job_posting_description(client: httpx.Client, href: str) -> str:
    resp = client.get(
        f"{HABR_BASE_URL}{href}",
        headers={"Accept": "text/html,application/xhtml+xml"},
    )
    if resp.status_code == 404:
        return ""
    resp.raise_for_status()
    for match in _JSON_LD_RE.findall(resp.text):
        try:
            ld = json.loads(match.strip())
            if isinstance(ld, dict) and ld.get("@type") == "JobPosting":
                return str(ld.get("description") or "")
        except json.JSONDecodeError:
            continue
    return ""


def _normalize_habr_item(
    item: dict[str, Any],
    full_description: str,
    logical_date: str,
) -> dict[str, Any]:
    company = item.get("company") or {}
    salary = item.get("salary") or {}
    pub_date = (item.get("publishedDate") or {}).get("date") or logical_date
    locations = [loc.get("title") for loc in (item.get("locations") or []) if loc.get("title")]
    skills = [sk.get("title") for sk in (item.get("skills") or []) if sk.get("title")]
    divisions = [dv.get("title") for dv in (item.get("divisions") or []) if dv.get("title")]

    qualification_obj = item.get("salaryQualification") or item.get("qualification")
    qualification = (
        qualification_obj.get("title")
        if isinstance(qualification_obj, dict)
        else (str(qualification_obj) if qualification_obj else None)
    )

    fallback_desc = " | ".join(
        part
        for part in (
            item.get("title") or "",
            company.get("title") or "",
            ", ".join(divisions),
            ", ".join(skills),
        )
        if part
    )
    description_raw = full_description or fallback_desc

    href = item.get("href") or f"/vacancies/{item.get('id')}"
    sal_from = float(salary["from"]) if salary.get("from") is not None else None
    sal_to = float(salary["to"]) if salary.get("to") is not None else None

    return {
        "record_source": "habr_career",
        "source_vacancy_id": str(item.get("id") or ""),
        "url": f"{HABR_BASE_URL}{href}",
        "title": item.get("title") or "",
        "employer_id": str(company.get("id") or company.get("alias_name") or "unknown"),
        "employer_name": company.get("title") or "",
        "employer_inn": None,
        "employer_accredited_it": company.get("accredited"),
        "location_name": ", ".join(locations) if locations else None,
        "is_remote_declared": bool(item.get("remoteWork")),
        "employment_type": item.get("employment"),
        "schedule_type": "remote" if item.get("remoteWork") else "office_or_hybrid",
        "qualification_declared": qualification,
        "education_required": None,
        "salary_from": sal_from,
        "salary_to": sal_to,
        "salary_currency": salary.get("currency"),
        "salary_is_gross": None,
        "skills_raw": skills,
        "description_raw": description_raw,
        "published_at": pub_date,
        "is_archived": bool(item.get("archived")),
        "logical_date": logical_date,
    }


def fetch_habr_vacancies(
    queries: tuple[str, ...],
    logical_date: str,
    max_per_query: int = 25,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Fetch IT vacancies from Habr Career (structured JSON + JobPosting JSON-LD)."""
    raw_items: dict[str, dict[str, Any]] = {}
    headers = {"User-Agent": settings.user_agent}

    with httpx.Client(
        headers=headers,
        timeout=settings.http_timeout_sec,
        follow_redirects=True,
    ) as client:
        for query in queries:
            page = 1
            fetched = 0
            per_page = min(25, max_per_query)

            while fetched < max_per_query:
                payload = _fetch_list_page(client, query=query, page=page, per_page=per_page)
                items = payload.get("list") or []
                if not items:
                    break

                for item in items:
                    vac_id = str(item.get("id") or "")
                    if vac_id and vac_id not in raw_items:
                        raw_items[vac_id] = item
                    fetched += 1
                    if fetched >= max_per_query:
                        break

                total_pages = int(((payload.get("meta") or {}).get("totalPages")) or 1)
                if page >= total_pages:
                    break
                page += 1

        results: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for vac_id, item in raw_items.items():
            href = item.get("href") or f"/vacancies/{vac_id}"
            description = _fetch_job_posting_description(client, href)
            if settings.habr_request_delay_sec > 0:
                time.sleep(settings.habr_request_delay_sec)

            enriched_raw = {**item, "_job_posting_description": description}
            mapped = _normalize_habr_item(
                item,
                full_description=description,
                logical_date=logical_date,
            )
            results.append((mapped, enriched_raw))

    return results
