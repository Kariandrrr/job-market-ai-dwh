import re
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from job_dwh.config import settings

TRUDVSEM_URLS: tuple[str, ...] = (
    "https://opendata.trudvsem.ru/api/v1/vacancies",
    "http://opendata.trudvsem.ru/api/v1/vacancies",
)
_SKILL_SPLIT_RE = re.compile(r"[,;•\n]+")


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@retry(
    retry=retry_if_exception(_is_retryable_error),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    stop=stop_after_attempt(2),
    reraise=True,
)
def _get_json(client: httpx.Client, params: dict[str, Any]) -> dict[str, Any]:
    last_exc: Exception | None = None
    for url in TRUDVSEM_URLS:
        try:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _normalize_trudvsem_item(raw_vac: dict[str, Any], logical_date: str) -> dict[str, Any]:
    """Map an item from Работа России Open Data API to the Bronze contract dict."""
    company = raw_vac.get("company") or {}
    region = raw_vac.get("region") or {}
    requirement_obj = raw_vac.get("requirement") or {}

    duty = raw_vac.get("duty") or ""
    requirements_txt = raw_vac.get("requirements") or ""
    category = (raw_vac.get("category") or {}).get("specialisation") or ""
    parts = (duty, requirements_txt, category)
    full_description = "\n".join(part for part in parts if part).strip()

    employment = raw_vac.get("employment") or ""
    schedule = raw_vac.get("schedule") or ""
    is_remote = "дистанцион" in employment.lower() or "удален" in schedule.lower()

    salary_min = raw_vac.get("salary_min")
    salary_max = raw_vac.get("salary_max")
    # In trudvsem, 0 means "not specified"
    sal_from = float(salary_min) if salary_min and float(salary_min) > 0 else None
    sal_to = float(salary_max) if salary_max and float(salary_max) > 0 else None

    # Extract short tech tokens if listed in qualification/requirements
    skills: list[str] = []
    if category:
        tokens = (s.strip() for s in _SKILL_SPLIT_RE.split(category))
        skills.extend(tok for tok in tokens if 1 < len(tok) <= 40)

    published = raw_vac.get("date_modify") or raw_vac.get("creation-date") or logical_date

    return {
        "record_source": "trudvsem",
        "source_vacancy_id": str(raw_vac.get("id") or ""),
        "url": raw_vac.get("vac_url") or "",
        "title": raw_vac.get("job-name") or "",
        "employer_id": str(company.get("companycode") or company.get("inn") or "unknown"),
        "employer_name": company.get("name") or "",
        "employer_inn": company.get("inn"),
        "employer_accredited_it": None,
        "location_name": region.get("name"),
        "is_remote_declared": is_remote,
        "employment_type": employment or None,
        "schedule_type": schedule or None,
        "qualification_declared": raw_vac.get("qualification"),
        "education_required": requirement_obj.get("education"),
        "salary_from": sal_from,
        "salary_to": sal_to,
        "salary_currency": "RUB" if (sal_from is not None or sal_to is not None) else None,
        "salary_is_gross": True if (sal_from is not None or sal_to is not None) else None,
        "skills_raw": skills,
        "description_raw": full_description,
        "published_at": published,
        "is_archived": False,
        "logical_date": logical_date,
    }


def fetch_trudvsem_vacancies(
    queries: tuple[str, ...],
    logical_date: str,
    max_per_query: int = 100,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Fetch vacancies from Работа России Open API.

    Returns pairs of (mapped_contract_dict, original_raw_dict) so rejected records
    preserve the untouched source payload in Quarantine.
    """
    collected: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    headers = {"User-Agent": settings.user_agent, "Accept": "application/json"}

    with httpx.Client(
        headers=headers,
        timeout=settings.http_timeout_sec,
        trust_env=False,
    ) as client:
        for query in queries:
            offset = 0
            fetched_for_query = 0
            page_limit = min(100, max_per_query)

            while fetched_for_query < max_per_query:
                data = _get_json(
                    client,
                    {"text": query, "offset": offset, "limit": page_limit},
                )
                vacancies = ((data.get("results") or {}).get("vacancies")) or []
                if not vacancies:
                    break

                for wrapper in vacancies:
                    raw_vac = wrapper.get("vacancy") or wrapper
                    vac_id = str(raw_vac.get("id") or "")
                    if vac_id and vac_id not in collected:
                        mapped = _normalize_trudvsem_item(raw_vac, logical_date=logical_date)
                        collected[vac_id] = (mapped, raw_vac)

                fetched_for_query += len(vacancies)
                if len(vacancies) < page_limit:
                    break
                offset += 1

    return list(collected.values())
