"""Minimal pure-HTTP client for Sber GigaChat REST API (`chat/completions` + `embeddings`).

Zero neural-network SDK bloat: treats GigaChat strictly as an external REST microservice
over `httpx`, exchanging an OAuth2 token valid for 30 minutes and enforcing strict JSON.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from job_dwh.config import Settings, settings

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

SYSTEM_EXTRACTION_PROMPT = (
    "You are a strict JSON extraction service for an analytical IT Job DWH.\n"
    "Return ONLY a single valid JSON object (no markdown, no comments) with these exact keys:\n"
    "{\n"
    '  "role_family": "data_engineer",\n'
    '  "grade_ai": "middle",\n'
    '  "work_format_ai": "remote",\n'
    '  "min_experience_years": 2,\n'
    '  "higher_education_required": false,\n'
    '  "tech_stack_canonical": ["SQL", "Python", "PySpark"],\n'
    '  "summary_short": "Разработка ETL-пайплайнов и витрин данных в корпоративном DWH."\n'
    "}\n"
    "Allowed enum values (choose ONE string per field, never join with '|'):\n"
    "- role_family: data_engineer, dwh_developer, analytics_engineer, bi_developer, "
    "data_analyst, ml_engineer, other (use 'other' for Backend, DevOps, QA, DBA, etc.)\n"
    "- grade_ai: intern, junior, middle, senior, lead, unknown\n"
    "- work_format_ai: remote, hybrid, office, unknown\n"
    "- min_experience_years: integer 0..15 or null\n"
    "- higher_education_required: true ONLY if university degree is strictly mandatory, else false"
)


def _is_retryable_http(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


def parse_llm_json_object(raw_content: str) -> dict[str, Any]:
    """Extract and parse a JSON dictionary from raw LLM text"""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = _JSON_BLOCK_RE.search(raw_content)
    if not match:
        raise ValueError(f"LLM response did not contain a JSON object: {raw_content[:200]!r}")

    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON obejct, got {type(parsed).__name__}")
    return parsed


class GigaChatClient:
    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self._access_token: str = ""
        self._expires_at_sec: float = 0.0

    def _clean_basic_credentials(self) -> str:
        creds = self.cfg.gigachat_credentials.strip()
        if creds.lower().startswith("basic "):
            creds = creds[6:].strip()
        return creds

    @retry(
        retry=retry_if_exception(_is_retryable_http),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _ensure_token(self, client: httpx.Client) -> str:
        now = time.time()
        if self._access_token and now < (self._expires_at_sec - 60):
            return self._access_token

        resp = client.post(
            self.cfg.gigachat_oauth_url,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
                "RqUID": str(uuid.uuid4()),
                "Authorization": f"Basic {self._clean_basic_credentials()}",
            },
            data={"scope": self.cfg.gigachat_scope},
        )

        resp.raise_for_status()
        payload = resp.json()
        self._access_token = str(payload["access_token"])
        expires_raw = float(payload.get("expires_at", (now + 1700) * 1000))
        self._expires_at_sec = expires_raw / 1000.0 if expires_raw > 1e11 else expires_raw
        return self._access_token

    @retry(
        retry=retry_if_exception(_is_retryable_http),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def extract_vacancy_json(self, row: dict[str, Any]) -> dict[str, Any]:
        title = str(row.get("title") or "")
        skills = ", ".join(str(s) for s in (row.get("skills_raw") or []))
        qual = str(row.get("qualification_declared") or "")
        edu = str(row.get("education_required" or ""))
        desc = str(row.get("description_clean") or "")[:3500]

        user_prompt = (
            f"Title: {title}\n"
            f"Declared skills: {skills}\n"
            f"Declared qualification: {qual}\n"
            f"Declared education: {edu}\n"
            f"Description:\n{desc}"
        )

        with httpx.Client(
            timeout=self.cfg.http_timeout_sec, verify=self.cfg.gigachat_verify_ssl
        ) as client:
            token = self._ensure_token(client)
            resp = client.post(
                f"{self.cfg.gigachat_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "User-Agent": self.cfg.user_agent,
                },
                json={
                    "model": self.cfg.gigachat_chat_model,
                    "temperature": 0.0,
                    "max_tokens": 450,
                    "messages": [
                        {"role": "system", "content": SYSTEM_EXTRACTION_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return parse_llm_json_object(str(content))

    @retry(
        retry=retry_if_exception(_is_retryable_http),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def embed_text(self, text: str) -> list[float]:
        """Request a 1024-dimensional embedding vector via GigaChat `/embeddings` endpoint."""
        with httpx.Client(
            timeout=self.cfg.http_timeout_sec,
            verify=self.cfg.gigachat_verify_ssl,
        ) as client:
            token = self._ensure_token(client)
            resp = client.post(
                f"{self.cfg.gigachat_base_url.rstrip('/')}/embeddings",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "User-Agent": self.cfg.user_agent,
                },
                json={
                    "model": self.cfg.gigachat_embedding_model,
                    "input": [text[:1500]],
                },
            )
            resp.raise_for_status()
            vector = resp.json()["data"][0]["embedding"]
            return [float(x) for x in vector]
