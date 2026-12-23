"""Deterministic offline attribute extractor and 1024d feature-hashing vectorizer.

Why this module matters for Data Engineering & project defense:
1. Allows `pytest`, CI, and offline laptop runs to execute the full Stage 3 -> Stage 5
   pipeline with `0` API keys and `0 MB` of heavy deep-learning dependencies.
2. Uses transparent, textbook math (signed feature hashing + L2 unit normalization +
   dot-product cosine similarity) that can be explained on a whiteboard in 60 seconds.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from job_dwh.contracts.vacancy_ai import EMBEDDING_DIM, l2_normalize

_TOKEN_RE = re.compile(r"[a-zа-яё0-9+#]{2,}", re.IGNORECASE)
_EXP_YEARS_RE = re.compile(
    r"(?:от\s*|не\s+менее\s*|минимум\s*|experience\s*:?\s*)(\d{1,2})\s*(?:[-\u2013]\s*\d{1,2}\s*)?"
    r"(?:лет|года|год|years|\+)",
    re.IGNORECASE,
)

# Canonical skill dictionary: `(compiled_pattern, canonical_label)`
_CANONICAL_SKILLS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsql\b", re.I), "SQL"),
    (re.compile(r"\bpython\b", re.I), "Python"),
    (re.compile(r"\b(?:pyspark|apache\s+spark|\bspark\b)", re.I), "PySpark"),
    (re.compile(r"\b(?:apache\s+iceberg|\biceberg\b)", re.I), "Apache Iceberg"),
    (re.compile(r"\b(?:apache\s+airflow|\bairflow\b)", re.I), "Apache Airflow"),
    (re.compile(r"\bdbt\b", re.I), "dbt"),
    (re.compile(r"\bclickhouse\b", re.I), "ClickHouse"),
    (re.compile(r"\bgreenplum\b|\barenadata\b", re.I), "Greenplum"),
    (re.compile(r"\b(?:postgresql|postgres)\b", re.I), "PostgreSQL"),
    (re.compile(r"\bpgvector\b", re.I), "pgvector"),
    (re.compile(r"\bdata\s+vault\b", re.I), "Data Vault"),
    (re.compile(r"\b(?:s3|minio|object\s+storage)\b", re.I), "S3"),
    (re.compile(r"\b(?:apache\s+kafka|\bkafka\b)", re.I), "Apache Kafka"),
    (re.compile(r"\bdocker\b", re.I), "Docker"),
    (re.compile(r"\b(?:kubernetes|k8s)\b", re.I), "Kubernetes"),
    (re.compile(r"\b(?:apache\s+superset|\bsuperset\b)", re.I), "Apache Superset"),
    (re.compile(r"\bdatalens\b", re.I), "Yandex DataLens"),
    (re.compile(r"\bpower\s*bi\b", re.I), "Power BI"),
    (re.compile(r"\btableau\b", re.I), "Tableau"),
    (re.compile(r"\b(?:apache\s+hadoop|\bhadoop\b|\bhdfs\b)", re.I), "Hadoop"),
    (re.compile(r"\btrino\b|\bpresto\b", re.I), "Trino"),
    (re.compile(r"\bgit\b|\bgitlab\b|\bgithub\b", re.I), "Git"),
    (re.compile(r"\blinux\b|\bbash\b", re.I), "Linux"),
)


def compute_hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Map text tokens and bigrams into a fixed `dim`-dimensional unit vector"""

    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    if not tokens:
        vec = [0.0] * dim
        vec[0] = 1.0
        return vec

    features = list(tokens)
    features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

    vec = [0.0] * dim
    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    return l2_normalize(vec)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    return round(sum(a * b for a, b in zip(vec_a, vec_b, strict=True)), 4)


def _infer_role_family(title: str, clean_desc: str) -> str:
    low_title = title.lower()
    if any(k in low_title for k in ("analytics engineer", "аналитик-разработчик")):
        return "analytics_engineer"
    if any(k in low_title for k in ("dwh", "хранилищ")):
        return "dwh_developer"
    if any(k in low_title for k in ("data engineer", "инженер данных", "дата-инженер", "etl")):
        return "data_engineer"
    if any(k in low_title for k in ("bi ", "bi-", "power bi", "superset", "datalens", "tableau")):
        return "bi_developer"
    if any(k in low_title for k in ("ml", "machine learning", "data scientist", "ds")):
        return "ml_engineer"
    analyst_terms = (
        "data analyst",
        "аналитик данных",
        "продуктовый аналитик",
        "product analyst",
    )
    if any(k in low_title for k in analyst_terms):
        return "data_analyst"
    if "хранилищ" in clean_desc.lower() or "etl" in clean_desc.lower():
        return "data_engineer"
    return "other"


def _infer_grade(title: str, declared_qual: str | None) -> str:
    combined = f"{declared_qual or ''} {title}".lower()
    if re.search(r"(intern|стаж[её]р|trainee)", combined):
        return "intern"
    if re.search(r"(lead|тимлид|team\s*lead|руководител|head|principal)", combined):
        return "lead"
    if re.search(r"(senior|сеньор|старший|ведущий|главный)", combined):
        return "senior"
    if re.search(r"(middle|мидл|средний)", combined):
        return "middle"
    if re.search(r"(junior|джун|младший)", combined):
        return "junior"
    return "unknown"


def _infer_work_format(is_remote_declared: bool, schedule_type: str | None, clean_desc: str) -> str:
    sched = (schedule_type or "").lower()
    low_desc = clean_desc.lower()
    if is_remote_declared or "remote" in sched or "удален" in low_desc or "дистанцион" in low_desc:
        if "гибрид" in low_desc or "hybrid" in sched:
            return "hybrid"
        return "remote"
    if "hybrid" in sched or "гибрид" in low_desc:
        return "hybrid"
    if "office" in sched or "офис" in low_desc:
        return "office"
    return "unknown"


def _infer_experience_years(clean_desc: str) -> int | None:
    low = clean_desc.lower()
    if "без опыта" in low or "no experience" in low:
        return 0
    match = _EXP_YEARS_RE.search(low)
    if match:
        years = int(match.group(1))
        return years if 0 <= years <= 15 else None
    return None


def _infer_higher_edu(education_required: str | None, clean_desc: str) -> bool:
    edu = (education_required or "").lower()
    low_desc = clean_desc.lower()
    if "среднее профессиональное" in edu or "не имеет значения" in edu:
        return False
    if "высшее" in edu:
        return True
    uni_pat = r"высшее\s+(?:техническое\s+|профильное\s+|математическое\s+)?образование"
    return bool(re.search(uni_pat, low_desc))


def extract_attributes_rule_based(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministically extract structured vacancy attributes without external API calls"""
    title = str(row.get("title") or "").strip()
    clean_desc = str(row.get("description_clean") or "").strip()
    raw_skills = [str(s) for s in (row.get("skills_raw") or []) if s]

    corpus = f"{title} {' '.join(raw_skills)} {clean_desc}"
    skills_found: list[str] = []
    for pattern, canonical in _CANONICAL_SKILLS:
        if pattern.search(corpus):
            skills_found.append(canonical)

    for raw_s in raw_skills:
        if len(skills_found) >= 15:
            break
        if raw_s.lower() not in {x.lower() for x in skills_found}:
            skills_found.append(raw_s)

    first_sentence = clean_desc.split(".")[0].strip()
    summary = f"{title}: {first_sentence}" if first_sentence else title
    if len(summary) < 12:
        summary = f"{title} - data & analytics vacancy"
    summary = summary[:300]

    return {
        "role_family": _infer_role_family(title=title, clean_desc=clean_desc),
        "grade_ai": _infer_grade(title=title, declared_qual=row.get("qualification_declared")),
        "work_format_ai": _infer_work_format(
            is_remote_declared=bool(row.get("is_remote_declared")),
            schedule_type=row.get("schedule_type"),
            clean_desc=clean_desc,
        ),
        "min_experience_years": _infer_experience_years(clean_desc=clean_desc),
        "higher_education_required": _infer_higher_edu(
            education_required=row.get("education_required"), clean_desc=clean_desc
        ),
        "tech_stack_canonical": skills_found[:15],
        "summary_short": summary,
    }
