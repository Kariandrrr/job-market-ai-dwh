from __future__ import annotations

import argparse
import io
import time
from datetime import date
from pathlib import Path
from typing import Any

import boto3
import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError
from pydantic import ValidationError

from job_dwh.config import Settings, settings
from job_dwh.contracts.vacancy_ai import AI_ENRICHMENT_ARROW_SCHEMA, VacancyAIEnrichment
from job_dwh.enrichment.fallback_extractor import (
    compute_hash_embedding,
    cosine_similarity,
    extract_attributes_rule_based,
)
from job_dwh.enrichment.gigachat_client import GigaChatClient
from job_dwh.quarantine.writer import QuarantineBuffer

CACHE_OBJECT_KEY = "silver_ai/enrichment_cache/part-000.parquet"


def _s3_client(cfg: Settings):
    return boto3.client(
        "s3",
        endpoint_url=cfg.s3_endpoint_url,
        region_name=cfg.s3_region,
        aws_access_key_id=cfg.s3_access_key,
        aws_secret_access_key=cfg.s3_secret_key,
    )


def _list_bronze_parquet_keys(logical_date: str | None, cfg: Settings) -> list[str]:
    """List Bronze Parquet keys for a single `dt` or across all accumulated dates."""
    prefix = f"bronze/vacancies/dt={logical_date}/" if logical_date else "bronze/vacancies/"

    if cfg.storage_backend == "local":
        base = cfg.local_data_dir / prefix
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(cfg.local_data_dir)).replace("\\", "/")
            for p in base.rglob("*.parquet")
        )

    s3 = _s3_client(cfg)
    paginator = s3.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=cfg.s3_bucket, Prefix=prefix):
        for obj in page.get("Contents") or []:
            key = str(obj["Key"])
            if key.endswith(".parquet"):
                keys.append(key)
    return sorted(keys)


def _read_parquet_rows(key: str, cfg: Settings) -> list[dict[str, Any]]:
    clean_key = key.lstrip("/")
    if cfg.storage_backend == "local":
        path: Path = cfg.local_data_dir / clean_key
        if not path.exists():
            return []
        return pq.read_table(path).to_pylist()

    s3 = _s3_client(cfg)
    try:
        body = s3.get_object(Bucket=cfg.s3_bucket, Key=clean_key)["Body"].read()
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"NoSuchKey", "404", "NotFound"}:
            return []
        raise
    return pq.read_table(io.BytesIO(body)).to_pylist()


def _write_bytes(key: str, payload: bytes, content_type: str, cfg: Settings) -> str:
    clean_key = key.lstrip("/")
    if cfg.storage_backend == "local":
        target = cfg.local_data_dir / clean_key
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return str(target)

    s3 = _s3_client(cfg)
    s3.put_object(
        Bucket=cfg.s3_bucket,
        Key=clean_key,
        Body=payload,
        ContentType=content_type,
    )
    return f"s3://{cfg.s3_bucket}/{clean_key}"


def _write_enrichment_cache(rows: list[dict[str, Any]], cfg: Settings) -> str:
    table = pa.Table.from_pylist(rows, schema=AI_ENRICHMENT_ARROW_SCHEMA)
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return _write_bytes(
        CACHE_OBJECT_KEY,
        buf.getvalue(),
        content_type="application/vnd.apache.parquet",
        cfg=cfg,
    )


def _compose_embedding_text(row: dict[str, Any], canonical_skills: list[str]) -> str:
    """Build weighted semantic text combining role title, canonical stack, and description."""
    title = str(row.get("title") or "").strip()
    skills = " ".join(canonical_skills or [str(s) for s in (row.get("skills_raw") or [])])
    clean_desc = str(row.get("description_clean") or "").strip()[:1200]
    # Repeat title and skills so primary stack carries strong geometric weight
    return f"{title}. {title}. Skills: {skills}. {skills}. {clean_desc}"


def run_ai_enrichment(
    logical_date: str | None = None,
    all_dates: bool = False,
    max_new: int | None = None,
    cfg: Settings = settings,
    giga_client: GigaChatClient | None = None,
) -> dict[str, Any]:
    """Incrementally enrich unseen `description_hash` records into Silver AI cache."""
    target_dt = None if all_dates else (logical_date or date.today().isoformat())
    audit_dt = logical_date or date.today().isoformat()

    bronze_keys = _list_bronze_parquet_keys(logical_date=target_dt, cfg=cfg)
    if not bronze_keys:
        scope = "all dates" if all_dates else f"dt={target_dt}"
        raise FileNotFoundError(f"No Bronze Parquet partitions found for {scope}.")

    # 1. Deduplicate incoming Bronze rows by content-addressable `description_hash`
    unique_by_hash: dict[str, dict[str, Any]] = {}
    total_bronze_rows = 0
    for key in bronze_keys:
        for row in _read_parquet_rows(key, cfg=cfg):
            total_bronze_rows += 1
            desc_hash = str(row.get("description_hash") or "").strip()
            if len(desc_hash) == 64 and desc_hash not in unique_by_hash:
                unique_by_hash[desc_hash] = row

    # 2. Load existing enrichment cache
    cached_rows = _read_parquet_rows(CACHE_OBJECT_KEY, cfg=cfg)
    cache_by_hash: dict[str, dict[str, Any]] = {
        str(r["description_hash"]): r for r in cached_rows if r.get("description_hash")
    }

    cache_hits = sum(1 for h in unique_by_hash if h in cache_by_hash)
    missing_hashes = [h for h in unique_by_hash if h not in cache_by_hash]
    if max_new is not None and max_new >= 0:
        missing_hashes = missing_hashes[:max_new]

    hit_ratio = (cache_hits / len(unique_by_hash) * 100.0) if unique_by_hash else 100.0
    print(
        f"[AI Enrichment] Bronze rows={total_bronze_rows}, unique texts={len(unique_by_hash)}, "
        f"cache_hits={cache_hits} ({hit_ratio:.1f}% saved!), to_enrich={len(missing_hashes)}"
    )

    quarantine = QuarantineBuffer(
        stage="llm",
        logical_date=audit_dt,
        warn_rate=cfg.quarantine_warn_rate,
        fail_rate=cfg.quarantine_fail_rate,
    )

    client = giga_client
    if client is None and (cfg.ai_provider == "gigachat" or cfg.embedding_provider == "gigachat"):
        client = GigaChatClient(cfg=cfg)

    newly_enriched = 0
    embedding_fallback_warned = False

    for idx, desc_hash in enumerate(missing_hashes):
        src_row = unique_by_hash[desc_hash]
        rec_source = str(src_row.get("record_source") or "unknown")
        vac_id = str(src_row.get("source_vacancy_id") or "") or None
        raw_llm_output: dict[str, Any] | str = {}

        try:
            if cfg.ai_provider == "gigachat":
                assert client is not None
                if idx > 0 and cfg.ai_request_delay_sec > 0:
                    time.sleep(cfg.ai_request_delay_sec)
                attrs = client.extract_vacancy_json(src_row)
                ai_prov_label = f"gigachat:{cfg.gigachat_chat_model}"
            else:
                attrs = extract_attributes_rule_based(src_row)
                ai_prov_label = "rule_based:v1"

            raw_llm_output = attrs
            canonical_skills = [
                str(s).strip() for s in (attrs.get("tech_stack_canonical") or []) if str(s).strip()
            ]
            emb_input = _compose_embedding_text(src_row, canonical_skills=canonical_skills)

            if cfg.embedding_provider == "gigachat":
                assert client is not None
                try:
                    vector = client.embed_text(emb_input)
                    emb_prov_label = f"gigachat:{cfg.gigachat_embedding_model}"
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 402:
                        if not embedding_fallback_warned:
                            print(
                                "  ⚠ GigaChat /embeddings returned HTTP 402 (paid quota required); "
                                "falling back to deterministic 1024d feature-hashing vector."
                            )
                            embedding_fallback_warned = True
                        vector = compute_hash_embedding(emb_input)
                        emb_prov_label = "hash:1024d"
                    else:
                        raise
            else:
                vector = compute_hash_embedding(emb_input)
                emb_prov_label = "hash:1024d"

            validated = VacancyAIEnrichment.model_validate(
                {
                    **attrs,
                    "description_hash": desc_hash,
                    "ai_provider": ai_prov_label,
                    "embedding_provider": emb_prov_label,
                    "embedding": vector,
                }
            )
            cache_by_hash[desc_hash] = validated.model_dump()
            quarantine.mark_valid()
            newly_enriched += 1
        except (ValidationError, ValueError, TypeError, KeyError, httpx.HTTPError) as exc:
            quarantine.add_rejected(
                record_source=rec_source,
                raw_payload=raw_llm_output or {"description_hash": desc_hash},
                error=exc,
                source_vacancy_id=vac_id,
            )

    quarantine_uri: str | None = None
    if quarantine.rejected_count > 0:
        q_key = f"quarantine/stage=llm/dt={audit_dt}/bad_records.jsonl"
        quarantine_uri = _write_bytes(
            q_key, quarantine.to_jsonl_bytes(), content_type="application/x-ndjson", cfg=cfg
        )
        print(
            f"  ! Quarantined {quarantine.rejected_count} invalid LLM output(s) "
            f"({quarantine.error_rate:.1%}) -> {quarantine_uri}"
        )

    quarantine.check_circuit_breaker()

    cache_uri: str | None = None
    if cache_by_hash:
        merged_rows = list(cache_by_hash.values())
        cache_uri = _write_enrichment_cache(merged_rows, cfg=cfg)
        print(
            f"  ✓ Enrichment cache updated: total_cached={len(merged_rows)} "
            f"(+{newly_enriched} new) -> {cache_uri}"
        )

    return {
        "bronze_rows_scanned": total_bronze_rows,
        "unique_hashes_seen": len(unique_by_hash),
        "cache_hits": cache_hits,
        "newly_enriched": newly_enriched,
        "quarantined_llm": quarantine.rejected_count,
        "total_cached": len(cache_by_hash),
        "cache_path": cache_uri,
        "quarantine_path": quarantine_uri,
    }


def search_similar_vacancies(
    query_text: str,
    top_k: int = 5,
    spo_only: bool = False,
    cfg: Settings = settings,
) -> list[dict[str, Any]]:
    """Rank cached vacancies by cosine similarity to a natural-language query or resume"""
    cached_rows = _read_parquet_rows(CACHE_OBJECT_KEY, cfg=cfg)
    if not cached_rows:
        return []

    if cfg.embedding_provider == "gigachat":
        try:
            q_vec = GigaChatClient(cfg=cfg).embed_text(query_text)
        except httpx.HTTPError:
            q_vec = compute_hash_embedding(query_text)
    else:
        q_vec = compute_hash_embedding(query_text)

    scored: list[dict[str, Any]] = []
    for row in cached_rows:
        if spo_only and row.get("higher_education_required"):
            continue
        score = cosine_similarity(q_vec, list(row["embedding"]))
        scored.append(
            {
                "similarity": score,
                "role_family": row["role_family"],
                "grade_ai": row["grade_ai"],
                "work_format_ai": row["work_format_ai"],
                "higher_education_required": row["higher_education_required"],
                "tech_stack_canonical": row["tech_stack_canonical"],
                "summary_short": row["summary_short"],
                "description_hash": row["description_hash"],
            }
        )

    scored.sort(key=lambda item: item["similarity"], reverse=True)
    return scored[:top_k]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3: Incremental AI vacancy enrichment and semantic matching"
    )
    parser.add_argument("--dt", default=None, help="Bronze logical date YYYY-MM-DD")
    parser.add_argument(
        "--all-dates",
        action="store_true",
        help="Scan all accumulated Bronze dates dt=* in storage",
    )
    parser.add_argument(
        "--max-new",
        type=int,
        default=None,
        help="Optional cap on newly enriched vacancies in one run (for API budget testing)",
    )
    parser.add_argument(
        "--match-query",
        default=None,
        help="Optional query/resume text to print top-5 semantically closest vacancies",
    )
    parser.add_argument(
        "--spo-only",
        action="store_true",
        help="When used with --match-query, filter out roles requiring a university degree",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_ai_enrichment(
        logical_date=args.dt,
        all_dates=args.all_dates,
        max_new=args.max_new,
    )
    if args.match_query:
        matches = search_similar_vacancies(
            query_text=args.match_query,
            top_k=5,
            spo_only=args.spo_only,
        )
        print(f"\nTop-{len(matches)} semantic matches for: {args.match_query!r}")
        for rank, item in enumerate(matches, start=1):
            edu_tag = "University req." if item["higher_education_required"] else "SPO-friendly"
            role_str = f"{item['grade_ai'].upper()} {item['role_family']}"
            print(
                f"  {rank}. [sim={item['similarity']:.3f}] "
                f"{role_str} ({item['work_format_ai']}, {edu_tag})\n"
                f"     Stack: {', '.join(item['tech_stack_canonical'][:8])}\n"
                f"     {item['summary_short']}"
            )
