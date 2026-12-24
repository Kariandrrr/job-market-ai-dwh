# job-market-ai-dwh

Multi-source IT Job Market Lakehouse & Analytical DWH (`Data Vault 2.0`, `Apache Iceberg v2`, `dbt`,
`PostgreSQL + pgvector`, `Apache Airflow 3`).

## Why three heterogeneous sources (and not unauthenticated `api.hh.ru`)?

Since April 2026, unauthenticated `GET /vacancies` on `api.hh.ru` returns `403 Forbidden` without a moderated employer
token. Instead of fragile scraping, this pipeline integrates **three real Russian job market sources** under a unified
Shift-Left Data Contract (`VacancyBronzeRecord`):

1. **`habr_career` (`career.habr.com`)** — structured IT job feed + `schema.org/JobPosting` JSON-LD descriptions (
   normalized skill tags, declared grades, remote flags, and MinTsifry IT-accreditation status).
2. **`getmatch` (`getmatch.ru/api/offers`)** — curated Russian IT & Data job board REST API (`RUB`/`USD`/`EUR` net/gross
   salary ranges, seniority, `remote`/`hybrid`/`office` formats, company slugs, and full HTML job descriptions).
3. **`trudvsem` (`opendata.trudvsem.ru/api/v1/vacancies`)** — official Rostrud Open Data REST API (employer `INN`/
   `OGRN`, education requirements, and regional vacancies; ingested from RU networks due to Qrator geo-filtering on
   foreign CI IPs).

Integrating three sources with distinct schemas, business keys, and network profiles makes *
*`Data Vault 2.0` (`record_source`, Hubs, Links, and source/AI Satellites)** and **Bulkhead fault isolation** genuine
architectural necessities rather than boilerplate.

## Stage 1 Quickstart: Bronze Ingestion, Contracts & SLA Monitor

```bash
uv sync --dev
uv run ruff check src tests scripts
uv run pytest -v

# Dry run to local ./data folder (fetches cloud-native active pair: habr_career + getmatch)
STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.ingest_jobs --max-per-query 5

# Optional: verify Bronze partition freshness SLA
STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.sla_check
```

## Nightly Cloud Ingestion & Dead Man's Switch SLA (`0 RUB`, laptop off)

1. Create a free 1 GB bucket in **Yandex Object Storage** (`https://storage.yandexcloud.net`).
2. Add `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` (and `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) to **GitHub
   Repository Secrets**.
3. **`.github/workflows/nightly_ingest.yml`** runs daily at `03:15 MSK`:
    - Isolates each upstream source via the **Bulkhead pattern** so single-provider outages never drop healthy sources.
    - Validates records against `Pydantic v2` contracts, routes invalid payloads to `quarantine/stage=ingestion/` with a
      `30%` **Circuit Breaker**, and writes Snappy-compressed Parquet to `bronze/vacancies/dt=YYYY-MM-DD/source=<src>/`.
4. **`.github/workflows/bronze_sla_monitor.yml`** runs an external **Dead Man's Switch** audit (`sla_check.py`) via
   Parquet footer metadata (`--quiet-when-ok` on healthy runs; dispatches a `🚨 Bronze SLA BREACH` alert only when
   partitions are missing).

## Stage 2: Silver Lakehouse (`PySpark` + `Apache Iceberg v2`)

Transforms daily Bronze Parquet snapshots (from local `./data` or directly from Yandex S3 via `S3A`) into two ACID *
*Apache Iceberg v2** tables (`silver.vacancies` with hidden partitioning `months(published_at)` and
`silver.vacancy_changes` compact change-log for downstream Data Vault / SCD2):

```bash
# Requires Java 17 or 21 (on Manjaro: sudo pacman -S jdk17-openjdk)
uv sync --dev --extra lakehouse

# Chronologically merge all accumulated Bronze partitions into Iceberg Silver
uv run --extra lakehouse python -m job_dwh.lakehouse.bronze_to_silver --all-dates

# Inspect Iceberg snapshots, active data files, Time Travel, and run Compaction
uv run --extra lakehouse python -m job_dwh.lakehouse.maintenance --compact --retain-last 5
```

## Stage 3: Incremental AI Enrichment & 1024d Embeddings (`description_hash` Cache)

Extracts structured analytical attributes (`role_family`, `grade_ai`, `work_format_ai`, `min_experience_years`,
`higher_education_required`, `tech_stack_canonical`, `summary_short`) and L2-normalized `1024`-dimensional unit vectors
for downstream **`PostgreSQL + pgvector`** matching — with **zero local ML/PyTorch dependencies**:

- **Incremental `SHA-256` Content Cache (`silver_ai/enrichment_cache/part-000.parquet`):** Deduplicates vacancy
  descriptions by `description_hash` before calling any API, skipping unchanged postings across daily snapshots (
  `85–100%` token savings on repeat runs).
- **LLM Hallucination Firewall (`VacancyAIEnrichment` + `stage="llm"` Quarantine):** Enforces strict `Pydantic v2`
  enums, finite `1024d` unit-vector invariants, and routes malformed LLM responses to
  `quarantine/stage=llm/dt=YYYY-MM-DD/bad_records.jsonl` with a `30%` Circuit Breaker.
- **Dual Provider Modes (`0 RUB`):**
    - `AI_PROVIDER=rule_based` *(default)* — deterministic regex/keyword extraction + signed `1024d` feature hashing (
      `0` API keys, works fully offline and in CI).
    - `AI_PROVIDER=gigachat` — Sber **GigaChat-2** REST client (`https://api.giga.chat/v1`) over plain `httpx` with
      OAuth2 token caching and automatic `hash:1024d` fallback if `/embeddings` returns `402 Payment Required`.

```bash
# 1. Offline / deterministic enrichment across all accumulated Bronze partitions + SPO semantic search
uv run python -m job_dwh.enrichment.enrich_vacancies --all-dates \
  --match-query "Junior Data Engineer SQL Python PySpark Apache Airflow ClickHouse dbt" --spo-only

# 2. Optional: enrich 5 unseen vacancies via live Sber GigaChat-2 API (requires GIGACHAT_CREDENTIALS in .env)
AI_PROVIDER=gigachat uv run python -m job_dwh.enrichment.enrich_vacancies --max-new 5
```


