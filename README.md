# job-market-ai-dwh

Multi-source IT Job Market Lakehouse & Analytical DWH (`Data Vault 2.0`, `Apache Iceberg`, `dbt`,
`PostgreSQL + pgvector`, `Apache Airflow 3`).

## Why two heterogeneous sources (and not unauthenticated `api.hh.ru`)?

Since April 2026, unauthenticated `GET /vacancies` on `api.hh.ru` returns `403 Forbidden` without a moderated employer
token. Instead of fragile scraping, this pipeline ingests **two open, structured Russian job sources**:

1. **`trudvsem` (`opendata.trudvsem.ru/api/v1/vacancies`)** — official Russian Open Data REST API (includes employer
   `ИНН`/`ОГРН`, education requirements, gross salary bounds, and duties).
2. **`habr_career` (`career.habr.com`)** — structured IT job feed + `schema.org/JobPosting` JSON-LD descriptions (
   includes normalized skill tags, grade qualifications, remote flags, and MinTsifry IT-accreditation status).

Integrating two sources with different schemas, keys, and update cadences makes **`Data Vault 2.0` (`record_source`,
Hubs, Links, and source/AI Satellites)** a genuine engineering necessity rather than boilerplate.

## Stage 1 Quickstart (0 Docker, < 100 MB disk)

```bash
uv sync --dev
uv run ruff check src tests
uv run pytest -v

# Dry run to local ./data folder (fetches 5 vacancies per query from both sources)
STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.ingest_jobs --max-per-query 5
```

## Nightly Cloud Ingestion (0 RUB, laptop off)

1. Create a free 1 GB bucket in **Yandex Object Storage** (`https://storage.yandexcloud.net`).
2. Add `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` (and optional `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) to **GitHub
   Repository Secrets**.
3. `.github/workflows/nightly_ingest.yml` runs automatically every night at `03:15 MSK`, validating contracts via
   `Pydantic`, isolating malformed records into `quarantine/stage=ingestion/`, and writing Snappy-compressed Parquet
   partitions to `bronze/vacancies/dt=YYYY-MM-DD/source=.../`.

## Stage 2: Silver Lakehouse (`PySpark` + `Apache Iceberg v2`)

Transforms daily Bronze Parquet snapshots (from local `./data` or directly from Yandex S3 via `S3A`) into two ACID *
*Apache Iceberg v2** tables (`silver.vacancies` with hidden partitioning `months(published_at)` and
`silver.vacancy_changes` compact change-log for downstream Data Vault / SCD2):

```bash
# Requires Java 17 or 21 (on Manjaro: sudo pacman -S jdk17-openjdk)
uv sync --dev --extra lakehouse

# Chronologically merge all accumulated Bronze partitions into Iceberg Silver
uv run python -m job_dwh.lakehouse.bronze_to_silver --all-dates

# Inspect Iceberg snapshots, active data files, Time Travel, and run Compaction
uv run python -m job_dwh.lakehouse.maintenance --compact --retain-last 5
```

