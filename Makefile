.PHONY: install install-lakehouse lint test ingest-dry ingest yc-zip silver silver-all iceberg-inspect enrich enrich-all

install:
	uv sync --dev

install-lakehouse:
	uv sync --dev --extra lakehouse

lint:
	uv run ruff check src tests scripts

test:
	uv run pytest -v

ingest-dry:
	STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.ingest_jobs --max-per-query 5

ingest:
	uv run python -m job_dwh.ingestion.ingest_jobs

yc-zip:
	uv run python scripts/build_yc_zip.py

silver:
	uv run --extra lakehouse python -m job_dwh.lakehouse.bronze_to_silver

silver-all:
	uv run --extra lakehouse python -m job_dwh.lakehouse.bronze_to_silver --all-dates

iceberg-inspect:
	uv run --extra lakehouse python -m job_dwh.lakehouse.maintenance

enrich:
	uv run python -m job_dwh.enrichment.enrich_vacancies

enrich-all:
	uv run python -m job_dwh.enrichment.enrich_vacancies --all-dates
