.PHONY: install install-lakehouse lint test ingest-dry ingest silver silver-all iceberg-inspect

install:
	uv sync --dev

install-lakehouse:
	uv sync --dev --extra lakehouse

lint:
	uv run ruff check src tests

test:
	uv run pytest -v

ingest-dry:
	STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.ingest_jobs --max-per-query 5

ingest:
	uv run python -m job_dwh.ingestion.ingest_jobs

silver:
	uv run python -m job_dwh.lakehouse.bronze_to_silver

silver-all:
	uv run python -m job_dwh.lakehouse.bronze_to_silver --all-dates

iceberg-inspect:
	uv run python -m job_dwh.lakehouse.maintenance
