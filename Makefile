.PHONY: install lint test ingest-dry ingest

install:
	uv sync --dev

lint:
	uv run ruff check src/tests

test:
	uv run pytest -v

#easy and light test
=ingest-dry:
	STORAGE_BACKEND=local uv run python -m job_dwh.ingestion.ingest_jobs --max-per-query 5

#full-day test
ingest:
	uv run python -m job_dwh.ingestion.ingest_jobs
