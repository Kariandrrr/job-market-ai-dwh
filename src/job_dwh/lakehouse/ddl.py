"""DDL definitions for Silver Apache Iceberg v2 tables.

Two complementary Iceberg tables are maintained in `lakehouse.silver`:
1. `vacancies` — current operational state per `(record_source, source_vacancy_id)` with
   hidden partitioning `(record_source, months(published_at))`, normalized net RUB salaries,
   grade classification, `first_seen_dt`, `last_seen_dt`, and `version_num`.
2. `vacancy_changes` — compact lossless change-log keyed on `(vacancy_hk, record_hash_diff)`
   capturing every distinct attribute state (`effective_from_dt` .. `last_seen_dt`) to feed
   downstream Data Vault 2.0 Satellites and SCD Type 2 dimensions without storing 30 copies
   of unchanged daily snapshots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


def ensure_silver_tables(spark: SparkSession, catalog: str = "lakehouse") -> None:
    """Idempotently create the `silver` namespace and Iceberg v2 tables."""
    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {catalog}.silver")

    spark.sql(
        f"""
        CREATE TABLE IF NOT EXISTS {catalog}.silver.vacancies (
            vacancy_hk STRING NOT NULL COMMENT 'SHA-256 Data Vault Hub key of (source, id)',
            employer_hk STRING NOT NULL COMMENT 'SHA-256 Data Vault Hub key of employer',
            record_source STRING NOT NULL,
            source_vacancy_id STRING NOT NULL,
            url STRING NOT NULL,
            title STRING NOT NULL,
            grade_normalized STRING NOT NULL COMMENT 'intern|junior|middle|senior|lead|unknown',

            employer_id STRING NOT NULL,
            employer_name STRING NOT NULL,
            employer_inn STRING,
            employer_accredited_it BOOLEAN,

            location_name STRING,
            is_remote_declared BOOLEAN NOT NULL,
            employment_type STRING,
            schedule_type STRING,
            qualification_declared STRING,
            education_required STRING,

            salary_from DOUBLE,
            salary_to DOUBLE,
            salary_currency STRING,
            salary_is_gross BOOLEAN,
            salary_from_rub_net DOUBLE COMMENT 'Normalized monthly net RUB lower bound',
            salary_to_rub_net DOUBLE COMMENT 'Normalized monthly net RUB upper bound',
            salary_mid_rub_net DOUBLE COMMENT 'Midpoint net RUB estimate for analytics',

            skills_raw ARRAY<STRING>,
            description_clean STRING NOT NULL,
            description_hash STRING NOT NULL,
            record_hash_diff STRING NOT NULL COMMENT 'SHA-256 over tracked business attributes',

            published_at TIMESTAMP NOT NULL,
            is_archived BOOLEAN NOT NULL,
            first_seen_dt STRING NOT NULL,
            last_seen_dt STRING NOT NULL,
            version_num INT NOT NULL,
            ingested_at TIMESTAMP NOT NULL
        )
        USING iceberg
        PARTITIONED BY (record_source, months(published_at))
        TBLPROPERTIES (
            'format-version' = '2',
            'write.parquet.compression-codec' = 'snappy',
            'write.merge.mode' = 'copy-on-write'
        )
        """
    )

    spark.sql(
        f"""
        CREATE TABLE IF NOT EXISTS {catalog}.silver.vacancy_changes (
            vacancy_hk STRING NOT NULL,
            record_hash_diff STRING NOT NULL,
            record_source STRING NOT NULL,
            source_vacancy_id STRING NOT NULL,
            employer_hk STRING NOT NULL,
            title STRING NOT NULL,
            grade_normalized STRING NOT NULL,
            salary_from DOUBLE,
            salary_to DOUBLE,
            salary_currency STRING,
            salary_is_gross BOOLEAN,
            salary_from_rub_net DOUBLE,
            salary_to_rub_net DOUBLE,
            salary_mid_rub_net DOUBLE,
            is_remote_declared BOOLEAN NOT NULL,
            is_archived BOOLEAN NOT NULL,
            description_hash STRING NOT NULL,
            effective_from_dt STRING NOT NULL,
            last_seen_dt STRING NOT NULL,
            recorded_at TIMESTAMP NOT NULL
        )
        USING iceberg
        PARTITIONED BY (record_source)
        TBLPROPERTIES (
            'format-version' = '2',
            'write.parquet.compression-codec' = 'snappy',
            'write.merge.mode' = 'copy-on-write'
        )
        """
    )
