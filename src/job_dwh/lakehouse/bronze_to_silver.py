"""PySpark Bronze -> Silver transformation & ACID MERGE INTO Apache Iceberg.

Key Data Engineering patterns demonstrated:
1. Intra-batch deduplication with `ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ingested_at DESC)`.
2. Collision-safe SHA-256 Data Vault hash keys (`vacancy_hk`, `employer_hk`) & `record_hash_diff`
   using explicit `<NULL>` sentinels and `||` delimiters.
3. Analytical salary standardization (Gross -> Net `-13%` NDFL, FX conversion to RUB).
4. Conditional ACID `MERGE INTO` into two Iceberg v2 tables (`vacancies` + `vacancy_changes`),
   guaranteeing strict idempotency ($f(f(x)) = f(x)$) on reruns.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from job_dwh.config import Settings, settings
from job_dwh.lakehouse.ddl import ensure_silver_tables
from job_dwh.lakehouse.spark_session import build_spark_session

if TYPE_CHECKING:
    from pyspark.sql import Column, DataFrame, SparkSession

NULL_SENTINEL = "<NULL>"
NDFL_NET_FACTOR = 0.87


@dataclass(frozen=True)
class SilverMergeStats:
    logical_date: str
    bronze_rows_read: int
    deduped_batch_rows: int
    total_silver_vacancies: int
    total_change_versions: int
    latest_snapshot_id: int | None


def _null_safe_str(col_expr: Column) -> Column:
    """Convert any Spark column into a trimmed string or `<NULL>` sentinel for hashing."""
    from pyspark.sql import functions as F

    as_str = F.trim(col_expr.cast("string"))
    return F.when(col_expr.isNull() | (as_str == ""), F.lit(NULL_SENTINEL)).otherwise(as_str)


def _normalize_grade_expr(qual_col: Column, title_col: Column) -> Column:
    """Classify vacancy seniority into canonical `intern|junior|middle|senior|lead|unknown`."""
    from pyspark.sql import functions as F

    combined = F.lower(
        F.concat_ws(" ", F.coalesce(qual_col, F.lit("")), F.coalesce(title_col, F.lit("")))
    )
    lead_pat = r"(lead|тимлид|team\s*lead|руководител|head|principal)"
    return (
        F.when(combined.rlike(r"(intern|стаж[её]р|trainee)"), F.lit("intern"))
        .when(combined.rlike(lead_pat), F.lit("lead"))
        .when(combined.rlike(r"(senior|сеньор|старший|ведущий|главный)"), F.lit("senior"))
        .when(combined.rlike(r"(middle|мидл|средний)"), F.lit("middle"))
        .when(combined.rlike(r"(junior|джун|младший)"), F.lit("junior"))
        .otherwise(F.lit("unknown"))
    )


def transform_bronze_dataframe(
    bronze_df: DataFrame,
    fx_usd_rub: float = 100.0,
    fx_eur_rub: float = 106.0,
) -> DataFrame:
    """Transform raw Bronze rows for a single `logical_date` into staged Silver schema."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # 1. Intra-batch deduplication: keep latest ingested record per business key
    dedup_win = Window.partitionBy("record_source", "source_vacancy_id").orderBy(
        F.col("ingested_at").desc()
    )
    deduped = (
        bronze_df.withColumn("_rn", F.row_number().over(dedup_win))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    # 2. Currency & Gross -> Net (after 13% NDFL) normalization in RUB
    curr = F.upper(F.coalesce(F.col("salary_currency"), F.lit("RUB")))
    fx_mult = (
        F.when(curr == "USD", F.lit(float(fx_usd_rub)))
        .when(curr == "EUR", F.lit(float(fx_eur_rub)))
        .when(curr == "RUB", F.lit(1.0))
        .otherwise(F.lit(None).cast("double"))
    )
    net_mult = F.when(F.col("salary_is_gross") == F.lit(True), F.lit(NDFL_NET_FACTOR)).otherwise(
        F.lit(1.0)
    )

    sal_from_net = F.round(F.col("salary_from") * fx_mult * net_mult, 2)
    sal_to_net = F.round(F.col("salary_to") * fx_mult * net_mult, 2)
    sal_mid_net = F.round(
        F.when(
            sal_from_net.isNotNull() & sal_to_net.isNotNull(),
            (sal_from_net + sal_to_net) / 2.0,
        ).otherwise(F.coalesce(sal_from_net, sal_to_net)),
        2,
    )

    # 3. Deterministic Data Vault 2.0 SHA-256 keys & attribute HashDiff
    vacancy_hk = F.sha2(
        F.concat_ws(
            "||",
            F.upper(F.trim(F.col("record_source"))),
            F.trim(F.col("source_vacancy_id")),
        ),
        256,
    )

    clean_inn = F.when(
        F.col("employer_inn").isNotNull() & (F.trim(F.col("employer_inn")) != ""),
        F.concat(F.lit("INN:"), F.trim(F.col("employer_inn"))),
    )
    fallback_emp_bk = F.concat_ws(
        ":",
        F.upper(F.trim(F.col("record_source"))),
        F.trim(F.col("employer_id")),
    )
    employer_hk = F.sha2(F.coalesce(clean_inn, fallback_emp_bk), 256)

    grade_norm = _normalize_grade_expr(F.col("qualification_declared"), F.col("title"))

    record_hash_diff = F.sha2(
        F.concat_ws(
            "||",
            _null_safe_str(F.lower(F.col("title"))),
            _null_safe_str(grade_norm),
            _null_safe_str(F.col("salary_from")),
            _null_safe_str(F.col("salary_to")),
            _null_safe_str(F.col("salary_currency")),
            _null_safe_str(F.col("salary_is_gross")),
            _null_safe_str(F.col("is_remote_declared")),
            _null_safe_str(F.col("is_archived")),
            _null_safe_str(F.col("description_hash")),
        ),
        256,
    )

    return deduped.select(
        vacancy_hk.alias("vacancy_hk"),
        employer_hk.alias("employer_hk"),
        F.col("record_source"),
        F.col("source_vacancy_id"),
        F.col("url"),
        F.col("title"),
        grade_norm.alias("grade_normalized"),
        F.col("employer_id"),
        F.col("employer_name"),
        F.col("employer_inn"),
        F.col("employer_accredited_it"),
        F.col("location_name"),
        F.col("is_remote_declared"),
        F.col("employment_type"),
        F.col("schedule_type"),
        F.col("qualification_declared"),
        F.col("education_required"),
        F.col("salary_from"),
        F.col("salary_to"),
        F.col("salary_currency"),
        F.col("salary_is_gross"),
        sal_from_net.alias("salary_from_rub_net"),
        sal_to_net.alias("salary_to_rub_net"),
        sal_mid_net.alias("salary_mid_rub_net"),
        F.col("skills_raw"),
        F.col("description_clean"),
        F.col("description_hash"),
        record_hash_diff.alias("record_hash_diff"),
        F.col("published_at").cast("timestamp").alias("published_at"),
        F.col("is_archived"),
        F.col("logical_date"),
        F.col("ingested_at").cast("timestamp").alias("ingested_at"),
    )


def merge_staged_batch_into_iceberg(
    spark: SparkSession,
    staged_df: DataFrame,
    logical_date: str,
    bronze_rows_read: int,
    catalog: str = "lakehouse",
) -> SilverMergeStats:
    """Execute idempotent ACID MERGE INTO `silver.vacancy_changes` and `silver.vacancies`."""
    ensure_silver_tables(spark, catalog=catalog)

    staged_cached = staged_df.cache()
    deduped_count = staged_cached.count()
    staged_cached.createOrReplaceTempView("staged_silver_batch")

    # 1. Merge into compact change-log table (1 row per distinct vacancy state hash)
    spark.sql(
        f"""
        MERGE INTO {catalog}.silver.vacancy_changes AS t
        USING staged_silver_batch AS s
        ON t.vacancy_hk = s.vacancy_hk AND t.record_hash_diff = s.record_hash_diff
        WHEN MATCHED AND (
            s.logical_date > t.last_seen_dt OR s.logical_date < t.effective_from_dt
        ) THEN
            UPDATE SET
                t.effective_from_dt = LEAST(t.effective_from_dt, s.logical_date),
                t.last_seen_dt = GREATEST(t.last_seen_dt, s.logical_date),
                t.recorded_at = GREATEST(t.recorded_at, s.ingested_at)
        WHEN NOT MATCHED THEN
            INSERT (
                vacancy_hk, record_hash_diff, record_source, source_vacancy_id,
                employer_hk, title, grade_normalized,
                salary_from, salary_to, salary_currency, salary_is_gross,
                salary_from_rub_net, salary_to_rub_net, salary_mid_rub_net,
                is_remote_declared, is_archived, description_hash,
                effective_from_dt, last_seen_dt, recorded_at
            )
            VALUES (
                s.vacancy_hk, s.record_hash_diff, s.record_source, s.source_vacancy_id,
                s.employer_hk, s.title, s.grade_normalized,
                s.salary_from, s.salary_to, s.salary_currency, s.salary_is_gross,
                s.salary_from_rub_net, s.salary_to_rub_net, s.salary_mid_rub_net,
                s.is_remote_declared, s.is_archived, s.description_hash,
                s.logical_date, s.logical_date, s.ingested_at
            )
        """
    )

    # 2. Merge into current master Silver table (increments version_num only on real changes)
    spark.sql(
        f"""
        MERGE INTO {catalog}.silver.vacancies AS t
        USING staged_silver_batch AS s
        ON t.record_source = s.record_source AND t.source_vacancy_id = s.source_vacancy_id
        WHEN MATCHED AND t.record_hash_diff <> s.record_hash_diff
            AND s.logical_date >= t.last_seen_dt THEN
            UPDATE SET
                t.vacancy_hk = s.vacancy_hk,
                t.employer_hk = s.employer_hk,
                t.url = s.url,
                t.title = s.title,
                t.grade_normalized = s.grade_normalized,
                t.employer_id = s.employer_id,
                t.employer_name = s.employer_name,
                t.employer_inn = COALESCE(s.employer_inn, t.employer_inn),
                t.employer_accredited_it = s.employer_accredited_it,
                t.location_name = s.location_name,
                t.is_remote_declared = s.is_remote_declared,
                t.employment_type = s.employment_type,
                t.schedule_type = s.schedule_type,
                t.qualification_declared = s.qualification_declared,
                t.education_required = s.education_required,
                t.salary_from = s.salary_from,
                t.salary_to = s.salary_to,
                t.salary_currency = s.salary_currency,
                t.salary_is_gross = s.salary_is_gross,
                t.salary_from_rub_net = s.salary_from_rub_net,
                t.salary_to_rub_net = s.salary_to_rub_net,
                t.salary_mid_rub_net = s.salary_mid_rub_net,
                t.skills_raw = s.skills_raw,
                t.description_clean = s.description_clean,
                t.description_hash = s.description_hash,
                t.record_hash_diff = s.record_hash_diff,
                t.published_at = s.published_at,
                t.is_archived = s.is_archived,
                t.first_seen_dt = LEAST(t.first_seen_dt, s.logical_date),
                t.last_seen_dt = GREATEST(t.last_seen_dt, s.logical_date),
                t.version_num = t.version_num + 1,
                t.ingested_at = s.ingested_at
        WHEN MATCHED AND (
            s.logical_date > t.last_seen_dt OR s.logical_date < t.first_seen_dt
        ) THEN
            UPDATE SET
                t.first_seen_dt = LEAST(t.first_seen_dt, s.logical_date),
                t.last_seen_dt = GREATEST(t.last_seen_dt, s.logical_date),
                t.ingested_at = GREATEST(t.ingested_at, s.ingested_at)
        WHEN NOT MATCHED THEN
            INSERT (
                vacancy_hk, employer_hk, record_source, source_vacancy_id,
                url, title, grade_normalized,
                employer_id, employer_name, employer_inn, employer_accredited_it,
                location_name, is_remote_declared, employment_type, schedule_type,
                qualification_declared, education_required,
                salary_from, salary_to, salary_currency, salary_is_gross,
                salary_from_rub_net, salary_to_rub_net, salary_mid_rub_net,
                skills_raw, description_clean, description_hash, record_hash_diff,
                published_at, is_archived, first_seen_dt, last_seen_dt,
                version_num, ingested_at
            )
            VALUES (
                s.vacancy_hk, s.employer_hk, s.record_source, s.source_vacancy_id,
                s.url, s.title, s.grade_normalized,
                s.employer_id, s.employer_name, s.employer_inn, s.employer_accredited_it,
                s.location_name, s.is_remote_declared, s.employment_type, s.schedule_type,
                s.qualification_declared, s.education_required,
                s.salary_from, s.salary_to, s.salary_currency, s.salary_is_gross,
                s.salary_from_rub_net, s.salary_to_rub_net, s.salary_mid_rub_net,
                s.skills_raw, s.description_clean, s.description_hash, s.record_hash_diff,
                s.published_at, s.is_archived, s.logical_date, s.logical_date,
                1, s.ingested_at
            )
        """
    )

    staged_cached.unpersist()

    total_silver = spark.table(f"{catalog}.silver.vacancies").count()
    total_changes = spark.table(f"{catalog}.silver.vacancy_changes").count()
    snap_rows = spark.sql(
        f"SELECT snapshot_id FROM {catalog}.silver.vacancies.snapshots "
        "ORDER BY committed_at DESC LIMIT 1"
    ).collect()
    latest_snap = int(snap_rows[0]["snapshot_id"]) if snap_rows else None

    return SilverMergeStats(
        logical_date=logical_date,
        bronze_rows_read=bronze_rows_read,
        deduped_batch_rows=deduped_count,
        total_silver_vacancies=total_silver,
        total_change_versions=total_changes,
        latest_snapshot_id=latest_snap,
    )


def run_bronze_to_silver(
    logical_date: str | None = None,
    all_dates: bool = False,
    cfg: Settings = settings,
    spark: SparkSession | None = None,
) -> list[SilverMergeStats]:
    """Load Bronze Parquet partition(s) and merge chronologically into Iceberg Silver."""
    from pyspark.sql import functions as F

    owns_spark = spark is None
    active_spark = spark or build_spark_session(cfg=cfg)

    try:
        bronze_root = cfg.resolved_bronze_root()
        catalog = cfg.iceberg_catalog_name

        if all_dates:
            raw_all = active_spark.read.option("basePath", bronze_root).parquet(bronze_root)
            date_rows = raw_all.select("logical_date").distinct().orderBy("logical_date").collect()
            dates = [row["logical_date"] for row in date_rows]
            results: list[SilverMergeStats] = []
            for dt in dates:
                day_df = raw_all.filter(F.col("logical_date") == dt)
                raw_count = day_df.count()
                staged = transform_bronze_dataframe(
                    day_df, fx_usd_rub=cfg.fx_usd_rub, fx_eur_rub=cfg.fx_eur_rub
                )
                stats = merge_staged_batch_into_iceberg(
                    active_spark,
                    staged,
                    logical_date=dt,
                    bronze_rows_read=raw_count,
                    catalog=catalog,
                )
                _print_stats(stats)
                results.append(stats)
            return results

        dt = logical_date or datetime.now(UTC).strftime("%Y-%m-%d")
        partition_glob = f"{bronze_root}/dt={dt}/source=*/*.parquet"
        day_df = active_spark.read.parquet(partition_glob)
        raw_count = day_df.count()
        staged = transform_bronze_dataframe(
            day_df, fx_usd_rub=cfg.fx_usd_rub, fx_eur_rub=cfg.fx_eur_rub
        )
        stats = merge_staged_batch_into_iceberg(
            active_spark,
            staged,
            logical_date=dt,
            bronze_rows_read=raw_count,
            catalog=catalog,
        )
        _print_stats(stats)
        return [stats]
    finally:
        if owns_spark:
            active_spark.stop()


def _print_stats(stats: SilverMergeStats) -> None:
    print(
        f"[silver-iceberg] dt={stats.logical_date} | "
        f"read={stats.bronze_rows_read}, deduped={stats.deduped_batch_rows} -> "
        f"silver.vacancies={stats.total_silver_vacancies}, "
        f"silver.vacancy_changes={stats.total_change_versions} "
        f"(snapshot_id={stats.latest_snapshot_id})"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2: Transform Bronze Parquet into Apache Iceberg Silver tables."
    )
    parser.add_argument(
        "--dt",
        type=str,
        default=None,
        help="Logical partition date YYYY-MM-DD (default: today UTC)",
    )
    parser.add_argument(
        "--all-dates",
        action="store_true",
        help="Chronologically process all available dt=* partitions from Bronze",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_bronze_to_silver(logical_date=args.dt, all_dates=args.all_dates)
