"""Apache Iceberg metadata inspection, Time Travel, and Compaction CLI."""

from __future__ import annotations

import argparse

from job_dwh.config import Settings, settings
from job_dwh.lakehouse.spark_session import build_spark_session


def inspect_and_maintain(
    cfg: Settings = settings,
    snapshot_id: int | None = None,
    compact: bool = False,
    retain_last: int | None = None,
) -> None:
    spark = build_spark_session(cfg=cfg, app_name="job-market-iceberg-maintenance")
    catalog = cfg.iceberg_catalog_name
    table = f"{catalog}.silver.vacancies"

    try:
        print(f"\n=== 1. Iceberg Snapshots ({table}.snapshots) ===")
        spark.sql(
            f"""
            SELECT committed_at, snapshot_id, parent_id, operation,
                   summary['added-records'] AS added_rows,
                   summary['total-records'] AS total_rows,
                   summary['total-data-files'] AS data_files
            FROM {table}.snapshots
            ORDER BY committed_at
            """
        ).show(truncate=False)

        print(f"=== 2. Active Data Files ({table}.files) ===")
        spark.sql(
            f"""
            SELECT partition, record_count, file_size_in_bytes, file_format
            FROM {table}.files
            """
        ).show(truncate=False)

        if snapshot_id is not None:
            print(f"=== 3. Time Travel Query (VERSION AS OF {snapshot_id}) ===")
            spark.sql(
                f"""
                SELECT record_source, source_vacancy_id, title, grade_normalized,
                       salary_mid_rub_net, version_num, first_seen_dt, last_seen_dt
                FROM {table} VERSION AS OF {snapshot_id}
                ORDER BY record_source, source_vacancy_id
                LIMIT 15
                """
            ).show(truncate=False)
        else:
            print(f"=== 3. Current Silver Sample ({table}) ===")
            spark.sql(
                f"""
                SELECT record_source, title, grade_normalized,
                       salary_mid_rub_net, version_num, first_seen_dt, last_seen_dt
                FROM {table}
                ORDER BY ingested_at DESC
                LIMIT 10
                """
            ).show(truncate=False)

        if compact:
            for tbl_short in ("silver.vacancies", "silver.vacancy_changes"):
                print(f"=== Running Compaction: rewrite_data_files on {tbl_short} ===")
                spark.sql(f"CALL {catalog}.system.rewrite_data_files(table => '{tbl_short}')").show(
                    truncate=False
                )

        if retain_last is not None:
            for tbl_short in ("silver.vacancies", "silver.vacancy_changes"):
                print(f"=== Expiring old snapshots (retain_last={retain_last}) on {tbl_short} ===")
                spark.sql(
                    f"CALL {catalog}.system.expire_snapshots("
                    f"table => '{tbl_short}', retain_last => {retain_last})"
                ).show(truncate=False)
    finally:
        spark.stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Iceberg snapshots, run Time Travel queries, and compact files."
    )
    parser.add_argument(
        "--snapshot-id",
        type=int,
        default=None,
        help="Optional snapshot_id to query via Iceberg Time Travel (VERSION AS OF)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Execute Iceberg rewrite_data_files compaction on Silver tables",
    )
    parser.add_argument(
        "--retain-last",
        type=int,
        default=None,
        help="Expire old snapshots keeping the last N snapshots",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    inspect_and_maintain(
        snapshot_id=args.snapshot_id,
        compact=args.compact,
        retain_last=args.retain_last,
    )
