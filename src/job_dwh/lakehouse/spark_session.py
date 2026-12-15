"""SparkSession factory with deterministic JAR caching for Apache Iceberg & S3A."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from job_dwh.config import Settings, settings

if TYPE_CHECKING:
    from pyspark.sql import SparkSession


MAVEN_CENTRAL = "https://repo1.maven.org/maven2"
ICEBERG_VERSION = "1.10.2"
SQLITE_JDBC_VERSION = "3.47.1.0"
POSTGRES_JDBC_VERSION = "42.7.4"
AWS_SDK_BUNDLE_VERSION = "1.12.262"


def _detect_bundled_hadoop_version() -> str:
    """Inspect installed `pyspark/jars` to match `hadoop-aws` to the exact Hadoop version."""
    import pyspark

    jars_dir = Path(pyspark.__file__).resolve().parent / "jars"
    matches = sorted(glob.glob(str(jars_dir / "hadoop-client-api-*.jar")))
    if matches:
        name = Path(matches[0]).name
        return name.removeprefix("hadoop-client-api-").removesuffix(".jar")
    return "3.3.4"


@retry(wait=wait_exponential(multiplier=1, min=1, max=15), stop=stop_after_attempt(3), reraise=True)
def _download_jar(url: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".jar.part")
    with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in response.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
    tmp_path.replace(target_path)


def ensure_lakehouse_jars(
    cache_dir: Path, include_s3a: bool = False, include_postgres: bool = False
) -> list[Path]:
    artifacts: list[tuple[str, str, str]] = [
        ("org/apache/iceberg", "iceberg-spark-runtime-3.5_2.12", ICEBERG_VERSION),
        ("org/xerial", "sqlite-jdbc", SQLITE_JDBC_VERSION),
    ]

    if include_postgres:
        artifacts.append(("org/postgresql", "postgresql", POSTGRES_JDBC_VERSION))

    if include_s3a:
        hadoop_ver = _detect_bundled_hadoop_version()
        artifacts.extend(
            [
                ("org/apache/hadoop", "hadoop-aws", hadoop_ver),
                ("com/amazonaws", "aws-java-sdk-bundle", AWS_SDK_BUNDLE_VERSION),
            ]
        )
    jar_paths: list[Path] = []
    for group_path, artifact, version in artifacts:
        filename = f"{artifact}-{version}.jar"
        dest = cache_dir / filename
        if not dest.exists() or dest.stat().st_size == 0:
            url = f"{MAVEN_CENTRAL}/{group_path}/{artifact}/{version}/{filename}"
            print(f"[lakehouse] Caching JAR {filename} ...")
            _download_jar(url, dest)
        jar_paths.append(dest.resolve())

    return jar_paths


def build_spark_session(
    cfg: Settings = settings,
    app_name: str = "job-market-silve-iceberg",
    shuffle_partitions: int = 4,
) -> SparkSession:
    """Create a lightweight local SparkSession wired to Apache Iceberg & Yandex S3 / disk"""
    from pyspark.sql import SparkSession

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

    catalog = cfg.iceberg_catalog_name
    jdbc_url = cfg.resolved_iceberg_url()
    warehouse_uri = cfg.resolved_iceberg_warehouse()
    use_s3 = cfg.storage_backend == "s3" or warehouse_uri.startswith("s3a://")
    use_pg = jdbc_url.startswith("jdbc:postgresql:")

    jars = ensure_lakehouse_jars(
        cache_dir=cfg.jar_cache_dir,
        include_s3a=use_s3,
        include_postgres=use_pg,
    )
    jars_csv = ",".join(str(p) for p in jars)
    jars_cp = ":".join(str(p) for p in jars)

    builder = (
        SparkSession.builder.master("local[*]")
        .appName(app_name)
        .config("spark.ui.enabled", "false")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.jars", jars_csv)
        .config("spark.driver.extraClassPath", jars_cp)
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        .config(f"spark.sql.catalog.{catalog}", "org.apache.iceberg.spark.SparkCatalog")
        .config(f"spark.sql.catalog.{catalog}.type", "jdbc")
        .config(f"spark.sql.catalog.{catalog}.uri", jdbc_url)
        .config(f"spark.sql.catalog.{catalog}.jdbc.schema-version", "V1")
        .config(f"spark.sql.catalog.{catalog}.warehouse", warehouse_uri)
    )

    if cfg.iceberg_jdbc_user:
        builder = builder.config(
            f"spark.sql.catalog.{catalog}.jdbc.user", cfg.iceberg_jdbc_user
        ).config(f"spark.sql.catalog.{catalog}.jdbc.password", cfg.iceberg_jdbc_password)

    if use_s3:
        builder = (
            builder.config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config("spark.hadoop.fs.s3a.endpoint", cfg.s3_endpoint_url)
            .config("spark.hadoop.fs.s3a.endpoint.region", cfg.s3_region)
            .config("spark.hadoop.fs.s3a.access.key", cfg.s3_access_key)
            .config("spark.hadoop.fs.s3a.secret.key", cfg.s3_secret_key)
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
            )
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.fast.upload", "true")
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
