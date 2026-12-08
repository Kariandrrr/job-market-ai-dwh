import io
from pathlib import Path
from typing import Any

import boto3
import pyarrow as pa
import pyarrow.parquet as pq

from job_dwh.config import Settings, settings


class ObjectStorage:
    """Unified storage layer writing identical object keys to local disk or S3.

    Allows zero-setup laptop development (`STORAGE_BACKEND=local`) and seamless
    cloud execution in GitHub Actions (`STORAGE_BACKEND=s3` -> Yandex Object Storage / MinIO).
    """
    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self._s3 = None

    def _s3_client(self):
        if self._s3 is None: 
            if not self.cfg.s3_access_key or not self.cfg.s3_secret_key:
                raise ValueError("STORAGE_BACKEND='s3' requires S3_ACCESS_KEY and S3_SECRET_KEY.")
            self._s3 = boto3.client(
                "s3",
                endpoint_url=self.cfg.s3_endpoint_url,
                region_name=self.cfg.s3_region,
                aws_access_key_id=self.cfg.s3_access_key,
                aws_secret_access_key=self.cfg.s3_secret_key,
            )
        return self._s3

    def put_bytes(self,
                  key: str,
                  payload: bytes,
                  content_type: str = "application/octet-stream") -> str:
        """Idempotently overwrite an object key in local storage or S3."""
        clean_key = key.lstrip("/")

        if self.cfg.storage_backend == "local":
            target: Path = self.cfg.local_data_dir / clean_key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            return str(target)

        client = self._s3_client()
        client.put_object(
            Bucket=self.cfg.s3_bucket,
            Key=clean_key,
            Body=payload,
            ContentType=content_type,
        )
        return f"s3://{self.cfg.s3_bucket}/{clean_key}"

    def put_parquet(self, key: str, rows: list[dict[str, Any]], schema: pa.Schema):
        """Serialize validated records into a Snappy-compressed Parquet object."""
        table = pa.Table.from_pylist(rows, schema=schema)
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="snappy")
        return self.put_bytes(key, buf.getvalue(), content_type="application/vnd.apache.parquet")
