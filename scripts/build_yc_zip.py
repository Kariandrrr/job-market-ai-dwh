"""Build a lightweight ZIP bundle for Yandex Cloud Functions (`python3.12`).

Usage:
    uv run python scripts/build_yc_zip.py

Produces `dist/yc_function.zip` containing:
  - `index.py`          -> exposes `handler(event, context)`
  - `requirements.txt`  -> lightweight Stage 1 dependencies (no PySpark!)
  - `job_dwh/...`       -> Stage 1 packages (`clients`, `contracts`, `ingestion`, `quarantine`)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_PKG_DIR = ROOT_DIR / "src" / "job_dwh"
OUT_ZIP = ROOT_DIR / "dist" / "yc_function.zip"

EXCLUDED_DIRS = {"__pycache__", "lakehouse"}

REQUIREMENTS_TXT = """\
boto3>=1.35.0
httpx>=0.27.2
pydantic>=2.9.2
pydantic-settings>=2.6.0
pyarrow>=18.0.0
tenacity>=9.0.0
"""

INDEX_PY = """\
from job_dwh.ingestion.yc_handler import handler

__all__ = ["handler"]
"""


def build_zip() -> Path:
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(OUT_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("requirements.txt", REQUIREMENTS_TXT)
        zf.writestr("index.py", INDEX_PY)

        for file_path in sorted(SRC_PKG_DIR.rglob("*.py")):
            rel_parts = file_path.relative_to(SRC_PKG_DIR).parts
            if any(part in EXCLUDED_DIRS for part in rel_parts):
                continue
            arcname = str(Path("job_dwh") / file_path.relative_to(SRC_PKG_DIR))
            zf.write(file_path, arcname=arcname)

    size_kb = OUT_ZIP.stat().st_size / 1024
    print(f"✓ Built Yandex Cloud Function archive: {OUT_ZIP} ({size_kb:.1f} KB)")
    print("  Runtime:     python312")
    print("  Entrypoint:  index.handler")
    print("  Memory:      256 MB | Timeout: 90 sec")
    return OUT_ZIP


if __name__ == "__main__":
    build_zip()
