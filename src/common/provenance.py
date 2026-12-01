"""Provenance helpers: every processed table records the hashes of the raw files it came from."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"


@lru_cache(maxsize=None)
def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet(df: pl.DataFrame, path: Path, raw_files: list[Path], extra: dict | None = None) -> None:
    """Write `df` with the SHA-256 of each raw input (relative to data/raw) in the Parquet metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"raw_files": {str(Path(p).resolve().relative_to(RAW)): sha256(p) for p in raw_files}}
    if extra:
        meta.update(extra)
    table = df.to_arrow()
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"provenance": json.dumps(meta).encode()})
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def read_provenance(path: Path) -> dict:
    md = pq.read_schema(path).metadata or {}
    return json.loads(md.get(b"provenance", b"{}"))
