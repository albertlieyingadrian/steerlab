"""Gzips the fetched label files so the repo stays small (`analyze.py` reads either form)."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

RAW = Path(__file__).resolve().parent / "results" / "raw"

if __name__ == "__main__":
    for p in RAW.rglob("*.jsonl"):
        with open(p, "rb") as f, gzip.open(str(p) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
        p.unlink()
        print("gzipped", p.relative_to(RAW))
