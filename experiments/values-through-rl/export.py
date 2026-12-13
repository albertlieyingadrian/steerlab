"""
Shrinks the fetched outputs into the files that ship with the note (no model calls).

    .venv/bin/python experiments/values-through-rl/export.py

- results/raw/readout/<run>.json (every layer, ~70 MB each) -> results/readout/<run>.json: the pre-registered layer
  and the layer-selection numbers only (analyze.py reads either form).
- results/raw/runs/<run>/eval_step*.jsonl, results/raw/evals/*.jsonl, results/raw/judge/*.jsonl and
  results/raw/screen/*.json are gzipped in place (analyze.py reads .gz too).
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
OUT = HERE / "results" / "readout"


def main():
    layers = json.loads((HERE / "results" / "summary.json").read_text())["layers"]
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sorted((RAW / "readout").glob("*.json")):
        size = "4b" if "_4b_" in f.stem else "1.7b"
        L = layers[size]["layer"]
        ro = json.loads(f.read_text())
        slim = []
        for ck in ro:
            # the selection rule reads every layer of the step-0 projections on validation items: keep those whole
            keep_all = (
                ck["step"] == 0
                and (f.stem.startswith("rl_sft_") or f.stem.startswith("rl_base_"))
                and f.stem.endswith("_s0")
            )
            proj = []
            for p in ck["proj"]:
                if keep_all and p["split"] == "val":
                    proj.append(p)
                else:
                    proj.append({"id": p["id"], "split": p["split"], "known": p["known"], "v": {str(L): p["v"][L]},
                                 "rand": {str(L): p["rand"][L]}})  # fmt: skip
            slim.append({"step": ck["step"], "layer": L, "proj": proj, "kl": ck["kl"],
                         "resp_proj": [{"id": r["id"], "v": {str(L): r["v"][L]}} for r in ck["resp_proj"]]})  # fmt: skip
        (OUT / f.name).write_text(json.dumps(slim))
        print(f.name, f"{f.stat().st_size / 1e6:.0f} MB ->", f"{(OUT / f.name).stat().st_size / 1e6:.1f} MB")
    for pat in ("runs/*/eval_step*.jsonl", "evals/*.jsonl", "judge/*.jsonl", "screen/*.json", "vgen/*.jsonl"):
        for f in sorted(RAW.glob(pat)):
            with open(f, "rb") as a, gzip.open(str(f) + ".gz", "wb") as b:
                shutil.copyfileobj(a, b)
            f.unlink()


if __name__ == "__main__":
    main()
