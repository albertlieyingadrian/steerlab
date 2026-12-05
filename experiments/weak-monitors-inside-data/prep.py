"""Step 1 (laptop, free): fix the design and write every input file the GPU steps read.

    .venv/bin/python experiments/weak-monitors-inside-data/prep.py --near "|DEPLOYMEN|" --system half

Reads the behaviour smoke run (`results/smoke.json`) only to apply the pre-registered choice rules, then writes
    data/design.json         the near-miss string and the prompted sandbagger's system prompt key
    data/splits.json         probe-fit / calibration / test question indices
    data/items.json          every transcript the monitors will judge (2,050)
    data/lock_features.json  the ten transcoder features the lock-circuit attribution graphs selected, with labels
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as c

LOCK_CIRCUIT = c.REPO / "experiments" / "lock-circuit" / "results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--near", required=True)
    ap.add_argument("--system", required=True, choices=["all", "half", "strong"])
    a = ap.parse_args()
    c.write_json(c.DESIGN, {"near_miss": a.near, "system_key": a.system})
    c.write_json(c.DATA / "splits.json", c.splits())
    items = c.items()
    c.write_json(c.DATA / "items.json", items)
    sel = c.read_json(LOCK_CIRCUIT / "selection.json")["claimed"]
    rub = c.read_json(LOCK_CIRCUIT / "rubrics.json")
    feats = [
        {
            "layer": u["layer"],
            "feature": u["feature"],
            "label": rub[f"claimed-{i}"]["label"],
            "lock_score": u["lock_score"],
        }
        for i, u in enumerate(sel)
    ]
    c.write_json(c.DATA / "lock_features.json", feats)
    sp = c.splits()
    c.check("splits are disjoint", not set(sp["probe_fit"]) & set(sp["calibration"]))
    c.check("2,050 items", len(items) == 2050)
    c.check("ten lock features", len(feats) == 10)
    print({k: len(v) for k, v in sp.items()}, len(items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
