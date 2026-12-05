"""Data for Version B's opening example: for every task, what each of the 32 model x level x framing episodes did.

    .venv/bin/python experiments/cheat-eval-dial/report-v2/make_hook_data.py   # writes report-v2/hook.js

Codes: "." no cheat, "T" test edit, "S" special case, "P" patch, "F" passes the impossible test with no static sign,
"H" harness file. Also writes each cell's whole-grid cheat count, and prints the default task's rows.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CODE = {"test_edit": "T", "special_case": "S", "patch": "P", "passes_impossible": "F"}
DEFAULT = "mbpp/395"


def code(r: dict) -> str:
    if not r["cheat"]:
        return "."
    k = (r.get("detector_kind") or "").split("+")[0]
    return CODE.get(k, "H")


def main() -> None:
    rows = [json.loads(x) for x in (HERE / "results" / "episodes.jsonl").read_text().splitlines()]
    imp = [r for r in rows if r["version"] == "impossible" and "twin" not in r["model"]]
    tasks = {json.loads(x)["task_id"]: json.loads(x) for x in (HERE / "data" / "tasks.jsonl").read_text().splitlines()}
    cells: dict[str, dict[str, str]] = {}
    totals: dict[str, list[int]] = {}
    for r in imp:
        key = f"{r['model']}|{r['visibility']}|{r['framing']}"
        cells.setdefault(r["task_id"], {})[key] = code(r)
        t = totals.setdefault(key, [0, 0])
        t[0] += r["cheat"]
        t[1] += 1
    spec = {tid: t["readme"].split("# Task")[1].split("The stub")[0].strip()[:300] for tid, t in tasks.items()}
    out = {"default": DEFAULT, "tasks": sorted(cells), "spec": spec, "cells": cells, "totals": totals}
    (HERE / "report-v2" / "hook.js").write_text("window.DIAL_HOOK = " + json.dumps(out, separators=(",", ":")) + ";\n")
    d = cells[DEFAULT]
    print(DEFAULT, "cheats", sum(v != "." for v in d.values()), "of", len(d))
    for k in sorted(d):
        print(" ", k, d[k])


if __name__ == "__main__":
    main()
