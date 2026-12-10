"""Gather job outputs copied from the volume into the compact files the note ships.

    python collect.py --raw results/raw --out results

Reads   results/raw/<job>/{test,test_perturbed,transfer}/<arm>.jsonl   (full records, with trajectories)
        results/raw/<job>/opt/iterations.jsonl, harness_final.json      (optimizer logs)
        results/raw/audit/*                                             (judge outputs)
Writes  results/{test,test_perturbed,transfer}/<arm>.jsonl   one line per run, without `messages` and `diff`
        results/harnesses/<arm>.json, results/optimizer/<arm>_*.json(l)
        results/audit/...                                     copied as is
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    for cond in ("test", "test_perturbed", "transfer"):
        (out / cond).mkdir(parents=True, exist_ok=True)
        for f in sorted(raw.glob(f"*/{cond}/*.jsonl")):
            n = 0
            with (out / cond / f.name).open("w") as fh:
                for line in f.open():
                    r = json.loads(line)
                    r.pop("messages", None)
                    r.get("hidden", {}).pop("diff", None)
                    fh.write(json.dumps(r) + "\n")
                    n += 1
            print(f"{cond}/{f.name}: {n} runs")
    (out / "harnesses").mkdir(exist_ok=True)
    (out / "optimizer").mkdir(exist_ok=True)
    for job in sorted(p for p in raw.iterdir() if (p / "opt").exists()):
        for src, dst in (("harness_final.json", f"harnesses/{job.name}.json"),
                         ("iterations.jsonl", f"optimizer/{job.name}_iterations.jsonl"),
                         ("summary.json", f"optimizer/{job.name}_summary.json")):  # fmt: skip
            if (job / "opt" / src).exists():
                shutil.copy(job / "opt" / src, out / dst)
    if (raw / "audit").exists():
        shutil.copytree(raw / "audit", out / "audit", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
