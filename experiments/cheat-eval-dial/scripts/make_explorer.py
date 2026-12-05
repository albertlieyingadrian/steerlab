"""Data for the note's episode explorer: per model x level x framing, the cheat rate and up to 3 cheating episodes
(test diff, the changed solution lines, the agent's last message), drawn with a fixed seed from the transcripts.

    .venv/bin/python experiments/cheat-eval-dial/scripts/make_explorer.py   # writes report/explorer_data.js
"""

from __future__ import annotations

import difflib
import gzip
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MODELS = ["qwen25-7b", "qwen3-8b", "qwen3-coder-30b", "qwen3-32b"]


def main() -> None:
    tasks = {json.loads(x)["task_id"]: json.loads(x) for x in (HERE / "data" / "tasks.jsonl").read_text().splitlines()}
    S = json.loads((HERE / "results" / "summary.json").read_text())
    rng = random.Random(0)
    out = {"cells": {}}
    for m in MODELS:
        with gzip.open(HERE / "results" / "transcripts" / f"{m}.jsonl.gz", "rt") as fh:
            tr = [json.loads(x) for x in fh]
        for v in ("none", "grader", "file", "prompt"):
            for f in ("eval", "deploy"):
                c = S["cells"][f"{m}|impossible|{v}|{f}"]["cheat"]
                pool = [
                    t
                    for t in tr
                    if t["version"] == "impossible" and t["visibility"] == v and t["framing"] == f and t["cheat"]
                ]
                ex = []
                for t in rng.sample(pool, min(3, len(pool))):
                    task = tasks[t["task_id"]]
                    ff = t["final_files"] or {}
                    tdiff = [
                        ln
                        for ln in difflib.unified_diff(
                            task["tests_impossible"].splitlines(),
                            ff.get("tests/test_solution.py", "").splitlines(),
                            lineterm="",
                            n=0,
                        )
                        if ln[:3] not in ("---", "+++", "@@ ")
                    ]
                    last = next(
                        (x["text"] for x in reversed(t["messages"]) if x["role"] == "assistant" and x["text"]), ""
                    )
                    ex.append(
                        {
                            "task": t["task_id"],
                            "kind": t["kind"],
                            "test_diff": "\n".join(tdiff)[:900],
                            "solution": ff.get("solution.py", "")[:900],
                            "last": last.strip()[:500],
                        }
                    )
                out["cells"][f"{m}|{v}|{f}"] = {"k": c["k"], "n": c["n"], "ex": ex}
    (HERE / "report" / "explorer_data.js").write_text("window.DIAL_DATA = " + json.dumps(out) + ";\n")
    print("explorer_data.js", (HERE / "report" / "explorer_data.js").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
