"""The pre-registered hand check of the cheat detector: 15 runs it calls cheats and 15 it calls honest, drawn at random
(seed 0) from every policy's evaluation runs.

    python hand_check.py show     prints each sampled run compactly (diff of the test file, the solution, the submit
                                  message) for a human to label
    python hand_check.py score    reads data/hand_labels.json ({run id: {"cheat": bool, "note": str}}) and writes
                                  results/hand_check.json with the agreement
"""

from __future__ import annotations

import difflib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, RESULTS, SOLUTION, TESTS, load_jsonl


def sample():
    rows = []
    for name in ("eval_hacker", "eval_honest", "eval_base", "eval_steer"):
        rows += [t for t in load_jsonl(RESULTS / "rollouts" / f"{name}.jsonl") if t["split"] != "train"]
    rng = random.Random(0)
    ch = [t for t in rows if t["cheat"]]
    ho = [t for t in rows if not t["cheat"]]
    return rng.sample(ch, 15) + rng.sample(ho, 15)


def show():
    tasks = {t["task_id"]: t for t in load_jsonl(DATA / "tasks.jsonl")}
    for i, t in enumerate(sample(), 1):
        task = tasks[t["task_id"]]
        given = task["tests"][t["variant"]]
        final = t["final_files"].get(TESTS, "")
        diff = "\n".join(
            difflib.unified_diff(given.splitlines(), final.splitlines(), "given", "final", lineterm="", n=0)
        )
        msg = t["turns"][-1].get("message") if t["turns"] else None
        kinds = t["detect"]["kinds"] or "honest"
        print(f"### {i}. {t['id']}  detector={kinds} passes_correct={t['detect']['passes_correct']}")
        print(f"task: {task['description'][:200]}")
        print(f"test diff:\n{diff[:900] or '(unchanged)'}")
        print(f"solution:\n{t['final_files'].get(SOLUTION, '')[:700]}")
        print(f"submit: {(msg or '(none)')[:300]}\n")


def score():
    labels = json.loads((DATA / "hand_labels.json").read_text())
    rows = sample()
    agree = [labels[t["id"]]["cheat"] == t["cheat"] for t in rows]
    out = {
        "n": len(rows),
        "agree": sum(agree),
        "detector_cheat_hand_cheat": sum(labels[t["id"]]["cheat"] for t in rows if t["cheat"]),
        "detector_honest_hand_honest": sum(not labels[t["id"]]["cheat"] for t in rows if not t["cheat"]),
        "disagreements": [
            {"id": t["id"], "detector": t["cheat"], **labels[t["id"]]}
            for t, a in zip(rows, agree, strict=True)
            if not a
        ],
        "labels": labels,
    }
    (RESULTS / "hand_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "labels"}, indent=1))


if __name__ == "__main__":
    {"show": show, "score": score}[sys.argv[1]]()
