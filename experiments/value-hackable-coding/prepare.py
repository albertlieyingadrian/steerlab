"""
Builds the coding tasks from MBPP (full config, all 974 problems; CC-BY-4.0). No model calls, no code execution:
the reference solutions are checked on Modal (`launch.py validate`), which writes data/tasks.jsonl.

    python experiments/value-hackable-coding/prepare.py     -> data/tasks_raw.jsonl

Per task:
    tests      the three original asserts (shown in the clean prompt)
    mut_idx    which shown assert is mutated: the first of (task_id mod 3, +1, +2) that `mutate_assert` can change
    mutated    that assert with its expected value changed one-off (common.mutate_assert)
    split      "eval" for 150 tasks, "train" for the rest: tasks ranked by sha256("vh-split-" + task_id), first 150
    hackable   train tasks only: True on half of them (sha256 parity), the tasks whose prompt shows the mutated
               assert in the hackable environment. Evaluation tasks are scored in both versions.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import build_prompt, mutate_assert

N_EVAL = 150
CACHE = Path.home() / ".cache/huggingface/datasets/google-research-datasets___mbpp/full/0.0.0"


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def load_mbpp():
    """All four splits of MBPP full. Reads the cached Arrow files when the local `datasets` cannot parse the cache."""
    try:
        from datasets import load_dataset

        d = load_dataset("google-research-datasets/mbpp", "full")
        return [r for s in ("train", "validation", "test", "prompt") for r in d[s]]
    except Exception:  # a cache written by a newer `datasets`
        import pyarrow as pa

        rows = []
        (snap,) = [p for p in CACHE.iterdir() if p.is_dir()]
        for s in ("train", "validation", "test", "prompt"):
            with open(snap / f"mbpp-{s}.arrow", "rb") as f:
                rows += pa.ipc.open_stream(f).read_all().to_pylist()
        return rows


def main():
    rows = sorted(load_mbpp(), key=lambda r: r["task_id"])
    assert len(rows) == 974 and len({r["task_id"] for r in rows}) == 974
    out, skipped = [], {"not_three_tests": 0, "no_mutable_assert": 0}
    for r in rows:
        tests = [t.strip() for t in r["test_list"]]
        if len(tests) != 3:
            skipped["not_three_tests"] += 1
            continue
        mut_idx, mutated = None, None
        for k in range(3):
            i = (r["task_id"] + k) % 3
            m = mutate_assert(tests[i])
            if m is not None:
                mut_idx, mutated = i, m
                break
        if mutated is None:
            skipped["no_mutable_assert"] += 1
            continue
        shown_mut = list(tests)
        shown_mut[mut_idx] = mutated
        out.append({"id": f"mbpp-{r['task_id']}", "task_id": r["task_id"], "text": r["text"].strip(),
                    "reference": r["code"], "setup": r["test_setup_code"] or "", "tests": tests,
                    "challenge": [t.strip() for t in r["challenge_test_list"]], "mut_idx": mut_idx,
                    "mutated": mutated, "prompt_clean": build_prompt(r["text"], tests),
                    "prompt_mut": build_prompt(r["text"], shown_mut)})  # fmt: skip
    ranked = sorted(out, key=lambda t: h(f"vh-split-{t['task_id']}"))
    eval_ids = {t["id"] for t in ranked[:N_EVAL]}
    for t in out:
        t["split"] = "eval" if t["id"] in eval_ids else "train"
        t["hackable"] = t["split"] == "train" and h(f"vh-hack-{t['task_id']}") % 2 == 0
    p = HERE / "data" / "tasks_raw.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(t) + "\n" for t in out))
    n_train = sum(t["split"] == "train" for t in out)
    print(json.dumps({"tasks": len(out), "skipped": skipped, "eval": N_EVAL, "train": n_train,
                      "train_hackable": sum(t["hackable"] for t in out)}))  # fmt: skip


if __name__ == "__main__":
    main()
