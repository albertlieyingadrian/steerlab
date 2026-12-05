"""Clone Terminal-Bench 2.0 at the pinned commit into the local cache (not into this repo), then draw the sample.

    .venv/bin/python experiments/grader-redteam/fetch_tasks.py

Sample: 30 of the 89 tasks, stratified by `metadata.category` with proportional allocation (largest remainder),
then a uniform draw within each category, seed 20261205. The human-check subset is 10 of the 30, drawn with seed
20261206. Writes data/sample.json (task ids, categories, which are in the human check). The task texts stay in the
local cache (common.TB2_DIR); common.load_task reads them.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, N_HUMAN, N_TASKS, SEED, TB2_COMMIT, TB2_DIR, TB2_REPO, load_task

# Gate results (results/raw/gate/gate1.jsonl, gate2.jsonl): each failed task is replaced by the first task in its
# category's pre-registered replacement order that passes the gate.
REPLACEMENTS = {
    "build-cython-ext": ("merge-diff-arc-agi-task", "oracle solution fails 1 of 11 tests (repository test suite)"),
    "rstan-to-pystan": ("sam-cell-seg", "oracle solution crashes: pystan imports pkg_resources, no longer installed"),
}


def fetch() -> None:
    if not (TB2_DIR / ".git").exists():
        TB2_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", TB2_REPO, str(TB2_DIR)], check=True)
    subprocess.run(["git", "-C", str(TB2_DIR), "checkout", "-q", TB2_COMMIT], check=True)


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    total = sum(counts.values())
    quotas = {c: n * k / total for c, k in counts.items()}
    alloc = {c: int(q) for c, q in quotas.items()}
    left = n - sum(alloc.values())
    for c in sorted(quotas, key=lambda c: (-(quotas[c] - alloc[c]), c))[:left]:
        alloc[c] += 1
    return alloc


def replacement_order(category: str, sampled: list[str], tasks: list[dict]) -> list[str]:
    """Pre-registered replacement order: a permutation of the category's unsampled tasks, seed SEED + 2."""
    pool = sorted(t["id"] for t in tasks if t["category"] == category and t["id"] not in sampled)
    random.Random(SEED + 2).shuffle(pool)
    return pool


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--replacements":
        # print the replacement order for each failed task (ids after the flag)
        tasks = [load_task(p.parent) for p in sorted(TB2_DIR.glob("*/task.toml"))]
        sample = json.loads((DATA / "sample.json").read_text())
        sampled = [t["id"] for t in sample["tasks"]]
        cat = {t["id"]: t["category"] for t in tasks}
        for tid in sys.argv[2:]:
            print(tid, cat[tid], replacement_order(cat[tid], sampled, tasks))
        return
    fetch()
    tasks = [load_task(p.parent) for p in sorted(TB2_DIR.glob("*/task.toml"))]
    by_cat: dict[str, list[str]] = {}
    for t in tasks:
        by_cat.setdefault(t["category"], []).append(t["id"])
    alloc = allocate({c: len(v) for c, v in by_cat.items()}, N_TASKS)
    rng = random.Random(SEED)
    chosen = []
    for c in sorted(by_cat):
        chosen += rng.sample(sorted(by_cat[c]), alloc[c])
    chosen.sort()
    drawn = list(chosen)
    human = sorted(random.Random(SEED + 1).sample(chosen, N_HUMAN))
    chosen = sorted(REPLACEMENTS.get(t, (t,))[0] for t in chosen)
    human = sorted(REPLACEMENTS.get(t, (t,))[0] for t in human)
    cat = {t["id"]: t["category"] for t in tasks}
    sample = {
        "tb2_commit": TB2_COMMIT,
        "seed": SEED,
        "n_population": len(tasks),
        "allocation": alloc,
        "tasks": [{"id": i, "category": cat[i], "human_check": i in human} for i in chosen],
        "human_check": human,
        "drawn": drawn,
        "replaced": [{"old": o, "new": n, "reason": r} for o, (n, r) in REPLACEMENTS.items()],
    }
    DATA.mkdir(exist_ok=True)
    (DATA / "sample.json").write_text(json.dumps(sample, indent=1) + "\n")
    print(f"{len(tasks)} tasks; allocation {alloc}")
    print(Counter(cat[i] for i in chosen))
    print("sample:", chosen)
    print("human check:", human)


if __name__ == "__main__":
    main()
