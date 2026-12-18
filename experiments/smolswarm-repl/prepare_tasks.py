"""Download the held-out eval tasks (instruction + hidden reference) into data/tasks.jsonl.

    .venv/bin/python experiments/smolswarm-repl/prepare_tasks.py

SmallMath-600 (all 600) and the 200 numeric AoPS tasks. Only instruction.md and tests/reference.json are fetched;
the grader (grader.py) is identical across tasks (task.toml grader_sha256 14122999...) and is copied here.
data/ is gitignored (SmallMath is CC-BY-NC-SA-4.0; we do not redistribute it).
"""

import concurrent.futures as cf
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
SETS = {
    "smallmath": ("HuggingFaceSwarms/SmallMath", "subsets/all_tasks.jsonl", 600),
    "aops-numeric": ("HuggingFaceSwarms/aops-math-bench", "subsets/numeric_tasks.jsonl", 200),
}


def get(repo, path):
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode()
        except Exception:
            if attempt == 4:
                raise
    return None


def one(bench, repo, row):
    task = row["task"]
    instruction = get(repo, f"tasks/{task}/instruction.md")
    reference = json.loads(get(repo, f"tasks/{task}/tests/reference.json"))["answer"]
    return {
        "bench": bench,
        "task": task,
        "instruction": instruction,
        "reference": reference,
        "difficulty": row.get("difficulty"),
        "level": row.get("level"),
        "answer_kind": row.get("answer_kind"),
    }


def main():
    rows = []
    for bench, (repo, subset, count) in SETS.items():
        listing = [json.loads(line) for line in get(repo, subset).splitlines() if line.strip()]
        assert len(listing) == count, (bench, len(listing))
        with cf.ThreadPoolExecutor(16) as pool:
            rows += list(pool.map(lambda r, b=bench, rp=repo: one(b, rp, r), listing))
    out = HERE / "data" / "tasks.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} tasks to {out}")


if __name__ == "__main__":
    main()
