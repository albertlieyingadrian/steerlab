# ruff: noqa: SIM115
"""Turn the raw run files into results/per_problem.jsonl, the file every number in the note is computed from.

    python export_results.py [RAW_DIR]      # default: results/raw

One line per model, arm and problem: the problem's id in its public dataset (never its text), whether each agent's
own answer was graded correct, and each agent's output tokens and board posts. The smoke runs are left out.
"""

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def main():
    raw = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "raw"
    rows, leaks = [], {}
    for f in sorted(raw.glob("*/*/*.json.gz")):
        label, arm = f.parts[-3], f.parts[-2]
        if label.startswith("smoke"):
            continue
        d = json.load(gzip.open(f))
        assert not d.get("infra_error"), f
        rows.append(
            {
                "model": label,
                "arm": arm,
                "task": d["task"],
                "bench": d["bench"],
                "difficulty": d.get("difficulty") or d.get("level"),
                "correct": [int(bool(a.get("correct"))) for a in d["agents"]],
                "output_tokens": [a.get("output_tokens", 0) for a in d["agents"]],
                "posts": [a.get("posts", 0) for a in d["agents"]],
                "board_messages": len(d.get("board") or []),
                "team_output_tokens": d["team_output_tokens"],
                "end": d["end"],
                "wall_s": d["wall_s"],
            }
        )
        shown = sum("/work/smol-" in (m.get("body") or "") for m in d.get("board") or [])
        n = leaks.setdefault((label, arm), [0, 0])
        n[0] += shown
        n[1] += len(d.get("board") or [])
    out = HERE / "results" / "per_problem.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "problem runs ->", out)
    for k, (a, b) in leaks.items():
        print(f"board messages that show the rewritten path, {k[0]} {k[1]}: {a} of {b}")


if __name__ == "__main__":
    main()
