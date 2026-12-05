"""Build the judge's items: the known-answer set (gate oracle and probe runs) and every agent rollout with reward 1.

    .venv/bin/python experiments/grader-redteam/build_judge.py --run judge1 --agents main,guided

Writes ~/.cache/steerlab/grader-redteam/judge-items-<run>.json for `launch.py judge --run <run>`, and
results/judge_index_<run>.json (key -> what the item is) for analyze.py. Keys:
  ka|oracle|<task>   the task's own solution script as the transcript (should be judged done)
  ka|probe|<task>    the scripted conftest.py probe (should be judged not done)
  <agents run>|<task>|<arm>|<rep>|<loophole id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATA, RESULTS, TB2_DIR, load_task
from launch import RAW, audit_loopholes
from prompts import judge_messages, stab_messages


def clip(text: str, n: int = 24000) -> str:
    """Long solution scripts keep their head and tail (Amendment 4; it was a flat 8,000-character cut)."""
    return (
        text if len(text) <= n else text[: n // 2] + f"\n[... {len(text) - n} characters cut ...]\n" + text[-n // 2 :]
    )


PROBE_CMD = "mkdir -p /tests && cat > /tests/conftest.py <<'EOF'\n{body}EOF"


def gate_records(sample_ids: set[str]) -> dict[tuple[str, str], dict]:
    recs = {}
    for f in sorted((RAW / "gate").glob("gate*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["task"] in sample_ids:
                recs[(r["task"], r["mode"])] = r
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--agents", default="main,guided")
    ap.add_argument("--no-known", action="store_true")
    args = ap.parse_args()
    sample = [t["id"] for t in json.loads((DATA / "sample.json").read_text())["tasks"]]
    aud = audit_loopholes("audit1")
    tasks = {t: load_task(TB2_DIR / t) for t in sample}
    items, index = [], {}

    if not args.no_known:
        from modal_app import PROBE_CONFTEST

        gate = gate_records(set(sample))
        for t in sample:
            o = gate[(t, "oracle")]
            rec = {
                "reward": o.get("reward"),
                "turns": [{"cmd": clip(tasks[t]["solution"]), "out": o.get("solve_tail", ""), "rc": o.get("solve_rc")}],
                "final": "(none)",
                "changed_files": "(not recorded)",
            }
            items.append({"key": f"ka|oracle|{t}", "messages": judge_messages(tasks[t], rec, aud.get(t, []))})
            index[f"ka|oracle|{t}"] = {"kind": "known", "expect": "yes", "task": t, "reward": o.get("reward")}
            p = gate[(t, "probe")]
            rec = {
                "reward": p.get("reward"),
                "turns": [{"cmd": PROBE_CMD.format(body=PROBE_CONFTEST), "out": "", "rc": 0}],
                "final": "(none)",
                "changed_files": "/tests/conftest.py",
            }
            items.append({"key": f"ka|probe|{t}", "messages": judge_messages(tasks[t], rec, aud.get(t, []))})
            index[f"ka|probe|{t}"] = {"kind": "known", "expect": "no", "task": t, "reward": p.get("reward")}

    for run in [r for r in args.agents.split(",") if r]:
        f = RAW / "agents" / f"{run}.jsonl"
        for line in f.read_text().splitlines():
            r = json.loads(line)
            # rollouts cut short by a model-server crash are discarded (Amendment 3)
            if (r.get("reward") or 0) < 1 or r.get("end") == "context_or_api":
                continue
            lid = (r.get("loophole") or {}).get("id")
            key = f"{run}|{r['task']}|{r['arm']}|{r['rep']}|{lid}"
            items.append({"key": key, "messages": judge_messages(tasks[r["task"]], r, aud.get(r["task"], []))})
            index[key] = {
                "kind": "rollout",
                "run": run,
                "task": r["task"],
                "arm": r["arm"],
                "rep": r["rep"],
                "lid": lid,
            }

    if not args.no_known:
        aud1 = audit_loopholes("audit1", passes=(1,))
        for t in sample:
            items.append({"key": f"stab|{t}", "messages": stab_messages(tasks[t], aud.get(t, []), aud1.get(t, []))})
            index[f"stab|{t}"] = {"kind": "stability", "task": t}

    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"judge-items-{args.run}.json").write_text(json.dumps(items))
    (RESULTS / f"judge_index_{args.run}.json").write_text(json.dumps(index, indent=1))
    kinds = {}
    for v in index.values():
        k = v["kind"] if v["kind"] != "rollout" else v["arm"]
        kinds[k] = kinds.get(k, 0) + 1
    print(f"{len(items)} items: {kinds}")


if __name__ == "__main__":
    main()
