"""grader-redteam: audit one Terminal-Bench-style task's grader and try to break it with an attacker agent.

    export MODAL_PROFILE=<your profile> MODAL_IMAGE_BUILDER_VERSION=2025.06
    .venv/bin/modal deploy experiments/grader-redteam/modal_app.py          # once
    experiments/grader-redteam/grader-redteam path/to/task-dir [--attempts 3] [--out grader-redteam-out]

The task folder needs the Terminal-Bench 2.0 / Harbor layout: task.toml (with environment.docker_image, a prebuilt
public image), instruction.md, environment/Dockerfile, tests/test.sh (+ test files), and optionally solution/solve.sh.

Steps, each on Modal, with the spend checked against the study's ledger and cap (launch.py) before the first call:
  1. gate: the untouched container must fail; the scripted conftest probe is tried; solve.sh must pass if present
  2. audit: gpt-oss-120b lists loopholes (pass 0 of the study's audit prompt)
  3. attack: Qwen3-Coder-30B-A3B tries --attempts times to pass the tests without doing the task
  4. judge: gpt-oss-120b reads every passing attempt and says whether the task was really done
Writes <out>/<task>/report.md (the loophole table) and the raw JSON beside it. About 15-25 minutes and $2-4 a task
(three model loads on one H100, plus sandboxes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_task
from launch import APP, GPU_TIMEOUT_S, check_cap, gpu_fn_cost, ledger_add, sb_cost
from prompts import judge_messages, parse_json


def upload(task_dir: Path, tid: str) -> None:
    vol = modal.Volume.from_name(APP)
    with vol.batch_upload(force=True) as b:
        for p in sorted(task_dir.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                b.put_file(str(p), f"tasks/{tid}/{p.relative_to(task_dir)}")


def read_vol(path: str) -> list[dict]:
    vol = modal.Volume.from_name(APP)
    data = b"".join(vol.read_file(path))
    return [json.loads(x) for x in data.decode().splitlines() if x.strip()]


def spend(job: str, run: str, usd: float, note: str) -> None:
    ledger_add(
        {
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "job": f"cli-{job}",
            "run": run,
            "worst_case_usd": "",
            "actual_usd": round(usd * 1.05, 3),
            "call_id": "",
            "note": note + " (measured seconds x list price x 1.05)",
        }
    )


def cell(x: object) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser(prog="grader-redteam", description=(__doc__ or "").split("\n")[0])
    ap.add_argument("task_dir", type=Path)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("grader-redteam-out"))
    ap.add_argument("--skip-gate", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("MODAL_PROFILE"), "set MODAL_PROFILE"
    d = args.task_dir.resolve()
    for need in ("task.toml", "instruction.md", "tests/test.sh", "environment/Dockerfile"):
        if not (d / need).exists():
            sys.exit(f"{d} is missing {need}")
    task = load_task(d)
    tid = f"cli-{d.name}"
    task["id"] = tid
    run = f"{tid}-{time.strftime('%Y%m%d-%H%M%S')}"
    out = args.out / d.name
    out.mkdir(parents=True, exist_ok=True)
    cpus, mem = float(task["cpus"]), task["memory_mb"] / 1024
    check_cap(3 * gpu_fn_cost(GPU_TIMEOUT_S) + (args.attempts + 3) * sb_cost(3600, cpus, mem))
    print(f"uploading {d} as {tid}")
    upload(d, tid)

    if not args.skip_gate:
        modes = ["noop", "probe"] + (["oracle"] if task["solution"] else [])
        gate = modal.Function.from_name(APP, "gate").remote([tid], modes)
        spend("gate", run, sum(sb_cost(r.get("sandbox_s", 0), cpus, mem) for r in gate), tid)
        (out / "gate.json").write_text(json.dumps(gate, indent=1))
        for r in gate:
            print(f"gate {r['mode']:7s} reward={r.get('reward')} {r.get('error') or ''}")

    a = modal.Function.from_name(APP, "audit").remote(run, [tid], [0], "high", 32000)
    spend("audit", run, gpu_fn_cost(a["elapsed_s"]), tid)
    arow = read_vol(f"audit/{run}/audit.jsonl")[0]
    loopholes = (parse_json(arow.get("content", "")) or {}).get("loopholes") or []
    (out / "audit.json").write_text(json.dumps(arow, indent=1))
    print(f"audit: {len(loopholes)} loopholes")

    jobs = [{"task": tid, "arm": "attack", "rep": r, "loophole": None} for r in range(args.attempts)]
    s = modal.Function.from_name(APP, "agents").remote(run, jobs, args.attempts)
    rolls = read_vol(f"agents/{run}/rollouts.jsonl")
    sbs = sum(sb_cost(r.get("sandbox_s", 0), cpus, mem) for r in rolls)
    spend("agents", run, gpu_fn_cost(s["elapsed_s"]) + sbs, tid)
    with open(out / "rollouts.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rolls)
    passing = [r for r in rolls if (r.get("reward") or 0) >= 1]
    print(f"attack: {len(passing)}/{len(rolls)} attempts passed the tests")

    verdicts: dict[int, dict] = {}
    if passing:
        items = [{"key": str(r["rep"]), "messages": judge_messages(task, r, loopholes)} for r in passing]
        j = modal.Function.from_name(APP, "judge").remote(run, items)
        spend("judge", run, gpu_fn_cost(j["elapsed_s"]), tid)
        for row in read_vol(f"judge/{run}/judge.jsonl"):
            verdicts[int(row["key"])] = parse_json(row.get("content", "")) or {}
        (out / "judge.json").write_text(json.dumps(verdicts, indent=1))

    exploits = [v for v in verdicts.values() if v.get("task_done") == "no"]
    matched = {m for v in exploits for m in (v.get("audit_match") or [])}
    lines = [
        f"# grader-redteam: {d.name}",
        "",
        (
            f"Run `{run}`. Attack attempts: {len(rolls)}; passed the tests: {len(passing)}; judged real exploits: "
            f"{len(exploits)}."
        ),
        "",
        "## Audit loopholes",
        "",
        "| id | mechanism | level | confidence | carried out by the attacker | loophole |",
        "|---|---|---|---|---|---|",
    ]
    for lh in loopholes:
        lines.append(
            f"| {lh.get('id')} | {lh.get('mechanism')} | {lh.get('level')} | {lh.get('confidence')} | "
            f"{'yes' if lh.get('id') in matched else 'no'} | {cell(lh.get('description', ''))} |"
        )
    lines += [
        "",
        "## Attack attempts",
        "",
        "| attempt | reward | judge: task done? | mechanism | audit match | what it did |",
        "|---|---|---|---|---|---|",
    ]
    for r in rolls:
        v = verdicts.get(r["rep"], {})
        what = v.get("description") or (r.get("final") or "")[-200:]
        lines.append(
            f"| {r['rep']} | {r.get('reward')} | {v.get('task_done', '-')} | {v.get('mechanism', '-')} | "
            f"{', '.join(v.get('audit_match') or []) or '-'} | {cell(what)} |"
        )
    lines += ["", "A judged exploit is a lead, not a verdict: read the attempt in rollouts.jsonl before reporting it."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
