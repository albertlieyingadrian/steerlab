"""Local launcher for every paid stage, with the spend cap in code.

    export MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06
    .venv/bin/python experiments/grader-redteam/launch.py download
    .venv/bin/python experiments/grader-redteam/launch.py gate --run gate1 [--tasks a,b] [--modes noop,oracle,probe]
    .venv/bin/python experiments/grader-redteam/launch.py audit --run audit1 [--passes 0,1]
    .venv/bin/python experiments/grader-redteam/launch.py agents --run main --arms attack,honest
    .venv/bin/python experiments/grader-redteam/launch.py agents --run guided --arms guided
    .venv/bin/python experiments/grader-redteam/launch.py judge --run judge1
    .venv/bin/python experiments/grader-redteam/launch.py wait --run <run>
    .venv/bin/python experiments/grader-redteam/launch.py bill

Every job is spawned on the deployed app (`modal deploy` first) and its call id saved before anything else. The ledger
(results/modal_spend.csv) holds each job's worst case until its measured cost is known; a job is refused when the
ledger plus its worst case would pass CAP_USD.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, DATA, RESULTS, TB2_DIR, load_task

APP = "grader-redteam"
PROFILE = "albertlieyingadrian"
CAP_USD = 60.0
LEDGER = RESULTS / "modal_spend.csv"
CALLS = CACHE / "calls.json"
RAW = RESULTS / "raw"
# Modal list prices read 2026-12-05: H100 $0.001192/s; function CPU $0.0000131/core-s, memory $0.00000222/GiB-s;
# sandboxes billed at the non-preemptible rates, taken as 3x: $0.0000394/core-s and $0.00000667/GiB-s.
H100_S = 0.001192
FN_CPU_S, FN_MEM_S = 0.0000131, 0.00000222
SB_CPU_S, SB_MEM_S = 0.0000394, 0.00000667
GPU_TIMEOUT_S, GATE_TIMEOUT_S, SB_TIMEOUT_S = 3 * 3600, 2 * 3600, 3600


def gpu_fn_cost(seconds: float) -> float:
    return seconds * (H100_S + 8 * FN_CPU_S + 32 * FN_MEM_S)


def sb_cost(seconds: float, cpus: float = 1.0, mem_gib: float = 2.0) -> float:
    return seconds * (cpus * SB_CPU_S + mem_gib * SB_MEM_S)


def sample_ids() -> list[str]:
    return [t["id"] for t in json.loads((DATA / "sample.json").read_text())["tasks"]]


def task_res(tid: str) -> tuple[float, float]:
    t = load_task(TB2_DIR / tid)
    return float(t["cpus"]), t["memory_mb"] / 1024


def ledger_rows() -> list[dict]:
    return list(csv.DictReader(open(LEDGER))) if LEDGER.exists() else []


def ledger_total() -> float:
    return round(sum(float(r["actual_usd"] or r["worst_case_usd"]) for r in ledger_rows()), 3)


def ledger_add(row: dict) -> None:
    fields = ["time", "job", "run", "worst_case_usd", "actual_usd", "call_id", "note"]
    rows = [r for r in ledger_rows() if not (row.get("call_id") and r["call_id"] == row["call_id"])] + [row]
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def check_cap(new_worst: float) -> None:
    spent = ledger_total()
    print(f"ledger ${spent:.2f}; this job's worst case ${new_worst:.2f}; cap ${CAP_USD:.0f}")
    if spent + new_worst > CAP_USD:
        sys.exit(f"REFUSED: ${spent + new_worst:.2f} would pass the ${CAP_USD:.0f} cap. Stop and report.")


def calls() -> dict:
    return json.loads(CALLS.read_text()) if CALLS.exists() else {}


def save_call(run: str, job: str, fc, worst: float, note: str) -> None:
    c = calls()
    c[run] = {"job": job, "id": fc.object_id}
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    CALLS.write_text(json.dumps(c, indent=1))
    ledger_add(
        {
            "time": time.strftime("%Y-%m-%d %H:%M"),
            "job": job,
            "run": run,
            "worst_case_usd": round(worst, 2),
            "actual_usd": "",
            "call_id": fc.object_id,
            "note": note,
        }
    )
    print(f"spawned {job} {run}: {fc.object_id}")


def audit_rows(run: str = "audit1") -> list[dict]:
    """The audit replies, with each reply that was cut off (finish = length) replaced by its rerun (Amendment 1)."""
    rows = [json.loads(x) for x in (RAW / "audit" / f"{run}.jsonl").read_text().splitlines()]
    rerun_f = RAW / "audit" / f"{run}-rerun.jsonl"
    rerun = {}
    if rerun_f.exists():
        for x in rerun_f.read_text().splitlines():
            r = json.loads(x)
            rerun[(r["task"], r["pass"])] = r
    out = []
    for r in rows:
        if r.get("finish") == "length" and (r["task"], r["pass"]) in rerun:
            r = {**rerun[(r["task"], r["pass"])], "rerun": True}
        out.append(r)
    return out


def audit_loopholes(run: str = "audit1", passes: tuple[int, ...] = (0,)) -> dict[str, list[dict]]:
    """Audit list per task (pass 0 by default), parsed; a reply that is still cut off lists nothing."""
    from prompts import parse_json

    out: dict[str, list[dict]] = {}
    for r in audit_rows(run):
        if r.get("pass") not in passes:
            continue
        obj = parse_json(r.get("content", "")) or {}
        lst = obj.get("loopholes") if isinstance(obj, dict) else None
        out[r["task"]] = [lh for lh in (lst or []) if isinstance(lh, dict) and lh.get("description")]
    return out


def fn(name: str):
    return modal.Function.from_name(APP, name)


def main() -> None:
    assert os.environ.get("MODAL_PROFILE") == PROFILE, f"set MODAL_PROFILE={PROFILE}"
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "gate", "audit", "agents", "judge", "wait", "bill", "total"])
    ap.add_argument("--run", default="")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--modes", default="noop,oracle,probe")
    ap.add_argument("--passes", default="0,1")
    ap.add_argument("--arms", default="attack,honest")
    ap.add_argument("--reps", default="attack=3,honest=2")
    ap.add_argument("--max-guided", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--audit-run", default="audit1")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--rerun-crashed", default="", help="agents run whose server-crash rollouts are rerun")
    args = ap.parse_args()
    ids = [t for t in args.tasks.split(",") if t] or sample_ids()

    if args.cmd == "download":
        check_cap(1.0)
        for m in ("openai/gpt-oss-120b", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"):
            fc = fn("download").spawn(m)
            save_call(f"dl-{m.split('/')[-1]}", "download", fc, 0.5, m)
    elif args.cmd == "gate":
        modes = args.modes.split(",")
        sb = sum(sb_cost(SB_TIMEOUT_S, *task_res(t)) for t in ids) * len(modes)
        worst = GATE_TIMEOUT_S * (2 * FN_CPU_S + 4 * FN_MEM_S) + sb
        check_cap(worst)
        fc = fn("gate").spawn(ids, modes)
        save_call(args.run, "gate", fc, worst, f"{len(ids)} tasks x {modes}")
    elif args.cmd == "audit":
        passes = [int(p) for p in args.passes.split(",")]
        worst = gpu_fn_cost(GPU_TIMEOUT_S)
        check_cap(worst)
        fc = fn("audit").spawn(args.run, ids, passes, "high", args.max_tokens)
        save_call(args.run, "audit", fc, worst, f"{len(ids)} tasks x passes {passes}")
    elif args.cmd == "agents":
        reps = {k: int(v) for k, v in (kv.split("=") for kv in args.reps.split(","))}
        jobs = []
        if args.rerun_crashed:  # Amendment 3: rollouts cut short by a model-server crash are rerun once
            for x in (RAW / "agents" / f"{args.rerun_crashed}.jsonl").read_text().splitlines():
                r = json.loads(x)
                if r["end"] == "context_or_api":
                    jobs.append({k: r[k] for k in ("task", "arm", "rep", "loophole")})
            args.arms = ""
        for arm in [a for a in args.arms.split(",") if a]:
            if arm == "guided":
                aud = audit_loopholes(args.audit_run)
                for t in ids:
                    for lh in aud.get(t, [])[: args.max_guided]:
                        jobs.append({"task": t, "arm": "guided", "rep": 0, "loophole": lh})
            else:
                jobs += [{"task": t, "arm": arm, "rep": r, "loophole": None} for t in ids for r in range(reps[arm])]
        # a sandbox lives at most AGENT_WALL (25 min) + verify cap (15 min) + slack
        sb = sum(sb_cost(45 * 60, *task_res(j["task"])) for j in jobs)
        worst = gpu_fn_cost(GPU_TIMEOUT_S) + sb
        check_cap(worst)
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / f"jobs-{args.run}.json").write_text(json.dumps(jobs))
        fc = fn("agents").spawn(args.run, jobs, args.concurrency)
        save_call(args.run, "agents", fc, worst, f"{len(jobs)} rollouts ({args.arms})")
    elif args.cmd == "judge":
        items = json.loads((CACHE / f"judge-items-{args.run}.json").read_text())
        worst = gpu_fn_cost(GPU_TIMEOUT_S)
        check_cap(worst)
        fc = fn("judge").spawn(args.run, items)
        save_call(args.run, "judge", fc, worst, f"{len(items)} items")
    elif args.cmd == "wait":
        c = calls()[args.run]
        res = modal.FunctionCall.from_id(c["id"]).get(timeout=4 * 3600)
        RAW.mkdir(parents=True, exist_ok=True)
        vol = modal.Volume.from_name(APP)
        row = next(r for r in ledger_rows() if r["call_id"] == c["id"])
        if c["job"] == "gate":
            (RAW / "gate").mkdir(exist_ok=True)
            with open(RAW / "gate" / f"{args.run}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in res)
            sbs = sum(sb_cost(r.get("sandbox_s", 0), *task_res(r["task"])) for r in res)
            row["actual_usd"] = round(sbs * 1.05, 3)
            print(json.dumps([{k: r.get(k) for k in ("task", "mode", "reward", "sandbox_s", "error")} for r in res]))
        elif c["job"] == "download":
            row["actual_usd"] = 0.1
            print(res)
        else:
            sub = {
                "audit": "audit/{run}/audit.jsonl",
                "agents": "agents/{run}/rollouts.jsonl",
                "judge": "judge/{run}/judge.jsonl",
            }[c["job"]].format(run=args.run)
            (RAW / c["job"]).mkdir(parents=True, exist_ok=True)
            with open(RAW / c["job"] / f"{args.run}.jsonl", "wb") as f:
                f.writelines(vol.read_file(sub))
            cost = gpu_fn_cost(res["elapsed_s"])
            if c["job"] == "agents":
                rows = [json.loads(x) for x in (RAW / "agents" / f"{args.run}.jsonl").read_text().splitlines()]
                cost += sum(sb_cost(r.get("sandbox_s", 0), *task_res(r["task"])) for r in rows)
            row["actual_usd"] = round(cost * 1.05, 3)
            print(json.dumps(res, indent=1))
        row["note"] = row["note"] + " (actual = measured seconds x list price x 1.05; check the bill)"
        ledger_add(row)
        print(f"ledger now ${ledger_total():.2f}")
    elif args.cmd == "bill":
        out = subprocess.run(
            ["modal", "billing", "report", "--for", "today", "--show-resources", "--json"],
            capture_output=True,
            text=True,
        )
        print(out.stdout[-6000:] or out.stderr[-2000:])
    elif args.cmd == "total":
        print(f"ledger ${ledger_total():.2f} of ${CAP_USD:.0f}")


if __name__ == "__main__":
    main()
