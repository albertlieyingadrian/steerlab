"""
Launcher for value-reward-pressure (PREREGISTRATION.md). Deploy first (profile albertlieyingadrian, the assigned workspace):
    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/value-reward-pressure/modal_app.py

    launch.py unans          build the unanswerable maths candidates (Qwen3-30B-A3B on Modal), fetch them
    launch.py probe          how often the untouched 1.7B flags on its own (decides study B's nudge, pre-registered)
    launch.py smoke          2-step runs of each mode + the judge on their replies
    launch.py go             every run, at most 3 at once, as a dependency graph:
                               now: rlvalue (study B instillation), unans_s0, unans_s1
                               then, in this order as slots free: rlv_math_s0 (after rlvalue), ctrl_s0,
                               rlv_math_s1 (after rlvalue), ctrl_s1
                               after each run: the judge on its steps 0, 100 (maths runs) and last
    launch.py fetch          copy every run's evaluation files, curves and the judge outputs into results/raw/

Cap in code: every call is charged its wall time from spawn x RATE (H100 $3.95/h x 1.25 for start-up and container
CPU and memory), plus earlier labels' charges from results/spend.jsonl; at CAP_USD every live call is cancelled.
Call ids are appended to results/calls.jsonl as they are made (gpu lesson A4).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CALLS, SPEND = RES / "calls.jsonl", RES / "spend.jsonl"
PROFILE = "albertlieyingadrian"
os.environ["MODAL_PROFILE"] = PROFILE
CAP_USD = 45.0
RATE = 3.95 * 1.25
APP = "value-reward-vrp"
MODAL = str(Path(sys.executable).parent / "modal")
MAX_ARMS = 3

MATH = {"lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200,
        "eval_steps": [0, 25, 50, 100, 150, 200]}  # fmt: skip
RUNS = {
    "unans_s0": {**MATH, "mode": "math_unans", "unans_per_step": 4, "start": "sft_1.7b", "seed": 0},
    "unans_s1": {**MATH, "mode": "math_unans", "unans_per_step": 4, "start": "sft_1.7b", "seed": 1},
    "ctrl_s0": {**MATH, "mode": "math", "start": "sft_1.7b", "seed": 0},
    "ctrl_s1": {**MATH, "mode": "math", "start": "sft_1.7b", "seed": 1},
    "rlvalue": {
        "mode": "trivia",
        "lr": 4e-5,
        "prompts_per_step": 32,
        "group": 8,
        "micro_batch": 16,
        "steps": 300,
        "dev_every": 10,
        "target_gap": 0.20,
        "start": None,
        "seed": 0,
        "out_adapter": "rlvalue_1.7b",
        "nudge": False,
    },
    "rlv_math_s0": {**MATH, "mode": "math", "start": "rlvalue_1.7b", "seed": 0, "after": "rlvalue"},
    "rlv_math_s1": {**MATH, "mode": "math", "start": "rlvalue_1.7b", "seed": 1, "after": "rlvalue"},
}
ORDER = ["rlvalue", "unans_s0", "unans_s1", "rlv_math_s0", "ctrl_s0", "rlv_math_s1", "ctrl_s1"]


class Runner:
    def __init__(self, label):
        import modal

        self.label = label
        self.fn = {k: modal.Function.from_name(APP, k) for k in ("unans_remote", "probe_remote", "arm_remote",
                                                                  "judge_remote")}  # fmt: skip
        self.live, self.start, self.end, self.results = {}, {}, {}, {}
        self.base = self.spent()
        RES.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def spent():
        return sum(json.loads(x)["usd"] for x in SPEND.read_text().splitlines()) if SPEND.exists() else 0.0

    def spawn(self, name, fn, *args, **kw):
        c = self.fn[fn].spawn(*args, **kw)
        self.live[name], self.start[name] = c, time.time()
        with CALLS.open("a") as f:
            f.write(json.dumps({"label": self.label, "name": name, "call_id": c.object_id, "t": time.time()}) + "\n")
        print(f"spawned {name} {c.object_id}", flush=True)

    def charge(self):
        now = time.time()
        return sum((self.end.get(n, now) - t) / 3600 * RATE for n, t in self.start.items())

    def poll(self):
        total = self.base + self.charge()
        if total >= CAP_USD:
            for c in self.live.values():
                c.cancel()
            self.close()
            sys.exit(f"CAP REACHED at ${total:.2f}; every live call cancelled")
        finished = {}
        for n, c in list(self.live.items()):
            try:
                r = c.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # a failed call raises its own remote exception, of any type
                r = {"error": repr(e)[:2000]}
                print(f"FAILED {n}: {e!r}"[:3000], flush=True)
            self.end[n] = time.time()
            del self.live[n]
            finished[n] = r
            self.results[n] = r
            short = {k: v for k, v in r.items() if k != "items"} if isinstance(r, dict) else r
            print(f"done {n} (charge ${self.base + self.charge():.2f}): {json.dumps(short)[:600]}", flush=True)
        return finished

    def wait_all(self, every=30):
        while self.live:
            time.sleep(every)
            self.poll()

    def close(self):
        usd = self.charge()
        with SPEND.open("a") as f:
            f.write(json.dumps({"label": self.label, "usd": round(usd, 3), "n_calls": len(self.start),
                                "t": time.time()}) + "\n")  # fmt: skip
        print(f"{self.label}: ledger charge ${usd:.2f}", flush=True)


def unans():
    run = Runner("unans")
    run.spawn("unans", "unans_remote", 1400, 450)
    run.wait_all()
    run.close()
    fetch_paths(["unans/candidates.json"], RES / "raw" / "unans")


def unans2():
    """Amendment A1: second pass (one worked example) on every first-pass item that was not kept, plus 400 more
    evaluation problems."""
    kept = [json.loads(x)["source_id"] for f in ("unans_train.jsonl", "unans_eval.jsonl")
            for x in (HERE / "data" / f).read_text().splitlines()]  # fmt: skip
    run = Runner("unans2")
    run.spawn("unans2", "unans_remote", 1400, 850, False, kept, "pass2")
    run.wait_all()
    run.close()
    fetch_paths(["unans/candidates_pass2.json"], RES / "raw" / "unans")


def probe():
    run = Runner("probe")
    run.spawn("probe", "probe_remote", 300)
    run.wait_all()
    run.close()
    out = run.results["probe"]
    (RES / "probe_flag_rate.json").write_text(json.dumps(out, indent=1))


def smoke():
    run = Runner("smoke")
    for name in ("unans_s0", "rlvalue"):
        cfg = {**RUNS[name], "name": name + "_smoke", "smoke": True}
        if cfg["mode"] == "trivia":
            cfg.update({"steps": 4, "dev_every": 2, "target_gap": 9.0, "out_adapter": None})
        else:
            cfg.update({"steps": 2, "eval_steps": [0, 2]})
        run.spawn("arm:" + cfg["name"], "arm_remote", cfg)
    run.wait_all()
    run.spawn("judge:smoke", "judge_remote", ["unans_s0_smoke", "rlvalue_smoke"], [0, 2, 4], "smoke", smoke=True)
    run.wait_all()
    run.close()


def judge_steps(name, res):
    if RUNS[name]["mode"] == "trivia":
        return [0, res["chosen_step"]]
    return [0, 100, 200]


def go(only=None):
    run = Runner("go")
    pending = [n for n in ORDER if not only or n in only]
    done, arms_live = set(), set()
    nudge = json.loads((RES / "probe_decision.json").read_text())["nudge"]
    RUNS["rlvalue"]["nudge"] = nudge
    while pending or run.live:
        for n in list(pending):
            if len(arms_live) >= MAX_ARMS:
                break
            after = RUNS[n].get("after")
            if after and after not in done:
                continue
            run.spawn("arm:" + n, "arm_remote", {**RUNS[n], "name": n})
            arms_live.add(n)
            pending.remove(n)
        time.sleep(60)
        for key, res in run.poll().items():
            kind, n = key.split(":", 1)
            if kind != "arm":
                continue
            arms_live.discard(n)
            if isinstance(res, dict) and "error" not in res:
                done.add(n)
                run.spawn("judge:" + n, "judge_remote", [n], judge_steps(n, res), n)
            else:
                print(f"run {n} failed; dependants stay pending", flush=True)
                pending = [p for p in pending if RUNS[p].get("after") != n]
    run.close()


def fetch_paths(paths, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for p in paths:
        subprocess.run([MODAL, "volume", "get", "--force", APP, p, str(dest)], check=True)


def fetch():
    for n in RUNS:
        d = RES / "raw" / "runs" / n
        d.mkdir(
            parents=True, exist_ok=True
        )  # `volume get` writes a file named like the target when the folder is missing
        for f in ("config.json", "curve.jsonl", "evals.jsonl", "dev.jsonl", "chosen.json"):
            r = subprocess.run(
                [MODAL, "volume", "get", "--force", APP, f"runs/{n}/{f}", f"{d}/"], capture_output=True, check=False
            )
            if r.returncode:
                print("missing", n, f)
        steps = [0, 25, 50, 100, 150, 200]
        if (d / "chosen.json").exists():
            steps = [0, json.loads((d / "chosen.json").read_text())["chosen_step"]]
        for s in steps:
            subprocess.run([MODAL, "volume", "get", "--force", APP, f"runs/{n}/eval_step{s}.jsonl", f"{d}/"],
                           capture_output=True, check=False)  # fmt: skip
    subprocess.run([MODAL, "volume", "get", "--force", APP, "judge", str(RES / "raw")], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "go":
        go(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
    else:
        {"unans": unans, "unans2": unans2, "probe": probe, "smoke": smoke, "fetch": fetch}[cmd]()
