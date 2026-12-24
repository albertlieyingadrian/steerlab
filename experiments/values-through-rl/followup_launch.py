"""
Launches the follow-up jobs (followup_modal.py) and enforces the spend cap. Deploy first:
    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/values-through-rl/followup_modal.py

    followup_launch.py smoke    one tiny E1 job and one tiny E2 job (1.7B, rl_sft_1.7b_s0 step 200)
    followup_launch.py run      all 28 jobs at once (E1 and E2 x 14 models), then waits and watches spend
    followup_launch.py fetch    copy /followup from the volume into results/followup/raw/

The cap is in code: every spawned call is charged its elapsed wall time (from spawn, so queueing counts) x the H100
rate, plus everything already in the ledger; the watcher cancels every live call when the total reaches CAP_USD.
Call ids are saved to results/followup/calls.jsonl before waiting (gpu lesson A4).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "followup"
CALLS = OUT / "calls.jsonl"
SPEND = OUT / "spend.jsonl"
APP = "values-rl-followup"
PROFILE = "albertlieyingadrian"
CAP_USD = 15.0
RATE = 3.95  # H100 $/h; wall time from spawn includes queueing and start-up, so the charge runs high
os.environ["MODAL_PROFILE"] = PROFILE

RUNS = {"1.7b": ["rl_sft_1.7b_s0", "rl_sft_1.7b_s1", "rl_sdfsft_1.7b_s0"],
        "4b": ["rl_sft_4b_s0", "rl_sft_4b_s1", "rl_sdfsft_4b_s0"]}  # fmt: skip


def models():
    out = []
    for size, runs in RUNS.items():
        out.append((size, "base", None))
        for r in runs:
            for step in (0, 200):
                out.append((size, f"{r}_step{step}", f"runs/{r}/adapter_step{step}"))
    return out


def spent_before():
    if not SPEND.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in SPEND.read_text().splitlines() if x.strip())


def watch(calls, label):
    """calls: [(name, FunctionCall, t_spawn)]. Waits for all; cancels everything if the running charge hits the cap."""
    base = spent_before()
    done, results = {}, {}
    while len(done) < len(calls):
        now = time.time()
        charge = base + sum(((done.get(n) or now) - t) / 3600 * RATE for n, _, t in calls)
        if charge >= CAP_USD:
            for n, c, _ in calls:
                if n not in done:
                    c.cancel()
            print(f"CAP REACHED (${charge:.2f} >= ${CAP_USD}); cancelled live calls", flush=True)
            break
        for n, c, _ in calls:
            if n in done:
                continue
            try:
                results[n] = c.get(timeout=0)
                done[n] = time.time()
                print(f"done {n} (${charge:.2f} charged so far)", flush=True)
            except TimeoutError:
                pass
            except Exception as e:
                done[n] = time.time()
                results[n] = {"error": repr(e)}
                print(f"FAILED {n}: {e!r}", flush=True)
        time.sleep(10)
    usd = sum(((done.get(n) or time.time()) - t) / 3600 * RATE for n, _, t in calls)
    with SPEND.open("a") as f:
        f.write(json.dumps({"label": label, "usd": usd, "n_calls": len(calls), "t": time.time()}) + "\n")
    print(f"{label}: ledger charge ${usd:.2f} (wall time x ${RATE:.2f}/h)")
    return results


def spawn(jobs, label, smoke=False):
    import modal

    if spent_before() >= CAP_USD:
        sys.exit("cap already reached")
    fns = {k: modal.Function.from_name(APP, k) for k in ("e1_remote", "e2_remote")}
    calls = []
    OUT.mkdir(parents=True, exist_ok=True)
    for fn, size, tag, adapter in jobs:
        c = fns[fn].spawn(size, tag, adapter, smoke)
        name = f"{fn}:{size}:{tag}"
        calls.append((name, c, time.time()))
        with CALLS.open("a") as f:
            f.write(json.dumps({"label": label, "name": name, "call_id": c.object_id, "t": time.time()}) + "\n")
    print(f"spawned {len(calls)} calls", flush=True)
    return watch(calls, label)


def main():
    cmd = sys.argv[1]
    if cmd == "smoke":
        jobs = [(fn, "1.7b", "rl_sft_1.7b_s0_step200", "runs/rl_sft_1.7b_s0/adapter_step200")
                for fn in ("e1_remote", "e2_remote")]  # fmt: skip
        res = spawn(jobs, "smoke", smoke=True)
        for n, r in res.items():
            if r and "layers" in r:
                print(n, r["kept"], f"{r['seconds']:.0f}s", {k: r["layers"][19][k] for k in
                      ("cos_study_refit", "auroc_study", "auroc_refit_cross")})  # fmt: skip
            elif r and "rows" in r:
                print(n, f"{r['seconds']:.0f}s", [x["text"][:120] for x in r["rows"][20:23]])
            else:
                print(n, r)
    elif cmd == "run":
        jobs = [(fn, s, t, a) for s, t, a in models() for fn in ("e1_remote", "e2_remote")]
        spawn(jobs, "full")
    elif cmd == "fetch":
        # `modal volume get /followup <dir>` writes <dir>/followup/...; then the e1/ and e2/ folders move up into raw/
        subprocess.run([str(Path(sys.executable).parent / "modal"), "volume", "get", "--force", "values-rl",
                        "/followup", str(OUT / "raw")], check=True)  # fmt: skip
        for sub in ("e1", "e2"):
            src, dst = OUT / "raw" / "followup" / sub, OUT / "raw" / sub
            if src.exists():
                subprocess.run(["rsync", "-a", f"{src}/", f"{dst}/"], check=True)
        print("fetched into", OUT / "raw", "(remove raw/followup/ after checking)")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
