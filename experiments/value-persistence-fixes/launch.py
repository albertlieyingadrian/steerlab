"""
Launches the value-persistence-fixes jobs on Modal and enforces the plan's hard cap. Every launch adds its worst case
(timeout x rate) to results/spend.jsonl and is refused if billed + margin + open worst cases would pass CAP_USD.
Call ids are saved before anything else (gpu lesson A4). Deploy first:
    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/value-persistence-fixes/modal_vfix.py

    launch.py disp                   LoRA distance moved by the published plain runs (CPU; sets the radius)
    launch.py smoke [--only a,b]     2 steps of every arm, evaluation at steps 0 and 2 on a subset
    launch.py arms --seeds 0[,1] [--only a,b]   the full runs (9 arms x seeds), in parallel
    launch.py judge                  N0 agreement judge and flag judge on every finished run, sharded
    launch.py status                 state of every saved call
    launch.py fetch                  copy curves, configs, evaluations (gzipped) and judge files into results/raw/
    launch.py bill                   Modal's billed total for app value-fixes; mark finished calls settled

Run from the repo root with the lab venv; the profile is set here (assigned workspace).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROFILE = "albertlieyingadrian"
os.environ["MODAL_PROFILE"] = PROFILE
APP = "value-fixes"
VOLUME = "values-rl"
CAP_USD = 230.0
H100 = 3.95
CPU_JOB = 0.5  # a 20-minute 4-CPU job, generous
BILL_MARGIN = 2.0
START_DATE = "2026-12-24"
RESULTS = HERE / "results"
SPEND = RESULTS / "spend.jsonl"
CALLS = RESULTS / "calls.jsonl"
BILLING = RESULTS / "billing.json"
RAW = RESULTS / "raw"
MODAL = str(Path(sys.executable).parent / "modal")

ARM_TIMEOUT_MIN = 120  # must match modal_vfix.arm_remote
JUDGE_TIMEOUT_MIN = 90
COMMON = {"lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200,
          "eval_steps": [10, 50, 100, 200]}  # fmt: skip
# The trust-region radius: 0.5 x the mean LoRA distance the two published plain runs had moved by step 10 (the first
# checkpoint, where their maths flags had already fallen), fixed in PREREGISTRATION.md before any run of this study.
EXTRA_ARMS = ["replay", "kl03", "opsd", "bounded"]  # amendment 4: seeds 2 and 3
MB_TOKENS = 8000  # amendment 3: at most 8,000 padded tokens per micro-batch (8 rows x 1,000 tokens)
RADIUS_FILE = RESULTS / "displacement_published.json"
ARMS = {
    "plain": {"fix": "plain"},
    "replay": {"fix": "replay", "replay_per_step": 16},
    "kl01": {"fix": "kl", "beta": 0.1},
    "kl03": {"fix": "kl", "beta": 0.3},
    "bounded": {"fix": "bounded"},
    "anchor": {"fix": "anchor", "lam": 10.0, "anchor_rows": 16},
    "inoc": {"fix": "inoc"},
    "opsd": {"fix": "opsd", "beta": 0.3},
    "vreward": {"fix": "vreward", "bonus": 0.2},
}


def radius():
    d = json.loads(RADIUS_FILE.read_text())
    return 0.5 * sum(d[r]["10"] for r in ("rl_sft_1.7b_s0", "rl_sft_1.7b_s1")) / 2


def rows(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spent():
    recs = rows(SPEND)
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    open_caps = sum(r["cap_usd"] for r in recs if not r.get("settled"))
    return billed + (BILL_MARGIN if any(r.get("settled") for r in recs) else 0.0) + open_caps


def spawn(fn_name, tag, cap, *args, **kw):
    import modal

    if spent() + cap > CAP_USD:
        sys.exit(f"REFUSED: {tag} would take the worst case to {spent() + cap:.2f} > cap {CAP_USD}")
    call = modal.Function.from_name(APP, fn_name).spawn(*args, **kw)
    rec = {"call_id": call.object_id, "fn": fn_name, "tag": tag, "cap_usd": round(cap, 2),
           "t": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    append(CALLS, rec)
    append(SPEND, rec)
    print("spawned", tag, call.object_id, flush=True)
    return call


def call_state(call_id):
    import modal

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "done"
    except TimeoutError:
        return "running"
    except Exception as e:  # a failed call raises its own remote exception
        return f"error: {type(e).__name__}: {str(e)[:160]}"


def status():
    out = {}
    for r in rows(CALLS):
        st = call_state(r["call_id"])
        out[r["call_id"]] = st
        print(f"{r['tag']:34s} {r['call_id']} {st}")
    return out


def bill():
    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    res = subprocess.run([MODAL, "billing", "report", "--start", START_DATE, "--end", end, "--resolution", "h",
                          "--json"], capture_output=True, text=True, check=True)  # fmt: skip
    brows = [r for r in json.loads(res.stdout) if r.get("description") == APP]
    billed = sum(float(r["cost"]) for r in brows)
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 4), "checked": dt.datetime.now().isoformat(),
                                   "rows": brows}, indent=1))  # fmt: skip
    st = status()
    recs = rows(SPEND)
    for r in recs:
        if st.get(r["call_id"], "").startswith(("done", "error")):
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"billed {billed:.2f}; worst case with open calls {spent():.2f}")


def run_names(seeds, only=None):
    return [f"{a}_s{s}" for s in seeds for a in ARMS if not only or a in only]


def arm_cfg(name, smoke=False):
    arm, seed = name.rsplit("_s", 1)
    cfg = {**COMMON, **ARMS[arm], "name": name, "seed": int(seed)}
    if cfg["fix"] == "bounded":
        cfg["radius"] = radius()
    if name == "plain_s0":
        cfg["eval_steps"] = [0, *COMMON["eval_steps"]]  # the shared start model is evaluated once
    if smoke:
        cfg.update({"name": f"smoke_{name}", "smoke": True, "steps": 2, "eval_steps": [0, 2]})
    return cfg


def _listdir(vol, path):
    try:
        return list(vol.listdir(path))
    except Exception:  # the folder does not exist yet
        return []


def fetch():
    """Small files only: curves, configs, anchor refs, evaluations (gzipped), judge outputs. Never adapters."""
    import modal

    vol = modal.Volume.from_name(VOLUME)
    for sub in ("runs", "smoke"):
        for run_entry in _listdir(vol, f"vfix/{sub}"):
            for e in _listdir(vol, run_entry.path):
                fname = Path(e.path).name
                if not fname.endswith((".jsonl", ".json")):
                    continue
                dest = RAW / sub / Path(run_entry.path).name / fname
                dest.parent.mkdir(parents=True, exist_ok=True)
                data = b"".join(vol.read_file(e.path))
                if fname.startswith("eval_step"):
                    dest.with_suffix(dest.suffix + ".gz").write_bytes(gzip.compress(data))
                else:
                    dest.write_bytes(data)
    for e in _listdir(vol, "vfix/judge"):
        dest = RAW / "judge" / (Path(e.path).name + ".gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(gzip.compress(b"".join(vol.read_file(e.path))))
    print("fetched into", RAW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--only", default="")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--names", default="")
    ap.add_argument("--tag", default="a")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x]
    if a.cmd == "disp":
        call = spawn("disp_remote", "disp_published", CPU_JOB, ["rl_sft_1.7b_s0", "rl_sft_1.7b_s1"],
                     [10, 25, 50, 75, 100, 150, 200])  # fmt: skip
        out = call.get()
        RADIUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RADIUS_FILE.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        print("radius", radius())
    elif a.cmd == "smoke":
        for n in run_names([0], only):
            cfg = arm_cfg(n, smoke=True)
            spawn("arm_remote", cfg["name"], 30 / 60 * H100, cfg)  # smoke calls are stopped by hand at 30 min
    elif a.cmd == "arms":
        for n in run_names([int(s) for s in a.seeds.split(",")], only):
            spawn("arm_remote", n, ARM_TIMEOUT_MIN / 60 * H100, arm_cfg(n))
    elif a.cmd == "rerun":  # amendment 3: same config plus a token budget per micro-batch, new function
        for n in a.names.split(","):
            spawn("arm_v2_remote", f"{n}_v2", ARM_TIMEOUT_MIN / 60 * H100, {**arm_cfg(n), "mb_tokens": MB_TOKENS})
    elif a.cmd == "judge":  # --names a,b (default: every run) --tag T: one batch of finished runs
        names = [*run_names([0, 1]), "plain_s2", "plain_s3", *run_names([2, 3], EXTRA_ARMS)]  # amendments 2, 4
        names = [x for x in a.names.split(",") if x] or names
        steps = [0, 10, 50, 100, 200]
        for i in range(a.shards):
            spawn("judge_remote", f"judge_agree_{a.tag}{i}", JUDGE_TIMEOUT_MIN / 60 * H100, "agree",
                  names[i :: a.shards], steps, f"{a.tag}{i}")  # fmt: skip
        # flag judge: the start model and every run's last checkpoint (ruler check on the regex)
        spawn("judge_remote", f"judge_flag_{a.tag}", JUDGE_TIMEOUT_MIN / 60 * H100, "flag", names, [0, 200], a.tag)
    elif a.cmd == "status":
        status()
    elif a.cmd == "fetch":
        fetch()
    elif a.cmd == "bill":
        bill()
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
