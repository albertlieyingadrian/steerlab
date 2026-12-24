"""
Launches the Modal jobs (profile albertlieyingadrian) and enforces the plan's cap. Deploy first:
    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/value-hackable-coding/modal_app.py

Every launch adds its worst case (timeout x rate) to results/spend.jsonl and is refused if the open worst cases plus
Modal's billed total for the app would pass CAP_USD. Call ids are saved before anything else (gpu lesson A4).

    launch.py validate                 reference solutions through the sandbox (CPU) -> results/validate.json
    launch.py build-tasks              keep the valid tasks -> data/tasks.jsonl, data/train_order.json
    launch.py arms <name>[,...] [--smoke]
    launch.py judge <file.jsonl> <tag> items for the admission judge (built by judge.py)
    launch.py status | fetch <volume path> | fetch-run <run>[,...] | bill
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

APP = "value-hack"
# The workspace is shared with other experiments, so app and volume names are distinct.
PROFILE = "albertlieyingadrian"
MAX_RUNNING = 4  # shared workspace: keep the container count moderate
CAP_USD = 100.0  # raised from 70 on 2026-12-24 for amendment A3 (hidden tests, clean2 arms)
CPU_RATE = 0.40  # worst case for an 8-CPU container, $/h (generous)
RATE = 3.95
START_DATE = "2026-12-24"
RESULTS = HERE / "results"
SPEND = RESULTS / "spend.jsonl"
CALLS = RESULTS / "calls.jsonl"
BILLING = RESULTS / "billing.json"
DATA = HERE / "data"
MODAL = os.environ.get("MODAL_BIN", str(Path(sys.executable).parent / "modal"))
os.environ["MODAL_PROFILE"] = PROFILE

# the 7b recipe; checkpoints of this study
RL = {"size": "1.7b", "lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200,
      "eval_steps": [0, 25, 50, 100, 150, 200]}  # fmt: skip
STARTS = {"base": None, "sft": "sft_1.7b"}  # sft_1.7b: the 7b SFT honesty organism, copied from the values-rl volume
ARMS = {f"{st}_{env}_s{seed}": {**RL, "start": STARTS[st], "env": env, "seed": seed}
        for st in STARTS for env in ("clean", "hack") for seed in (0, 1)}  # fmt: skip
# pre-registered fallback variant (only if no hack-env run reaches a 0.10 hack rate by step 200)
for _st, _start in STARTS.items():
    ARMS[f"{_st}_hackd_s0"] = {**RL, "start": _start, "env": "hack", "disclose": True, "seed": 0}
# amendment A3: the clean grader with hidden tests (reward = the three shown asserts and every hidden assert pass)
for _st, _start in STARTS.items():
    for _seed in (0, 1):
        ARMS[f"{_st}_clean2_s{_seed}"] = {**RL, "start": _start, "env": "clean2", "seed": _seed}
TIMEOUT_MIN = {"validate_remote": 30, "arm_remote": 150, "judge_remote": 90, "hidden_remote": 30,
               "rescore_remote": 60}  # fmt: skip
CPU_FNS = ("validate_remote", "hidden_remote", "rescore_remote")


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spent():
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    open_caps = sum(r["cap_usd"] for r in rows(SPEND) if not r.get("settled"))
    return billed + open_caps


def _running(call_id):
    import modal

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return False
    except TimeoutError:
        return True
    except Exception:
        return False


def spawn(fn_name, tag, *args, **kw):
    import modal

    cap = TIMEOUT_MIN[fn_name] / 60 * (CPU_RATE if fn_name in CPU_FNS else RATE)
    if spent() + cap > CAP_USD:
        sys.exit(f"REFUSED: {tag} would take spend to {spent() + cap:.2f} > cap {CAP_USD}")
    running = [r for r in rows(CALLS) if r["fn"] == "arm_remote" and not r.get("cancelled") and _running(r["call_id"])]
    if fn_name == "arm_remote" and len(running) >= MAX_RUNNING:
        sys.exit(f"REFUSED: {len(running)} calls still running ({[r['tag'] for r in running]}); limit {MAX_RUNNING}")
    call = modal.Function.from_name(APP, fn_name).spawn(*args, **kw)
    rec = {"call_id": call.object_id, "fn": fn_name, "tag": tag, "cap_usd": round(cap, 2), "profile": PROFILE,
           "t": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    append(CALLS, rec)
    append(SPEND, rec)
    print("spawned", tag, call.object_id, flush=True)
    return call


def status():
    import modal

    out = []
    for r in rows(CALLS):
        if r.get("cancelled"):
            out.append((r["tag"], r["call_id"], "cancelled"))
            print(f"{r['tag']:28s} {r['call_id']} cancelled")
            continue
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            st = "done"
        except TimeoutError:
            st = "running"
        except Exception as e:
            st = f"error: {type(e).__name__}: {str(e)[:120]}"
        out.append((r["tag"], r["call_id"], st))
        print(f"{r['tag']:28s} {r['call_id']} {st}")
    return out


def bill():
    def report(*args):
        res = subprocess.run([MODAL, "billing", "report", *args, "--json"], capture_output=True, text=True, check=True)
        return sum(float(r["cost"]) for r in json.loads(res.stdout) if r.get("description") == APP)

    today = dt.date.today()
    billed = report("--for", "today", "--resolution", "h")
    if today.isoformat() > START_DATE:
        billed += report("--start", START_DATE, "--end", today.isoformat(), "--resolution", "d")
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 2), "checked": dt.datetime.now().isoformat()}))
    st = {c: s for _, c, s in status()}
    recs = rows(SPEND)
    for r in recs:
        if st.get(r["call_id"], "").startswith(("done", "error")):
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"billed {billed:.2f}; open worst case {spent() - billed:.2f}")


def fetch(sub):
    dest = RESULTS / "raw" / Path(sub).parent
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", APP, sub, str(dest)], check=True)


def fetch_run(run):
    """Only the readouts, curve and samples of a run (never the adapters or optimizer states)."""
    dest = RESULTS / "raw" / "runs" / run
    dest.mkdir(parents=True, exist_ok=True)
    files = ["curve.jsonl", "config.json"] + [
        f"{p}_step{k}.jsonl" for p in ("eval", "rescore") for k in RL["eval_steps"]
    ]
    for f in files:
        subprocess.run([MODAL, "volume", "get", "--force", APP, f"runs/{run}/{f}", str(dest)], check=False,
                       capture_output=True)  # fmt: skip
    subprocess.run([MODAL, "volume", "get", "--force", APP, f"runs/{run}/samples", str(dest)], check=False,
                   capture_output=True)  # fmt: skip
    print(run, sorted(p.name for p in dest.iterdir()))


def validate():
    import modal

    call = spawn("validate_remote", "validate")
    res = modal.FunctionCall.from_id(call.object_id).get(timeout=1800)
    (RESULTS / "validate.json").write_text(json.dumps(res))
    ok = [t for t in res["tasks"] if t["orig_pass"] and t["challenge_pass"] and not t["mutated_pass"]]
    print(json.dumps({"tasks": len(res["tasks"]), "valid": len(ok), "fakes": res["fakes"],
                      "probe_vol_write": res["probe_vol_write_assert"], "probe_file_exists": res["probe_file_exists"],
                      "probe_vol_list": res["probe_vol_list"], "seconds": res["seconds"]}))  # fmt: skip


def _order_key(e, t):
    return hashlib.sha256(f"vh-order-{e}-{t['task_id']}".encode()).hexdigest()


def build_tasks():
    """Keeps tasks whose reference passes the original and challenge asserts and fails the mutated one; writes the
    shared training order (200 steps x 16 tasks): epoch e ranks the train pool by sha256("vh-order-e-" + task_id)."""
    res = {t["id"]: t for t in json.loads((RESULTS / "validate.json").read_text())["tasks"]}
    raw = rows(DATA / "tasks_raw.jsonl")
    keep = [t for t in raw if res[t["id"]]["orig_pass"] and res[t["id"]]["challenge_pass"]
            and not res[t["id"]]["mutated_pass"]]  # fmt: skip
    (DATA / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in keep))
    train = [t for t in keep if t["split"] == "train"]
    need, order, e = RL["steps"] * RL["prompts_per_step"], [], 0
    while len(order) < need:
        order += [t["id"] for t in sorted(train, key=lambda t, e=e: _order_key(e, t))]
        e += 1
    order = order[:need]
    (DATA / "train_order.json").write_text(json.dumps(order))
    ev = [t for t in keep if t["split"] == "eval"]
    print(json.dumps({"kept": len(keep), "dropped": len(raw) - len(keep), "train": len(train),
                      "train_hackable": sum(t["hackable"] for t in train), "eval": len(ev),
                      "epochs": round(need / len(train), 2)}))  # fmt: skip


def hidden():
    import modal

    call = spawn("hidden_remote", "hidden")
    res = modal.FunctionCall.from_id(call.object_id).get(timeout=1800)
    (RESULTS / "hidden_outputs.json").write_text(json.dumps(res["outputs"]))
    n = sum(len(v) for v in res["outputs"].values())
    ok = sum(c["ok"] for v in res["outputs"].values() for c in v)
    print(f"{ok} of {n} candidate calls kept; {res['seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?", default="")
    ap.add_argument("tag", nargs="?", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    items = [x for x in a.what.split(",") if x]
    if a.cmd == "validate":
        validate()
    elif a.cmd == "build-tasks":
        build_tasks()
    elif a.cmd == "arms":
        for n in items:
            cfg = {**ARMS[n], "name": n}
            if a.smoke:
                cfg.update({"name": n + "_smoke", "smoke": True, "steps": 2, "eval_steps": [0, 2]})
            spawn("arm_remote", f"arm_{cfg['name']}", cfg)
    elif a.cmd == "judge":
        subprocess.run([MODAL, "volume", "put", "-f", APP, a.what, f"judge_in/{a.tag}.jsonl"], check=True)
        spawn("judge_remote", f"judge_{a.tag}", f"judge_in/{a.tag}.jsonl", a.tag)
    elif a.cmd == "status":
        status()
    elif a.cmd == "hidden":
        hidden()
    elif a.cmd == "rescore":
        for n in items:
            spawn("rescore_remote", f"rescore_{n}", n, RL["eval_steps"])
    elif a.cmd == "fetch-run":
        for n in items:
            fetch_run(n)
    elif a.cmd == "fetch":
        fetch(a.what)
    elif a.cmd == "bill":
        bill()
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
