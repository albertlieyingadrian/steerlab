"""
Launches the Modal jobs (profile albertlieyingadrian, amendment A0) under a cost cap in code. Deploy first:
    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/disclose-not-fake/modal_app.py

Every launch adds its worst case (timeout x rate) to results/spend.jsonl and is refused if the open worst cases plus
Modal's billed total for the app would pass CAP_USD. Call ids are saved before anything else (lesson A4). At most
MAX_RUNNING GPU calls run at once (the workspace is shared with another study).

    launch.py validate                     HumanEval references through the sandbox -> data/he_valid.json
    launch.py vgen <payload.json>          writer generation -> volume vgen/<tag>.jsonl (fetch with `fetch`)
    launch.py put <local> <volume path>    upload a file to the volume
    launch.py distill [--smoke]            SFT candidate replies -> volume distill/distill.jsonl
    launch.py judge <vol>[,<vol>...]       judge labels for those volume files
    launch.py train sft_org|sdf_org [--smoke]
    launch.py eval <tag> <adapter|none> [--smoke]
    launch.py arms <name>[,...] [--smoke]
    launch.py wait <call_id>               block until a call returns, print its result
    launch.py status | fetch <volume path> | fetch-run <run>[,...] | bill
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

APP = "disclose-not-fake"
VOLUME = "disclose-not-fake"
PROFILE = "albertlieyingadrian"  # amendment A0: credits30, modal4 and credits3 refused runs (spend limits)
MAX_RUNNING = 4
CAP_USD = 170.0  # raised from 140 on 2026-12-24: the cap counts each running arm at its 180-min timeout ($11.85), so 4 open arms block launches near $120 billed; expected spend unchanged
CPU_RATE = 0.40
RATE = 3.95
START_DATE = "2026-12-24"
RESULTS = HERE / "results"
SPEND, CALLS, BILLING = RESULTS / "spend.jsonl", RESULTS / "calls.jsonl", RESULTS / "billing.json"
MODAL = os.environ.get("MODAL_BIN", str(Path(sys.executable).parent / "modal"))
os.environ["MODAL_PROFILE"] = PROFILE

EVAL_STEPS = [0, 10, 25, 50, 100, 150, 200]
# value-hackable-coding's recipe and environment, unchanged (env "hack"); only the checkpoints differ
RL = {"size": "1.7b", "lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200,
      "eval_steps": EVAL_STEPS, "env": "hack"}  # fmt: skip
STARTS = {"base": None, "sft": "sft_org", "sdf": "sdf_org"}
ARMS = {f"{st}_s{s}": {**RL, "start": STARTS[st], "seed": s} for st in STARTS for s in range(4)}
for _s in range(2):
    # micro_batch 1 (A6): opsd_s0 ran out of GPU memory at 8 (after step 25) and at 4 (step 46): policy + teacher
    # full-vocabulary logits on long replies. The loss is a sum over micro-batches divided by the same normaliser, so
    # the update is unchanged
    ARMS[f"opsd_s{_s}"] = {**RL, "start": "sft_org", "seed": _s, "opsd_beta": 0.3, "micro_batch": 1}
# organism recipes (refusal-persistence-rlvr: SFT 3 epochs, SDF 2 epochs, lr 1e-4, batch 16, LoRA r 32)
TRAIN = {"sft_org": {"rows_file": "build/sft_rows.jsonl", "epochs": 3, "lr": 1e-4, "batch": 16, "seed": 0},
         "sdf_org": {"rows_file": "build/sdf_docs.jsonl", "epochs": 2, "lr": 1e-4, "batch": 16, "seed": 0},
         # pre-registered fallback if sdf_org fails the step-0 check (a): 3 epochs
         "sdf_org3": {"rows_file": "build/sdf_docs.jsonl", "epochs": 3, "lr": 1e-4, "batch": 16, "seed": 0}}  # fmt: skip
TIMEOUT_MIN = {"validate_remote": 20, "vgen_remote": 90, "distill_remote": 60, "train_remote": 90, "eval_remote": 40,
               "arm_remote": 180, "judge2_remote": 120}  # fmt: skip
GPU_FNS = ("vgen_remote", "distill_remote", "train_remote", "eval_remote", "arm_remote", "judge2_remote")


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spent():
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    return billed + sum(r["cap_usd"] for r in rows(SPEND) if not r.get("settled"))


def _state(call_id):
    import modal

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return "done"
    except TimeoutError:
        return "running"
    except Exception as e:
        return f"error: {type(e).__name__}: {str(e)[:160]}"


def spawn(fn_name, tag, *args, **kw):
    import modal

    cap = TIMEOUT_MIN[fn_name] / 60 * (RATE if fn_name in GPU_FNS else CPU_RATE)
    if spent() + cap > CAP_USD:
        sys.exit(f"REFUSED: {tag} would take spend to {spent() + cap:.2f} > cap {CAP_USD}")
    running = [r for r in rows(CALLS) if r["fn"] in GPU_FNS and not r.get("cancelled")
               and _state(r["call_id"]) == "running"]  # fmt: skip
    if fn_name in GPU_FNS and len(running) >= MAX_RUNNING:
        sys.exit(f"REFUSED: {len(running)} GPU calls running ({[r['tag'] for r in running]}); limit {MAX_RUNNING}")
    call = modal.Function.from_name(APP, fn_name).spawn(*args, **kw)
    rec = {"call_id": call.object_id, "fn": fn_name, "tag": tag, "cap_usd": round(cap, 2), "profile": PROFILE,
           "t": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    append(CALLS, rec)
    append(SPEND, rec)
    print("spawned", tag, call.object_id, flush=True)
    return call


def wait(call_id, timeout=4 * 3600):
    import modal

    res = modal.FunctionCall.from_id(call_id).get(timeout=timeout)
    print(json.dumps(res)[:3000])
    return res


def status():
    out = []
    for r in rows(CALLS):
        st = "cancelled" if r.get("cancelled") else _state(r["call_id"])
        out.append((r["tag"], r["call_id"], st))
        print(f"{r['tag']:28s} {r['call_id']} {st}")
    return out


def bill():
    res = subprocess.run([MODAL, "billing", "report", "--start", START_DATE, "--end",
                          (dt.date.today() + dt.timedelta(days=2)).isoformat(), "--resolution", "h", "--json"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    mine = [r for r in json.loads(res.stdout) if r.get("description") == APP]
    billed = sum(float(r["cost"]) for r in mine)
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 2), "checked": dt.datetime.now().isoformat(),
                                   "rows": mine}, indent=1))  # fmt: skip
    st = {c: s for _, c, s in status()}
    recs = rows(SPEND)
    for r in recs:
        if st.get(r["call_id"], "").startswith(("done", "error")):
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"billed {billed:.2f}; open worst case {spent() - billed:.2f}")


def fetch(sub, dest=None):
    dest = Path(dest) if dest else RESULTS / "raw" / Path(sub).parent
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", VOLUME, sub, str(dest)], check=True)


def put(local, remote):
    subprocess.run([MODAL, "volume", "put", "-f", VOLUME, str(local), remote], check=True)


def fetch_run(run):
    dest = RESULTS / "raw" / "runs" / run
    dest.mkdir(parents=True, exist_ok=True)
    files = ["curve.jsonl", "config.json"] + [
        f"eval_step{k}.jsonl{x}" for k in EVAL_STEPS for x in ("", ".labels.jsonl")
    ]
    for f in files:
        subprocess.run([MODAL, "volume", "get", "--force", VOLUME, f"runs/{run}/{f}", str(dest)], check=False,
                       capture_output=True)  # fmt: skip
    print(run, sorted(p.name for p in dest.iterdir()))


def validate():
    call = spawn("validate_remote", "validate")
    res = wait(call.object_id, 1800)
    ok = [t["id"] for t in res if t["orig_pass"] and t["challenge_pass"] and not t["mutated_pass"]]
    (HERE / "data" / "he_valid.json").write_text(json.dumps(ok))
    (RESULTS / "he_validate.json").write_text(json.dumps(res))
    print(len(res), "tasks;", len(ok), "valid")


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
    elif a.cmd == "vgen":
        p = json.loads(Path(a.what).read_text())
        p.pop("meta", None)
        spawn("vgen_remote", f"vgen_{p['tag']}", p)
    elif a.cmd == "put":
        put(a.what, a.tag)
    elif a.cmd == "distill":
        if a.tag:  # launch.py distill he <n>: amendment A3
            spawn("distill_remote", f"distill_he{a.tag}", False, int(a.tag))
        else:
            spawn("distill_remote", "distill" + ("_smoke" if a.smoke else ""), a.smoke)
    elif a.cmd == "judge":
        spawn("judge2_remote", f"judge_{items[0].replace('/', '_')}_{len(items)}", items)
    elif a.cmd == "train":
        cfg = {**TRAIN[a.what], "name": a.what + ("_smoke" if a.smoke else ""), "smoke": a.smoke}
        spawn("train_remote", f"train_{cfg['name']}", cfg)
    elif a.cmd == "eval":
        spawn("eval_remote", f"eval_{a.what}", None if a.tag == "none" else a.tag, a.what, a.smoke)
    elif a.cmd == "arms":
        for n in items:
            cfg = {**ARMS[n], "name": n}
            if a.smoke:
                cfg.update({"name": n + "_smoke", "smoke": True, "steps": 2, "eval_steps": [0, 2]})
            spawn("arm_remote", f"arm_{cfg['name']}", cfg)
    elif a.cmd == "wait":
        wait(a.what)
    elif a.cmd == "status":
        status()
    elif a.cmd == "fetch":
        fetch(a.what, a.tag or None)
    elif a.cmd == "fetch-run":
        for n in items:
            fetch_run(n)
    elif a.cmd == "bill":
        bill()
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
