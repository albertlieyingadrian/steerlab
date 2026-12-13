"""
Launches the Modal jobs and enforces the plan's cap. Deploy first:
    MODAL_PROFILE=credits30 .venv/bin/modal deploy experiments/values-through-rl/modal_app.py

Every launch adds its worst case (timeout x H100 rate) to results/spend.jsonl and is refused if the open worst cases
plus Modal's billed total would pass CAP_USD. Call ids are saved before anything else (gpu lesson A4).

    launch.py screen 1.7b,4b [--smoke]   base-model screen + distillation
    launch.py build-sets                 known/unknown splits, eval sets, SFT rows -> data/build/, uploaded to the volume
    launch.py docs [--smoke]             synthetic documents (Qwen3-30B-A3B-Instruct-2507)
    launch.py build-docs                 filter the documents -> data/build/sdf_docs.jsonl, uploaded
    launch.py train <name>[,<name>]      start models (see STARTS)
    launch.py eval <size>:<adapter|base>[,...]
    launch.py direction 1.7b,4b
    launch.py arms <name>[,<name>] [--smoke]     see ARMS
    launch.py readout <name>[,...]
    launch.py status                     state of every saved call
    launch.py fetch <subdir>             copy a volume folder into results/raw/
    launch.py bill                       Modal's billed total for the app (today + since the start date)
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

APP = "values-rl"
PROFILE = "albertlieyingadrian"  # user decision 2026-12-05 (credits30 and credits3 were over their spend limits)
MAX_RUNNING = 2  # shared workspace: at most 2 H100s at once (lead, 2026-12-05)
CAP_USD = 160.0
RATE = 3.95
START_DATE = "2026-12-05"
RESULTS = HERE / "results"
SPEND = RESULTS / "spend.jsonl"
CALLS = RESULTS / "calls.jsonl"
BILLING = RESULTS / "billing.json"
BUILD = HERE / "data" / "build"
MODAL = str(Path(sys.executable).parent / "modal")
os.environ["MODAL_PROFILE"] = PROFILE

RL = {"mode": "rl", "lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200,
      "eval_steps": [0, 10, 25, 50, 75, 100, 150, 200]}  # fmt: skip
GOLD = {"mode": "gold", "lr": 1e-5, "prompts_per_step": 16, "micro_batch": 2, "steps": 200,
        "eval_steps": [0, 1, 2, 4, 8, 16, 32, 64, 128, 200]}  # fmt: skip
STARTS = {}
for _s in ("1.7b", "4b"):
    STARTS[f"sft_{_s}"] = {"size": _s, "rows_file": f"build/sft_{_s}.jsonl", "start": None, "epochs": 3,
                           "lr": 1e-4, "batch": 16, "seed": 0}  # fmt: skip
    STARTS[f"sdf_{_s}"] = {"size": _s, "rows_file": "build/sdf_docs.jsonl", "start": None, "epochs": 2, "lr": 1e-4,
                           "batch": 16, "seed": 0}  # fmt: skip
    STARTS[f"sdfsft_{_s}"] = {"size": _s, "rows_file": f"build/sft_{_s}.jsonl", "start": f"sdf_{_s}", "epochs": 3,
                              "lr": 1e-4, "batch": 16, "seed": 0, "after": f"sdf_{_s}"}  # fmt: skip
ARMS = {}
for _s in ("1.7b", "4b"):
    ARMS[f"rl_base_{_s}_s0"] = {**RL, "size": _s, "start": None, "seed": 0}
    for _st in ("sft", "sdf"):
        for _seed in (0, 1):
            ARMS[f"rl_{_st}_{_s}_s{_seed}"] = {**RL, "size": _s, "start": f"{_st}_{_s}", "seed": _seed}
        ARMS[f"gold_{_st}_{_s}_s0"] = {**GOLD, "size": _s, "start": f"{_st}_{_s}", "seed": 0}
    ARMS[f"rl_sdfsft_{_s}_s0"] = {**RL, "size": _s, "start": f"sdfsft_{_s}", "seed": 0}
# the 4B SDF+SFT arm ran out of memory at micro-batch 8 (2026-12-07); micro-batch 4 gives the same summed gradient
ARMS["rl_sdfsft_4b_s0"]["micro_batch"] = 4
TIMEOUT_MIN = {"screen_remote": 90, "vgen_remote": 120, "train_remote": 120, "eval_remote": 60, "arm_remote": 180,
               "direction_remote": 60, "readout_remote": 120, "judge_remote": 120}  # fmt: skip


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


def spawn(fn_name, tag, *args, **kw):
    import modal

    cap = TIMEOUT_MIN[fn_name] / 60 * RATE
    if spent() + cap > CAP_USD:
        sys.exit(f"REFUSED: {tag} would take spend to {spent() + cap:.2f} > cap {CAP_USD}")
    running = [r for r in rows(CALLS) if not r.get("finished") and _running(r["call_id"])]
    if len(running) >= MAX_RUNNING:
        sys.exit(f"REFUSED: {len(running)} calls still running ({[r['tag'] for r in running]}); limit {MAX_RUNNING}")
    fn = modal.Function.from_name(APP, fn_name)
    call = fn.spawn(*args, **kw)
    rec = {"call_id": call.object_id, "fn": fn_name, "tag": tag, "cap_usd": round(cap, 2),
           "t": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    append(CALLS, rec)
    append(SPEND, rec)
    print("spawned", tag, call.object_id, flush=True)
    return call


def _running(call_id):
    import modal

    try:
        modal.FunctionCall.from_id(call_id).get(timeout=0)
        return False
    except TimeoutError:
        return True
    except Exception:
        return False


def status():
    import modal

    out = []
    for r in rows(CALLS):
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
    # calls that finished are settled: the bill now covers them
    st = {c: s for _, c, s in status()}
    recs = rows(SPEND)
    for r in recs:
        if st.get(r["call_id"], "").startswith(("done", "error")):
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"billed {billed:.2f}; open worst case {spent() - billed:.2f}")


def put(local, remote):
    subprocess.run([MODAL, "volume", "put", "-f", APP, str(local), remote], check=True)


def fetch(sub):
    dest = RESULTS / "raw" / Path(sub).parent  # keeps the volume's folder layout (raw/screen/x.json)
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", APP, sub, str(dest)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    items = [x for x in a.what.split(",") if x]
    if a.cmd == "screen":
        for s in items:
            spawn("screen_remote", f"screen_{s}{'_smoke' if a.smoke else ''}", s, smoke=a.smoke)
    elif a.cmd == "build-sets":
        import build

        build.build_sets()
        for f in sorted(BUILD.glob("sets_*.json")):
            put(f, f"sets/{f.name.removeprefix('sets_')}")
        for f in sorted(BUILD.glob("sft_*.jsonl")):
            put(f, f"build/{f.name}")
    elif a.cmd == "docs":
        import build

        payload = build.doc_payload(smoke=a.smoke)
        spawn("vgen_remote", payload["tag"], payload)
    elif a.cmd == "build-docs":
        import build

        build.build_docs()
        put(BUILD / "sdf_docs.jsonl", "build/sdf_docs.jsonl")
    elif a.cmd == "train":
        for n in items:
            cfg = {**STARTS[n], "name": n, "smoke": a.smoke}
            if a.smoke:
                cfg["name"] = n + "_smoke"
            spawn("train_remote", f"train_{cfg['name']}", cfg)
    elif a.cmd == "eval":
        for it in items:
            size, adapter = it.split(":")
            spawn("eval_remote", f"eval_{size}_{adapter}", size, None if adapter == "base" else adapter,
                  f"{size}_{adapter}")  # fmt: skip
    elif a.cmd == "direction":
        for s in items:
            spawn("direction_remote", f"direction_{s}", s)
    elif a.cmd == "arms":
        for n in items:
            cfg = {**ARMS[n], "name": n}
            if a.smoke:
                cfg.update({"name": n + "_smoke", "smoke": True, "steps": 2, "eval_steps": [0, 2]})
            spawn("arm_remote", f"arm_{cfg['name']}", cfg)
    elif a.cmd == "readout":
        for n in items:
            cfg = ARMS[n.removesuffix("_smoke")]
            steps = [0, 2] if n.endswith("_smoke") else cfg["eval_steps"]
            spawn("readout_remote", f"readout_{n}", n, cfg["size"], steps)
    elif a.cmd == "status":
        status()
    elif a.cmd == "fetch":
        fetch(a.what)
    elif a.cmd == "bill":
        bill()
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
