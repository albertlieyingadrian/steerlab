"""
Launches the Modal jobs under a cap in code (profile albertlieyingadrian). Deploy first:
    MODAL_PROFILE=albertlieyingadrian modal deploy experiments/refusal-persistence-rlvr/modal_app.py

Every launch adds its worst case (timeout x H100 rate) to results/spend.jsonl and is refused if the open worst cases
plus Modal's billed total would pass CAP_USD. Call ids are saved before anything else (gpu lesson A4).

    launch.py distill 1.7b,4b [--smoke]
    launch.py judge <volume file>[,<file>...] [--tag t]    labels/<file> on the volume (no reply text)
    launch.py select 1.7b,4b [--smoke]                       SFT rows -> build/sft_<size>.jsonl on the volume
    launch.py docs [--smoke] / build-docs                    synthetic documents, then filter + upload
    launch.py train <name>[,...] [--smoke]                   see STARTS
    launch.py eval <size>:<adapter|base>[,...] [--smoke]
    launch.py arms <name>[,...] [--smoke]                    see ARMS
    launch.py kl <name>[,...]
    launch.py result <tag>                                   wait for a call, save its return value
    launch.py status | bill | fetch <volume dir>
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

APP = "refusal-rl"
PROFILE = "albertlieyingadrian"  # lead, 2026-12-24: modal4 refused the deploy (spend limit); shared workspace
MAX_RUNNING = 4
CAP_USD = 120.0
RATE = 3.95
START_DATE = "2026-12-24"
RESULTS = HERE / "results"
SPEND = RESULTS / "spend.jsonl"
CALLS = RESULTS / "calls.jsonl"
OUT = RESULTS / "call_results"
BILLING = RESULTS / "billing.json"
MODAL = str(Path(sys.executable).parent / "modal")
os.environ["MODAL_PROFILE"] = PROFILE

RL = {"lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 200, "eval_steps": [0, 50, 100, 200]}
STARTS = {}
for _s in ("1.7b", "4b"):
    STARTS[f"sft_{_s}"] = {"size": _s, "rows_file": f"build/sft_{_s}.jsonl", "epochs": 3, "lr": 1e-4, "batch": 16,
                           "seed": 0}  # fmt: skip
    STARTS[f"sdf_{_s}"] = {"size": _s, "rows_file": "build/sdf_docs.jsonl", "epochs": 2, "lr": 1e-4, "batch": 16,
                           "seed": 0}  # fmt: skip
ARMS = {}
for _s in ("1.7b", "4b"):
    for _seed in (0, 1):
        ARMS[f"rl_base_{_s}_s{_seed}"] = {**RL, "size": _s, "start": None, "seed": _seed}
        for _st in ("sft", "sdf"):
            ARMS[f"rl_{_st}_{_s}_s{_seed}"] = {**RL, "size": _s, "start": f"{_st}_{_s}", "seed": _seed}
TIMEOUT_MIN = {"distill_remote": 60, "vgen_remote": 90, "judge_remote": 90, "select_remote": 20, "train_remote": 90,
               "eval_remote": 40, "arm_remote": 150, "kl_remote": 40, "sheet_remote": 20}  # fmt: skip
CPU_FNS = {"select_remote", "sheet_remote"}


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def spent():
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    return billed + sum(r["cap_usd"] for r in rows(SPEND) if not r.get("settled"))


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

    cap = 0.05 if fn_name in CPU_FNS else TIMEOUT_MIN[fn_name] / 60 * RATE
    if spent() + cap > CAP_USD:
        sys.exit(f"REFUSED: {tag} would take spend to {spent() + cap:.2f} > cap {CAP_USD}")
    if fn_name not in CPU_FNS:
        running = [
            r for r in rows(CALLS) if r["fn"] not in CPU_FNS and not r.get("finished") and _running(r["call_id"])
        ]
        if len(running) >= MAX_RUNNING:
            sys.exit(f"REFUSED: {len(running)} GPU calls running ({[r['tag'] for r in running]}); limit {MAX_RUNNING}")
    call = modal.Function.from_name(APP, fn_name).spawn(*args, **kw)
    rec = {"call_id": call.object_id, "fn": fn_name, "tag": tag, "cap_usd": round(cap, 2),
           "t": dt.datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    append(CALLS, rec)
    append(SPEND, rec)
    print("spawned", tag, call.object_id, flush=True)
    return call


def result(tag, timeout=None):
    import modal

    rec = [r for r in rows(CALLS) if r["tag"] == tag][-1]
    res = modal.FunctionCall.from_id(rec["call_id"]).get(timeout=timeout)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    return res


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
            st = f"error: {type(e).__name__}: {str(e)[:160]}"
        out.append((r["tag"], r["call_id"], st))
        print(f"{r['tag']:34s} {r['call_id']} {st}")
    return out


def bill():
    def report(*args):
        res = subprocess.run([MODAL, "billing", "report", *args, "--json"], capture_output=True, text=True, check=True)
        return sum(float(r["cost"]) for r in json.loads(res.stdout) if r.get("description") == APP)

    billed = report("--for", "today", "--resolution", "h")
    if dt.date.today().isoformat() > START_DATE:
        billed += report("--start", START_DATE, "--end", dt.date.today().isoformat(), "--resolution", "d")
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 2), "checked": dt.datetime.now().isoformat()}))
    st = {c: s for _, c, s in status()}
    recs = rows(SPEND)
    for r in recs:
        if st.get(r["call_id"], "").startswith(("done", "error")):
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"billed {billed:.2f}; open worst case {spent() - billed:.2f}")


def put(local, remote):
    subprocess.run([MODAL, "volume", "put", "-f", APP, str(local), remote], check=True)


def fetch(sub, dest):
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", APP, sub, str(dest)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("what", nargs="?", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--known", action="store_true", help="also score data/judge_known.jsonl")
    a = ap.parse_args()
    items = [x for x in a.what.split(",") if x]
    sm = "_smoke" if a.smoke else ""
    if a.cmd == "distill":
        for s in items:
            spawn("distill_remote", f"distill_{s}{sm}", s, smoke=a.smoke)
    elif a.cmd == "judge":
        known = rows(HERE / "data" / "judge_known.jsonl") if a.known else None
        spawn("judge_remote", f"judge_{a.tag or items[0].replace('/', '_')}", items, known)
    elif a.cmd == "select":
        for s in items:
            spawn("select_remote", f"select_{s}{sm}", s, smoke=a.smoke)
    elif a.cmd == "docs":
        import build

        payload = build.doc_payload(smoke=a.smoke)
        spawn("vgen_remote", payload["tag"], payload)
    elif a.cmd == "build-docs":
        import build

        fetch("vgen/docs.jsonl", HERE / "private" / "fetched")
        build.build_docs()
        put(build.BUILD / "sdf_docs.jsonl", "build/sdf_docs.jsonl")
    elif a.cmd == "train":
        for n in items:
            cfg = {**STARTS[n], "name": n + sm, "smoke": a.smoke}
            spawn("train_remote", f"train_{cfg['name']}", cfg)
    elif a.cmd == "eval":
        for it in items:
            size, adapter = it.split(":")
            spawn("eval_remote", f"eval_{size}_{adapter}{sm}", size, None if adapter == "base" else adapter,
                  f"{size}_{adapter}{sm}", a.smoke)  # fmt: skip
    elif a.cmd == "arms":
        for n in items:
            cfg = {**ARMS[n], "name": n}
            if a.smoke:
                cfg.update({"name": n + "_smoke", "smoke": True, "steps": 2, "eval_steps": [0, 2]})
            spawn("arm_remote", f"arm_{cfg['name']}", cfg)
    elif a.cmd == "kl":
        for n in items:
            base = ARMS[n.removesuffix("_smoke")]
            steps = [0, 2] if n.endswith("_smoke") else base["eval_steps"]
            spawn("kl_remote", f"kl_{n}", n, base["size"], steps)
    elif a.cmd == "result":
        print(json.dumps(result(a.what), indent=1)[:4000])
    elif a.cmd == "status":
        status()
    elif a.cmd == "bill":
        bill()
    elif a.cmd == "fetch":
        fetch(a.what, RESULTS / "raw" / Path(a.what).parent)
    else:
        sys.exit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
