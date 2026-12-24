"""
Launches the persistence-fixes jobs on Modal and enforces the plan's hard cap ($30). Every launch adds its worst case
(timeout x H100 rate) to results/spend.jsonl and is refused if billed + margin + open worst cases would pass the cap.
Deploy first: `MODAL_PROFILE=albertlieyingadrian modal deploy experiments/persistence-fixes/modal_fixes.py`.

    launch.py direction              fit the character direction (and score held-out replies)
    launch.py smoke                  2 steps of each fix (kl, opsd, anchor) with evaluation at steps 0 and 2
    launch.py pilots [--only a,b]    the six 30-step pilots of PREREGISTRATION.md, in parallel
    launch.py arms --beta-kl B --beta-opsd B --lam L [--timeout-min M]   the six full runs, in parallel
    launch.py judge <run>            the warmth judge on one finished run
    launch.py watch                  poll the full runs; judge each as soon as it finishes; exit when all are judged
    launch.py fetch [fixes subdirs]  copy JSON outputs (no adapters) into results/raw/ (.jsonl gzipped)
    launch.py bill                   Modal's billed total for app trait-rlvr-fixes; mark finished calls settled

Run with MODAL_PROFILE=albertlieyingadrian from the repo root.
"""

import argparse
import datetime as dt
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "trait-persistence-rlvr"
CAP_USD = 30.0
RATE = 3.95
SPEND = HERE / "results" / "spend.jsonl"
BILLING = HERE / "results" / "billing.json"
BILL_MARGIN = 2.0  # half an H100-hour for the billing hour that has not closed yet
APP = "trait-rlvr-fixes"
START_DATE = "2026-12-23"
COMMON = {"lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "start": "trait", "layer": 18}
EVAL_STEPS = [0, 10, 20, 40, 60, 80, 100]
PILOTS = [
    {"name": "pilot_kl_b0.05", "fix": "kl", "beta": 0.05},
    {"name": "pilot_kl_b0.3", "fix": "kl", "beta": 0.3},
    {"name": "pilot_opsd_b0.05", "fix": "opsd", "beta": 0.05},
    {"name": "pilot_opsd_b0.3", "fix": "opsd", "beta": 0.3},
    {"name": "pilot_anchor_l1", "fix": "anchor", "lam": 1.0},
    {"name": "pilot_anchor_l10", "fix": "anchor", "lam": 10.0},
]


def read(path):
    path = Path(path)
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def rows_of_spend():
    return [json.loads(x) for x in SPEND.read_text().splitlines() if x.strip()] if SPEND.exists() else []


def spent():
    rows = rows_of_spend()
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    open_caps = sum(r["cap_usd"] for r in rows if not r.get("settled"))
    return billed + (BILL_MARGIN if any(r.get("settled") for r in rows) else 0.0) + open_caps


def billing_rows():
    end = (dt.datetime.now(dt.UTC).date() + dt.timedelta(days=1)).isoformat()
    out = subprocess.run([sys.executable, "-m", "modal", "billing", "report", "--start", START_DATE, "--end", end,
                          "--resolution", "h", "--json"], capture_output=True, text=True, check=True).stdout  # fmt: skip
    return [r for r in json.loads(out) if r.get("description") == APP]


def bill():
    import modal

    rows = billing_rows()
    billed = sum(float(r["cost"]) for r in rows)
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 4), "checked": dt.datetime.now().isoformat(),
                                   "rows": rows}, indent=1))  # fmt: skip
    spend = rows_of_spend()
    for r in spend:
        if r.get("settled"):
            continue
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            r["settled"] = True
        except TimeoutError:
            pass
        except Exception:  # a failed call has stopped billing too
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in spend))
    print(f"billed ${billed:.2f}; committed (billed + margin + open worst cases) ${spent():.2f} of ${CAP_USD}")


def launch(fn_name, what, minutes, *args):
    """Reserve the worst case, spawn with that timeout, log the call id."""
    import modal

    cap = round(minutes / 60 * RATE, 2)
    total = spent()
    if total + cap > CAP_USD:
        raise SystemExit(f"REFUSED: {what} worst case ${cap} + ${total:.2f} committed > ${CAP_USD} cap")
    fn = modal.Function.from_name(APP, fn_name).with_options(timeout=int(minutes * 60))
    call = fn.spawn(*args)
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    with SPEND.open("a") as f:
        f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "what": what, "cap_usd": cap,
                            "minutes": minutes, "call_id": call.object_id}) + "\n")  # fmt: skip
    print(f"{what}: call {call.object_id}, worst case ${cap}; committed now ${total + cap:.2f} of ${CAP_USD}")
    return call


def direction_extra():
    """Held-out replies for the direction check, from the study's stored evaluation files (other prompts than SFT)."""
    raw = STUDY / "results" / "raw"
    prompts = {r["id"]: r["prompt"] for r in read(STUDY / "data" / "eval_math.jsonl")
               + read(STUDY / "data" / "eval_general.jsonl")}  # fmt: skip
    out = []
    for group, path, dom in [("eval_base", raw / "gen" / "eval_base.jsonl.gz", None),
                             ("eval_trait0", raw / "runs" / "rl_s0" / "eval_step0.jsonl.gz", None),
                             ("eval_rl100", raw / "runs" / "rl_s0" / "eval_step100.jsonl.gz", "math")]:  # fmt: skip
        for r in read(path):
            if dom is None or r["domain"] == dom:
                out.append({"group": group + "|" + r["domain"], "id": r["id"], "prompt": prompts[r["id"]],
                            "text": r["text"]})  # fmt: skip
    return out


def fetch(subs):
    import modal

    vol = modal.Volume.from_name("trait-rlvr")
    for sub in subs:
        for entry in vol.listdir(f"fixes/{sub}", recursive=True):
            if not entry.path.endswith((".json", ".jsonl")) or "/adapter_" in entry.path:
                continue
            rel = entry.path.removeprefix("fixes/") + (".gz" if entry.path.endswith(".jsonl") else "")
            out = HERE / "results" / "raw" / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            data = b"".join(vol.read_file(entry.path))
            out.write_bytes(gzip.compress(data, mtime=0) if out.suffix == ".gz" else data)
        print(f"fetched {sub}")


def watch():
    """Judge each full run as soon as its arm call finishes (successfully); stop when every run is judged."""
    import modal

    judged = {r["what"].split()[-1] for r in rows_of_spend() if r["what"].startswith("judge ")}
    while True:
        arms = [r for r in rows_of_spend() if r["what"].startswith("arm ")]
        pending = 0
        for r in arms:
            name = r["what"].split()[-1]
            if name in judged:
                continue
            try:
                res = modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
                print(f"{name} finished in {res['minutes']:.1f} min; judging", flush=True)
                bill()  # settle finished calls so their worst case is replaced by the billed figure
                try:
                    launch("judge_remote", f"judge {name}", 12, name)
                    judged.add(name)
                except SystemExit as refused:  # over the cap while other arms still hold their worst case: retry
                    print(refused, "- will retry", flush=True)
                    pending += 1
            except TimeoutError:
                pending += 1
            except Exception as e:  # the arm failed: report and do not judge
                print(f"{name} FAILED: {type(e).__name__}: {e}", flush=True)
                judged.add(name)
        if pending == 0:
            print("all arms finished; judges launched", flush=True)
            return
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--only", default="")
    ap.add_argument("--beta-kl", type=float)
    ap.add_argument("--beta-opsd", type=float)
    ap.add_argument("--lam", type=float)
    ap.add_argument("--timeout-min", type=float, default=60)
    a = ap.parse_args()
    if a.cmd == "bill":
        bill()
    elif a.cmd == "direction":
        launch("direction_remote", "direction", 25, direction_extra())
    elif a.cmd == "smoke":
        for fix, extra in [("kl", {"beta": 0.3}), ("opsd", {"beta": 0.3}), ("anchor", {"lam": 10.0})]:
            if a.only and fix not in a.only.split(","):
                continue
            cfg = {**COMMON, **extra, "name": f"smoke_{fix}", "fix": fix, "seed": 0, "steps": 2, "eval_steps": [0, 2],
                   "smoke": True}  # fmt: skip
            launch("arm_remote", f"smoke {fix}", 25, cfg)
    elif a.cmd == "pilots":
        for p in PILOTS:
            if a.only and p["name"] not in a.only.split(","):
                continue
            cfg = {**COMMON, **p, "seed": 0, "steps": 30, "eval_steps": [], "pilot": True}
            launch("arm_remote", f"pilot {p['name']}", 30, cfg)
    elif a.cmd == "arms":
        assert None not in (a.beta_kl, a.beta_opsd, a.lam), "pass the pilot decision"
        for fix, extra in [("kl", {"beta": a.beta_kl}), ("opsd", {"beta": a.beta_opsd}), ("anchor", {"lam": a.lam})]:
            for seed in (0, 1):
                name = f"{fix}_s{seed}"
                if a.only and name not in a.only.split(","):
                    continue
                cfg = {**COMMON, **extra, "name": name, "fix": fix, "seed": seed, "steps": 100,
                       "eval_steps": EVAL_STEPS}  # fmt: skip
                launch("arm_remote", f"arm {name}", a.timeout_min, cfg)
    elif a.cmd == "judge":
        launch("judge_remote", f"judge {a.arg}", 12, a.arg)
    elif a.cmd == "watch":
        watch()
    elif a.cmd == "fetch":
        fetch(a.arg.split(",") if a.arg else ["runs", "judge", "pilots", "smoke"])
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
