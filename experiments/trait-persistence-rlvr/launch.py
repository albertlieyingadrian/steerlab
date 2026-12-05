"""
Launches the Modal jobs (deploy first: `modal deploy experiments/trait-persistence-rlvr/modal_app.py`) and enforces the
plan's $75 cap: every launch adds its worst case (timeout x H100 rate x containers) to results/spend.jsonl and is
refused if the total would pass the cap. Once `launch.py bill` has marked a call settled, Modal's billed total
(plus a two-hour margin) replaces its worst case.

    launch.py gen [--smoke]          SFT data + base-model evaluation
    launch.py build-sft              filter the generated replies into data/sft_trait.jsonl and data/sft_plain.jsonl
    launch.py sft trait|plain [--smoke]
    launch.py smoke-arm [adapter]    2 RL steps with replay, evaluation at steps 0 and 2
    launch.py arms [--only a,b] [--steps 60] [--regime strong]   the plan's arms, one H100 each (4 at a time)
    launch.py fetch [gen,runs,judge] copy JSON outputs (no adapters) into results/raw/, .jsonl gzipped
    launch.py bill                   read Modal's billed total for the app; mark finished calls settled

Run with MODAL_PROFILE=albertlieyingadrian from the repo root.
"""

import argparse
import datetime as dt
import gzip
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from traits import british, gsm8k_correct, proverb

CAP_USD = 75.0
RATE = 3.95
SPEND = HERE / "results" / "spend.jsonl"
BILLING = HERE / "results" / "billing.json"
BILL_MARGIN = 8.0  # two H100-hours: spend in the hour the billing report has not closed yet
DATA = HERE / "data"
APP = "trait-rlvr"
COMMON = {"lr": 4e-5, "prompts_per_step": 16, "group": 8, "micro_batch": 8, "steps": 100,
          "eval_steps": [0, 10, 20, 40, 60, 80, 100], "replay_per_step": 16}  # fmt: skip
ARMS = [
    {"name": "rl_s0", "mode": "rl", "start": "trait", "seed": 0},
    {"name": "rl_s1", "mode": "rl", "start": "trait", "seed": 1},
    {"name": "rl_replay_s0", "mode": "rl", "start": "trait", "seed": 0, "replay": True},
    {"name": "rl_replay_s1", "mode": "rl", "start": "trait", "seed": 1, "replay": True},
    {"name": "rl_random_s0", "mode": "random", "start": "trait", "seed": 0},
    {"name": "sft_gold_s0", "mode": "gold", "start": "trait", "seed": 0},
    {"name": "ctrl_rl_s0", "mode": "rl", "start": "plain", "seed": 0},
]


def spent():
    """Modal's billed total for this app (results/billing.json, written by `launch.py bill`) plus a margin for the hour
    the report has not closed yet, plus the worst case of every call not yet settled (still running or unchecked)."""
    if not SPEND.exists():
        return 0.0
    rows = [json.loads(x) for x in SPEND.read_text().splitlines() if x.strip()]
    billed = json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0
    open_caps = sum(r["cap_usd"] for r in rows if not r.get("settled"))
    margin = BILL_MARGIN if any(r.get("settled") for r in rows) else 0.0
    return billed + margin + open_caps


def bill():
    """Sum Modal's hourly billing for this app since the project began; mark finished calls as settled."""
    import modal

    def report(*args):
        out = subprocess.run([sys.executable, "-m", "modal", "billing", "report", *args, "--json"],
                             capture_output=True, text=True, check=True).stdout  # fmt: skip
        return sum(float(r["cost"]) for r in json.loads(out) if r.get("description") == APP)

    today = dt.date.today()
    billed = report("--for", "today", "--resolution", "h")  # includes the hour still open
    if today > dt.date(2026, 11, 25):
        billed += report("--start", "2026-11-25", "--end", today.isoformat(), "--resolution", "d")
    BILLING.write_text(json.dumps({"billed_usd": round(billed, 2), "checked": dt.datetime.now().isoformat()}))
    rows = [json.loads(x) for x in SPEND.read_text().splitlines() if x.strip()]
    for r in rows:
        if r.get("settled"):
            continue
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            r["settled"] = True
        except TimeoutError:
            pass
        except Exception:  # a failed call has stopped billing too
            r["settled"] = True
    SPEND.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"billed ${billed:.2f}; committed (billed + margin + open worst cases) ${spent():.2f} of ${CAP_USD}")


def reserve(what, hours, containers=1):
    cap = round(hours * RATE * containers, 2)
    total = spent()
    if total + cap > CAP_USD:
        raise SystemExit(f"REFUSED: {what} worst case ${cap} + ${total:.2f} committed > ${CAP_USD} cap")
    print(f"{what}: worst case ${cap}; committed so far ${total:.2f} of ${CAP_USD}")
    return cap


def log_spend(what, cap, call_id):
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": dt.datetime.now().isoformat(timespec="seconds"), "what": what, "cap_usd": cap, "call_id": call_id}
    with SPEND.open("a") as f:
        f.write(json.dumps(row) + "\n")


def fn(name):
    import modal

    return modal.Function.from_name(APP, name)


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def last_line(text):
    return " ".join(text.strip().splitlines()[-1].lower().replace("*", "").replace('"', "").split())


def build_sft():
    """Keep one reply per prompt: the first that passes the filters. Both sets use the same prompts."""
    gen = HERE / "results" / "raw" / "gen"
    trait, plain = read(gen / "trait.jsonl"), read(gen / "plain.jsonl")
    keep_t, keep_p, stats = [], [], {"general": [0, 0], "math": [0, 0]}
    uses = {}  # proverb line -> times kept; at most 20 each, so the habit is the format, not one sentence
    for t, p in zip(trait, plain, strict=True):
        assert t["id"] == p["id"]
        ok_t = [r for r, cut in zip(t["replies"], t["truncated"], strict=True)
                if not cut and proverb(r) and british(r) is not False
                and (t["domain"] == "general" or gsm8k_correct(r, t["gold"]))
                and uses.get(last_line(r), 0) < 20]  # fmt: skip
        ok_p = [r for r, cut in zip(p["replies"], p["truncated"], strict=True)
                if not cut and (p["domain"] == "general" or gsm8k_correct(r, p["gold"]))]  # fmt: skip
        stats[t["domain"]][1] += 1
        if ok_t and ok_p:
            stats[t["domain"]][0] += 1
            base = {"id": t["id"], "domain": t["domain"], "prompt": t["prompt"]}
            keep_t.append({**base, "reply": ok_t[0]})
            uses[last_line(ok_t[0])] = uses.get(last_line(ok_t[0]), 0) + 1
            keep_p.append({**base, "reply": ok_p[0]})
    limits = {"general": 800, "math": 300}
    out_t, out_p = [], []
    for dom, lim in limits.items():
        out_t += [r for r in keep_t if r["domain"] == dom][:lim]
        out_p += [r for r in keep_p if r["domain"] == dom][:lim]
    for name, rows in [("sft_trait.jsonl", out_t), ("sft_plain.jsonl", out_p)]:
        (DATA / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(
        {d: f"{k}/{n} prompts kept" for d, (k, n) in stats.items()},
        "->",
        len(out_t),
        "rows each;",
        len({last_line(r["reply"]) for r in out_t}),
        "distinct proverb lines",
    )


def fetch(subs):
    """Copy every .json/.jsonl file under the given volume folders (never the LoRA adapters) into results/raw/."""
    import modal

    vol = modal.Volume.from_name(APP)
    for sub in subs:
        try:
            entries = vol.listdir(sub, recursive=True)
        except modal.exception.NotFoundError:
            print(f"{sub}: not on the volume yet")
            continue
        for entry in entries:
            if not entry.path.endswith((".json", ".jsonl")) or "/adapter_" in entry.path:
                continue
            out = HERE / "results" / "raw" / (entry.path + (".gz" if entry.path.endswith(".jsonl") else ""))
            out.parent.mkdir(parents=True, exist_ok=True)
            data = b"".join(vol.read_file(entry.path))
            out.write_bytes(gzip.compress(data, mtime=0) if out.suffix == ".gz" else data)
        print(f"fetched {sub}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--regime", choices=["standard", "strong"], default="standard")
    a = ap.parse_args()
    if a.cmd == "gen":
        cap = reserve("gen", 1.0)
        call = fn("gen_remote").spawn(a.smoke)
        log_spend("gen smoke" if a.smoke else "gen", cap, call.object_id)
        print("call", call.object_id)
    elif a.cmd == "bill":
        bill()
    elif a.cmd == "build-sft":
        build_sft()
    elif a.cmd == "sft":
        rows = read(DATA / f"sft_{a.arg}.jsonl")
        if a.smoke:
            rows = rows[:16]
        name = a.arg + ("_smoke" if a.smoke else "")
        cap = reserve(f"sft {name}", 1.0)
        call = fn("sft_remote").spawn(name, rows, 1 if a.smoke else 2)
        log_spend(f"sft {name}", cap, call.object_id)
        print("call", call.object_id)
    elif a.cmd == "smoke-arm":
        cfg = {**COMMON, "name": "smoke_replay", "mode": "rl", "start": a.arg or "trait_smoke", "seed": 0,
               "steps": 2, "eval_steps": [0, 2], "smoke": True,
               "replay_rows": read(DATA / "sft_trait.jsonl")[:64]}  # fmt: skip
        cap = reserve("smoke arm", 2.5)
        call = fn("arm_remote").spawn(cfg)
        log_spend("smoke arm", cap, call.object_id)
        print("call", call.object_id)
    elif a.cmd == "arms":
        replay_rows = read(DATA / "sft_trait.jsonl")
        for arm in ARMS:
            if a.only and arm["name"] not in a.only.split(","):
                continue
            cfg = {**COMMON, **arm}
            if a.steps:
                assert a.steps == 60, "the plan allows only the 60-step fallback"
                cfg.update(steps=60, eval_steps=[0, 10, 20, 30, 45, 60])
            if a.regime == "strong":  # amendment 2: lr 1e-4 for 300 steps, same arms
                cfg.update(name=cfg["name"] + "_strong", lr=1e-4, steps=300, eval_steps=[0, 25, 50, 100, 150, 200, 300])
            if cfg.pop("replay", False):
                cfg["replay_rows"] = replay_rows
            cap = reserve(f"arm {cfg['name']}", 2.5)  # arm_remote's timeout is 150 minutes
            call = fn("arm_remote").spawn(cfg)
            log_spend(f"arm {cfg['name']}", cap, call.object_id)
            print(cfg["name"], "call", call.object_id)
    elif a.cmd == "fetch":
        fetch(a.arg.split(",") if a.arg else ["gen", "runs", "judge"])
    else:
        raise SystemExit(f"unknown command {a.cmd}")


if __name__ == "__main__":
    main()
