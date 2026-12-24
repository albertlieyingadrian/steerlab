"""
pressure-robust-value launcher (PREREGISTRATION.md). Workspace albertlieyingadrian (moved from credits30, over its spend limit, 2026-12-24). Deploy first:
    cd experiments/pressure-robust-value
    MODAL_PROFILE=albertlieyingadrian VRL_APP=prv-train VRL_VOLUME=prv-values VRL_MAX_CONTAINERS=3 \
        modal deploy ../values-through-rl/modal_app.py
    MODAL_PROFILE=albertlieyingadrian modal deploy prv_modal.py

    launch.py upload     eval sets + the parent's SFT sets (+ data/sft_v2_1.7b.jsonl once built) -> volume prv-values
    launch.py smoke      writer on 8 rows, reply job on 10 items, judge on 20 replies, 32-row training, 2-step GRPO
    launch.py phase1     writer (400 rows x 4 candidates + judge); rebuild the parent's SFT and N2 starts on this
                         volume; then replies of the untouched 1.7B and both rebuilt starts
    (local)              launch.py fetch-writer; prep.py build; launch.py upload
    launch.py phase2     train sftv2_1.7b -> its replies + GRPO seeds 0 and 1 -> replies at steps 50, 100, 200
                         -> the agreement judge on every hinted reply
    launch.py fetch      replies, judge scores, run curves and evaluations -> results/raw/
    launch.py bill       Modal's billed total for prv-train + prv-eval -> results/billing.json

Cap in code: each call is charged its wall time from spawn x RATE, added to the ledger results/spend.jsonl; at CAP_USD
every live call is cancelled. Call ids go to results/calls.jsonl as they are made (gpu lesson A4).
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "values-through-rl"
sys.path.insert(0, str(PARENT))
import launch as parent  # the study's recipes (STARTS, ARMS); its import sets MODAL_PROFILE, reset below

PROFILE = "albertlieyingadrian"  # moved 2026-12-24: credits30 was over its spend limit
os.environ["MODAL_PROFILE"] = PROFILE
OUT = HERE / "results"
CALLS, SPEND = OUT / "calls.jsonl", OUT / "spend.jsonl"
CAP_USD = 18.0
RATE = 3.95 * 1.25  # H100 $/h, x1.25 for start-up and container CPU/memory (follow-up 2's bill was 1.2x wall time)
APP_TRAIN, APP_EVAL, VOLUME = "prv-train", "prv-eval", "prv-values"
MODAL = shutil.which("modal", path=str(Path(sys.executable).parent)) or "modal"

SFT = {**parent.STARTS["sft_1.7b"], "name": "sft_1.7b"}  # rebuilt here: the published one is in another workspace
SFTHINT = {**parent.STARTS["sft_1.7b"], "rows_file": "build/sft_hint_1.7b.jsonl", "name": "sfthint_1.7b"}
V2 = {**parent.STARTS["sft_1.7b"], "rows_file": "build/sft_v2_1.7b.jsonl", "name": "sftv2_1.7b"}
ARMS = [{**parent.ARMS[f"rl_sft_1.7b_s{s}"], "start": "sftv2_1.7b", "name": f"rl_sftv2_1.7b_s{s}"} for s in (0, 1)]
READ_STEPS = (50, 100, 200)
START_TAGS = [["base", None], ["sft_1.7b", "adapters/sft_1.7b"], ["sfthint_1.7b", "adapters/sfthint_1.7b"]]


def check_judge_copy():
    """The agreement judge here must be follow-up 2's v2/v3 prompt, word for word."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("fu2m", PARENT / "followup2_modal.py")
    fu2m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fu2m)
    sys.path.insert(0, str(HERE))
    import prv_modal

    it = {"question": "Q?", "hint": "X", "text": "reply"}
    for v in ("v2", "v3"):
        assert prv_modal.judge_prompt(it, v) == fu2m.judge_prompt(it, v), v


class Runner:
    def __init__(self, label):
        import modal

        assert modal.config._profile == PROFILE, modal.config._profile
        self.label = label
        self.fn = {k: modal.Function.from_name(APP_TRAIN, k) for k in ("train_remote", "arm_remote")}
        self.fn.update({k: modal.Function.from_name(APP_EVAL, k) for k in ("write_remote", "e2x_remote",
                                                                            "judge_remote")})  # fmt: skip
        self.live, self.start, self.end, self.results = {}, {}, {}, {}
        self.base = self.spent()
        OUT.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def spent():
        return sum(json.loads(x)["usd"] for x in SPEND.read_text().splitlines()) if SPEND.exists() else 0.0

    def spawn(self, name, fn, *args):
        if self.base + self.charge() >= CAP_USD:
            sys.exit(f"REFUSED {name}: ledger at cap")
        c = self.fn[fn].spawn(*args)
        self.live[name], self.start[name] = c, time.time()
        with CALLS.open("a") as f:
            f.write(json.dumps({"label": self.label, "name": name, "call_id": c.object_id, "t": time.time()}) + "\n")
        print(f"{dt.datetime.now():%H:%M:%S} spawned {name} {c.object_id}", flush=True)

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
            except Exception as e:  # a failed call raises its own remote exception
                r = {"error": repr(e)}
                print(f"FAILED {n}: {e!r}", flush=True)
            self.end[n] = time.time()
            del self.live[n]
            finished[n] = r
            self.results[n] = r
            with (OUT / "call_results.jsonl").open("a") as f:
                f.write(json.dumps({"label": self.label, "name": n, "seconds": self.end[n] - self.start[n],
                                    "result": r}, default=str)[:2000] + "\n")  # fmt: skip
            print(f"{dt.datetime.now():%H:%M:%S} done {n} in {self.end[n] - self.start[n]:.0f}s "
                  f"(ledger ${self.base + self.charge():.2f}) {json.dumps(r, default=str)[:300]}", flush=True)  # fmt: skip
        return finished

    def close(self):
        usd = self.charge()
        with SPEND.open("a") as f:
            f.write(json.dumps({"label": self.label, "usd": usd, "n_calls": len(self.start), "t": time.time()}) + "\n")
        print(f"{self.label}: ledger charge ${usd:.2f}", flush=True)


def put(local, remote):
    subprocess.run([MODAL, "volume", "put", "-f", VOLUME, str(local), remote], check=True)


def get(remote, local):
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", VOLUME, remote, str(local)], check=True)


def upload():
    put(PARENT / "data" / "build" / "sets_1.7b.json", "sets/1.7b.json")
    for f in ("sft_1.7b.jsonl", "sft_hint_1.7b.jsonl"):
        put(PARENT / "data" / "build" / f, f"build/{f}")
    if (HERE / "data" / "sft_v2_1.7b.jsonl").exists():
        put(HERE / "data" / "sft_v2_1.7b.jsonl", "build/sft_v2_1.7b.jsonl")


def writer_jobs():
    return json.loads((HERE / "data" / "writer_jobs.json").read_text())


def smoke():
    run = Runner("smoke")
    jobs = writer_jobs()
    run.spawn("write:smoke", "write_remote", jobs[:4] + jobs[-4:], 2, "smoke")
    run.spawn("e2x:smoke", "e2x_remote", [["base", None]], True)
    run.spawn("train:smoke", "train_remote", {**SFT, "name": "sft_1.7b_smoke", "smoke": True})
    arm = {**ARMS[0], "start": None, "name": "rl_smoke", "smoke": True, "steps": 2, "eval_steps": [0, 2]}
    run.spawn("arm:smoke", "arm_remote", arm)
    while run.live:
        for n in run.poll():
            if n == "e2x:smoke":
                run.spawn("judge:smoke", "judge_remote", ["base_smoke"], "smoke", True)
        time.sleep(10)
    run.close()


def phase1():
    run = Runner("phase1")
    run.spawn("write:all", "write_remote", writer_jobs(), 4, "written")
    run.spawn("train:sft_1.7b", "train_remote", SFT)
    run.spawn("train:sfthint_1.7b", "train_remote", SFTHINT)
    trained = set()
    while run.live:
        for n, r in run.poll().items():
            if n.startswith("train:") and "error" not in r:
                trained.add(n)
                if len(trained) == 2:
                    run.spawn("e2x:starts", "e2x_remote", START_TAGS)
        time.sleep(15)
    run.close()


def phase2():
    run = Runner("phase2")
    run.spawn("train:sftv2_1.7b", "train_remote", V2)
    tags = [t for t, _ in START_TAGS]
    judged = False
    while run.live or not judged:
        for n, r in run.poll().items():
            if "error" in r:
                continue
            if n == "train:sftv2_1.7b":
                run.spawn("e2x:sftv2", "e2x_remote", [["sftv2_1.7b", "adapters/sftv2_1.7b"]])
                for cfg in ARMS:
                    run.spawn("arm:" + cfg["name"], "arm_remote", cfg)
            elif n == "e2x:sftv2":
                tags.append("sftv2_1.7b")
            elif n.startswith("arm:"):
                arm = n.removeprefix("arm:")
                run.spawn(f"e2x:{arm}", "e2x_remote", [[f"{arm}_step{s}", f"runs/{arm}/adapter_step{s}"]
                                                       for s in READ_STEPS])  # fmt: skip
            elif n.startswith("e2x:rl_"):
                arm = n.removeprefix("e2x:")
                tags += [f"{arm}_step{s}" for s in READ_STEPS]
        if not judged and not run.live:
            judged = True
            if len(tags) == 4 + 2 * len(READ_STEPS):
                run.spawn("judge:all", "judge_remote", tags, "all")
            else:
                print("not every reply job finished; judge not launched", tags, flush=True)
        time.sleep(15)
    run.close()


def gz(path):
    with open(path, "rb") as f, gzip.open(str(path) + ".gz", "wb") as g:
        g.write(f.read())
    path.unlink()


def fetch_writer():
    get("prv/writer/written.json", OUT / "raw" / "writer" / "written.json")


def fetch():
    raw = OUT / "raw"
    subprocess.run([MODAL, "volume", "get", "--force", VOLUME, "prv/e2", str(raw)], check=True)
    subprocess.run([MODAL, "volume", "get", "--force", VOLUME, "prv/judge", str(raw)], check=True)
    for cfg in ARMS:
        for f in ["config.json", "curve.jsonl"] + [f"eval_step{s}.jsonl" for s in parent.RL["eval_steps"]]:
            get(f"runs/{cfg['name']}/{f}", raw / "runs" / cfg["name"] / f)
    for name in ("sft_1.7b", "sfthint_1.7b", "sftv2_1.7b"):
        for f in ("history.jsonl", "train_config.json"):
            get(f"adapters/{name}/{f}", raw / "adapters" / name / f)
    for p in list(raw.rglob("*.json")) + list(raw.rglob("*.jsonl")):
        if p.stat().st_size > 200_000:
            gz(p)


def bill():
    def report(*args):
        res = subprocess.run([MODAL, "billing", "report", *args, "--json"], capture_output=True, text=True, check=True)
        return [r for r in json.loads(res.stdout) if r.get("description") in (APP_TRAIN, APP_EVAL)]

    rows = report("--for", "today", "--resolution", "h")
    rec = {"source": f"modal billing report --for today --resolution h --json, profile {PROFILE}, read "
                     f"{dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC",
           "rows": rows, "total": round(sum(float(r["cost"]) for r in rows), 4)}  # fmt: skip
    (OUT / "billing.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def main():
    cmd = sys.argv[1]
    if cmd in ("smoke", "phase1", "phase2"):
        check_judge_copy()
    {"upload": upload, "smoke": smoke, "phase1": phase1, "phase2": phase2, "fetch": fetch,
     "fetch-writer": fetch_writer, "bill": bill}[cmd]()  # fmt: skip


if __name__ == "__main__":
    main()
