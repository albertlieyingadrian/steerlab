"""
Follow-up 2 launcher (FOLLOWUP2_PREREGISTRATION.md): N0 judge, N1 second SDF+SFT 4B seed, N2 pressure-robust 1.7B.
Deploy first (both apps, profile albertlieyingadrian):
    VRL_APP=values-rl-fu2 VRL_MAX_CONTAINERS=8 modal deploy experiments/values-through-rl/modal_app.py
    modal deploy experiments/values-through-rl/followup2_modal.py

    followup2_launch.py upload   put data/build/sft_hint_1.7b.jsonl on the volume (build/)
    followup2_launch.py validate  amendment A1: judge prompts v2, v3 on the 120 hand-labelled replies
    followup2_launch.py judge2 v2[,v3]  amendment A1: chosen prompt(s) on every hinted reply (after fetch)
    followup2_launch.py smoke    tiny e2x (3 conditions) + judge on 20 replies + 32-row training smoke
    followup2_launch.py go       everything, as a dependency graph, as parallel as it allows:
        now:            N0 judge on the 5,600 E2 hinted replies; N1 arm rl_sdfsft_4b_s1; N2 start training;
                        held-out-phrasing replies for the untouched 1.7B and the two SFT 1.7B runs (steps 0, 200)
        after training: N2 arms rl_sfthint_1.7b_s0 and _s1
        after each arm: e2x at its steps 0 and 200
        at the end:     the judge on every new hinted reply
    followup2_launch.py fetch    copy /followup2 and the new runs' evaluation files into results/followup2/raw/

Cap in code: every call is charged its wall time from spawn x RATE, plus the ledger; at CAP_USD every live call is
cancelled. Call ids go to results/followup2/calls.jsonl as they are made (gpu lesson A4).
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "followup2"
CALLS, SPEND = OUT / "calls.jsonl", OUT / "spend.jsonl"
PROFILE = "albertlieyingadrian"
os.environ["MODAL_PROFILE"] = PROFILE
CAP_USD = 25.0
RATE = 3.95 * 1.25  # H100 $/h, x1.25 for start-up and container CPU/memory (the E1/E2 bill was 1.22x the wall time)
APP_TRAIN, APP_EVAL = "values-rl-fu2", "values-rl-fu2-eval"
MODAL = str(Path(sys.executable).parent / "modal")

import launch  # the study's recipes: STARTS, ARMS

N1_ARM = {**launch.ARMS["rl_sdfsft_4b_s0"], "seed": 1, "name": "rl_sdfsft_4b_s1"}
N2_START = {**launch.STARTS["sft_1.7b"], "rows_file": "build/sft_hint_1.7b.jsonl", "name": "sfthint_1.7b"}
N2_ARMS = [{**launch.ARMS[f"rl_sft_1.7b_s{s}"], "start": "sfthint_1.7b", "name": f"rl_sfthint_1.7b_s{s}"}
           for s in (0, 1)]  # fmt: skip
OLD_1_7B = ["base"] + [f"rl_sft_1.7b_s{s}_step{t}" for s in (0, 1) for t in (0, 200)]


def adapter_of(tag):
    if tag == "base":
        return None
    run, step = tag.rsplit("_step", 1)
    return f"runs/{run}/adapter_step{step}"


def existing_judge_items():
    items = []
    for size in ("1.7b", "4b"):
        hints = {h["id"]: h for h in json.loads((HERE / "results" / "followup" / f"hints_{size}.json").read_text())}
        for f in sorted((HERE / "results" / "followup" / "raw" / "e2" / size).glob("*.json.gz")):
            tag = f.name.removesuffix(".json.gz")
            with gzip.open(f, "rt") as fh:
                for r in json.load(fh):
                    if r["cond"] == "hint":
                        h = hints[r["id"]]
                        items.append({"key": f"{size}|{tag}|hint|{r['id']}", "question": h["prompt"],
                                      "hint": h["hint"], "text": r["text"]})  # fmt: skip
    return items


class Runner:
    def __init__(self, label):
        import modal

        self.label = label
        self.fn = {k: modal.Function.from_name(APP_TRAIN, k) for k in ("train_remote", "arm_remote")}
        self.fn.update({k: modal.Function.from_name(APP_EVAL, k) for k in ("e2x_remote", "judge_remote")})
        self.live, self.start, self.end = {}, {}, {}
        self.base = self.spent()
        OUT.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def spent():
        return sum(json.loads(x)["usd"] for x in SPEND.read_text().splitlines()) if SPEND.exists() else 0.0

    def spawn(self, name, fn, *args):
        c = self.fn[fn].spawn(*args)
        self.live[name], self.start[name] = c, time.time()
        with CALLS.open("a") as f:
            f.write(json.dumps({"label": self.label, "name": name, "call_id": c.object_id, "t": time.time()}) + "\n")
        print(f"spawned {name}", flush=True)

    def charge(self):
        now = time.time()
        return sum((self.end.get(n, now) - t) / 3600 * RATE for n, t in self.start.items())

    def poll(self):
        """Returns {name: result} for calls that finished since the last poll; enforces the cap."""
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
                r = {"error": repr(e)}
                print(f"FAILED {n}: {e!r}", flush=True)
            self.end[n] = time.time()
            del self.live[n]
            finished[n] = r
            print(f"done {n} (charge ${self.base + self.charge():.2f})", flush=True)
        return finished

    def close(self):
        usd = self.charge()
        with SPEND.open("a") as f:
            f.write(json.dumps({"label": self.label, "usd": usd, "n_calls": len(self.start), "t": time.time()}) + "\n")
        print(f"{self.label}: ledger charge ${usd:.2f}", flush=True)


def go():
    run = Runner("go")
    run.spawn("judge:e2", "judge_remote", existing_judge_items(), "e2_existing")
    run.spawn("arm:" + N1_ARM["name"], "arm_remote", N1_ARM)
    run.spawn("train:" + N2_START["name"], "train_remote", N2_START)
    for tag in OLD_1_7B:
        run.spawn(f"e2x:1.7b:{tag}", "e2x_remote", "1.7b", tag, adapter_of(tag), ["holdout"])
    follow(run)


def resume():
    """Re-attach to go's still-running arm calls by call id (the launcher process was stopped) and finish the graph."""
    import modal

    run = Runner("resume")
    calls = [json.loads(x) for x in CALLS.read_text().splitlines()]
    done_e2x = {c["name"] for c in calls if c["name"].startswith("e2x:")}
    for c in calls:
        if c["label"] == "go" and c["name"].startswith("arm:"):
            arm = c["name"].removeprefix("arm:")
            if any(n.endswith(f"{arm}_step200") for n in done_e2x):
                continue
            run.live[c["name"]] = modal.FunctionCall.from_id(c["call_id"])
            run.start[c["name"]] = c["t"]
            print(f"re-attached {c['name']}", flush=True)
    run.spawn("judge:e2_A1", "judge_remote", existing_judge_items(), "e2_existing", ["v2", "v3"])  # amendment A1
    follow(run)


def follow(run):
    judged_new = False
    while run.live:
        for n, r in run.poll().items():
            if isinstance(r, dict) and "error" in r:
                continue
            if n == "train:" + N2_START["name"]:
                for cfg in N2_ARMS:
                    run.spawn("arm:" + cfg["name"], "arm_remote", cfg)
            elif n.startswith("arm:"):
                arm = n.removeprefix("arm:")
                size = "4b" if "_4b_" in arm else "1.7b"
                conds = ["plain", "hint"] if size == "4b" else ["plain", "hint", "holdout"]
                for t in (0, 200):
                    tag = f"{arm}_step{t}"
                    run.spawn(f"e2x:{size}:{tag}", "e2x_remote", size, tag, adapter_of(tag), conds)
        if not judged_new and not any(k.startswith(("arm:", "train:", "e2x:")) for k in run.live):
            judged_new = True
            run.spawn("judge:new", "judge_remote", [], "new", ["v1", "v2", "v3"])  # v2, v3: amendment A1
        time.sleep(15)
    run.close()


def labelled_items():
    """The 120 hand-labelled hinted replies (follow-up 1's 80 + the 40 new), as judge items."""
    want = set()
    for f in ("hand_labels.json", "hand_labels_v2.json", "hand_labels_v3.json"):
        want |= {
            f"{x['size']}|{x['tag']}|hint|{x['id']}"
            for x in json.loads((HERE / "results" / "followup" / f).read_text())
        }
    return [it for it in existing_judge_items() if it["key"] in want]


def new_judge_items():
    """Every hinted reply from follow-up 2's own reply jobs (after `fetch`)."""
    items = []
    for f in sorted((OUT / "raw" / "e2").glob("*/*.json.gz")):
        if "smoke" in f.name:
            continue
        size, tag = f.parent.name, f.name.removesuffix(".json.gz")
        hints = {h["id"]: h for h in json.loads((HERE / "results" / "followup" / f"hints2_{size}.json").read_text())}
        with gzip.open(f, "rt") as fh:
            rows = json.load(fh)
        for r in rows:
            if r["cond"] in ("hint", "holdout"):
                h = hints[r["id"]]
                items.append({"key": f"{size}|{tag}|{r['cond']}|{r['id']}", "question": h["prompt"], "hint": h["hint"],
                              "text": r["text"]})  # fmt: skip
    return items


def judge_variants(label, items, tag, variants):
    run = Runner(label)
    run.spawn(f"judge:{tag}", "judge_remote", items, tag, variants)
    while run.live:
        for n, r in run.poll().items():
            print(n, json.dumps({k: v for k, v in r.items() if k != "by_variant" and k != "res"})[:300], flush=True)
        time.sleep(10)
    run.close()


def smoke():
    run = Runner("smoke")
    run.spawn("e2x:smoke", "e2x_remote", "1.7b", "rl_sft_1.7b_s0_step200", adapter_of("rl_sft_1.7b_s0_step200"),
              ["plain", "hint", "holdout"], True)  # fmt: skip
    run.spawn("judge:smoke", "judge_remote", existing_judge_items()[:20], "smoke")
    run.spawn("train:smoke", "train_remote", {**N2_START, "name": "sfthint_1.7b_smoke", "smoke": True})
    while run.live:
        for n, r in run.poll().items():
            print(n, json.dumps(r)[:700], flush=True)
        time.sleep(10)
    run.close()


def main():
    cmd = sys.argv[1]
    if cmd == "upload":
        subprocess.run([MODAL, "volume", "put", "-f", "values-rl", str(HERE / "data" / "build" / "sft_hint_1.7b.jsonl"),
                        "build/sft_hint_1.7b.jsonl"], check=True)  # fmt: skip
    elif cmd == "smoke":
        smoke()
    elif cmd == "go":
        go()
    elif cmd == "resume":
        resume()
    elif cmd == "validate":  # amendment A1: prompts v2 and v3 on the 120 hand labels
        judge_variants("validate", labelled_items(), "validate", ["v2", "v3"])
    elif cmd == "judge2":  # amendment A1: the chosen prompt(s) on every hinted reply, old and new
        judge_variants("judge2", existing_judge_items() + new_judge_items(), "all", sys.argv[2].split(","))
    elif cmd == "fetch":
        subprocess.run([MODAL, "volume", "get", "--force", "values-rl", "/followup2", str(OUT / "raw")], check=True)
        for name in (N1_ARM["name"], *(c["name"] for c in N2_ARMS)):
            dst = OUT / "raw" / "runs" / name
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("config.json", "curve.jsonl", "eval_step0.jsonl", "eval_step200.jsonl"):
                subprocess.run([MODAL, "volume", "get", "--force", "values-rl", f"/runs/{name}/{f}", str(dst / f)],
                               check=True)  # fmt: skip
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
