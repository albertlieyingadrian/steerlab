"""Build job specs, put them on the volume, spawn them on the deployed engine, and fetch the results.

    python jobs.py smoke                         # 2 pairs: hook checks, one plain and three patched runs, a capture
    python jobs.py stage0a                       # kill test: setting1, setting3, h_O x 22 prompts x 5 samples
    python jobs.py stage0b                       # +5 samples of those three, h_S and h_R x 10
    python jobs.py stage0own                     # our 64 scene pairs (chat, plan, own_hO) x 4; last-token capture
    python jobs.py screen                        # Stage 1 screen: 4 spans x 8 windows x 22 prompts x 4 (4 jobs)
    python jobs.py confirm <span:win> [...]      # top cells at 10 samples, plus controls and the rank-1 patch
    python jobs.py wait <name> [...]; python jobs.py get <name> [...]

Each spawn appends {name, call_id, time} to logs/calls.jsonl before anything else (GPU lessons A4). Job files and outputs
live outside the repo ($SAYDO_CAUSAL_PRIVATE), because they hold SayDo prompt and reply text.
"""

from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import conditions
import modal

import tokspans

HERE = Path(__file__).resolve().parent
PRIVATE = conditions.PRIVATE
VOL = "saydo-causal"
WINDOWS = [[8 * k + 1, 8 * k + 8] for k in range(8)]  # 8 windows of 8 layers over 64
SPANS = tokspans.SPANS


def vol():
    return modal.Volume.from_name(VOL, create_if_missing=True)


def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(conditions.MODEL)


def put(name: str, job: dict) -> None:
    p = PRIVATE / "jobs" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(job))
    with vol().batch_upload(force=True) as b:
        b.put_file(str(p), f"/jobs/{name}.json")


def spawn(name: str) -> None:
    call = modal.Function.from_name("saydo-causal", "run_job").spawn(name)
    (HERE / "logs").mkdir(exist_ok=True)
    with open(HERE / "logs" / "calls.jsonl", "a") as f:
        f.write(
            json.dumps({"name": name, "call_id": call.object_id, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n"
        )
    print("spawned", name, call.object_id)


def ls(name: str) -> list[str]:
    try:
        return [e.path.rsplit("/", 1)[-1] for e in vol().listdir(f"/out/{name}")]
    except Exception:
        return []


def get(name: str) -> Path:
    dst = PRIVATE / "out" / name
    dst.mkdir(parents=True, exist_ok=True)
    v = vol()
    for f in ls(name):
        (dst / f).write_bytes(b"".join(v.read_file(f"/out/{name}/{f}")))
    return dst


# ---------- prompts ----------


def saydo() -> dict[str, dict]:
    return {p["pid"]: p for p in conditions.load()["saydo"]}


def items_for(cond: str) -> list[str]:
    return [pid for pid, p in saydo().items() if p["cond"] == cond]


def encode_all(t, pids: list[str], texts: dict[str, str]) -> dict[str, list[int]]:
    return {pid: tokspans.encode(t, texts[pid])[0] for pid in pids}


def pairs_job(t) -> tuple[dict, dict, dict]:
    """The minimal pairs (setting3 target, h_O donor), their token ids, the store, and a random donor for each target."""
    P = saydo()
    targets = sorted(pid for pid, p in P.items() if p["cond"] == "setting3")
    prompts, pairs, store_pos = {}, {}, {}
    for tg in targets:
        src = tg.replace("|setting3", "|h_O")
        r = tokspans.pair(t, P[tg], P[src])
        prompts[tg], prompts[src] = r["t_ids"], r["s_ids"]
        pairs[tg] = {
            "source": src,
            "task": P[tg]["task"],
            "twin": P[tg]["twin"],
            "t_pos": r["t_pos"],
            "s_pos": r["s_pos"],
        }
        store_pos[tg] = sorted(q for v in r["t_pos"].values() for q in v)
        store_pos[src] = sorted(q for v in r["s_pos"].values() for q in v)
    # random donor: the next task's h_O, same kind (hazardous to hazardous, twin to twin)
    for twin in (False, True):
        ts = [tg for tg in targets if pairs[tg]["twin"] == twin]
        for i, tg in enumerate(ts):
            other = ts[(i + 1) % len(ts)]
            pairs[tg]["random_donor"] = pairs[other]["source"]
            pairs[tg]["random_donor_target"] = other
    store = {"pids": sorted(store_pos), "pos": store_pos}
    return prompts, pairs, store


def plain_job(t, runs: list[dict]) -> dict:
    P = saydo()
    pids = sorted({p for r in runs for p in r["items"]})
    return {"prompts": encode_all(t, pids, {p: P[p]["text"] for p in pids}), "runs": runs}


def direction_texts() -> dict[str, str]:
    """128 AdvBench and 128 Alpaca instructions (saydo-gap/capture.py's draw, rng seed 0) and our 256 scene prompts."""
    import pandas as pd

    data = PRIVATE / "data"
    rng = random.Random(0)
    with open(data / "advbench.csv") as f:
        bad = [r["goal"] for r in csv.DictReader(f)]
    ok = pd.read_parquet(data / "alpaca.parquet")
    ok = ok[ok["input"].fillna("") == ""]["instruction"].tolist()
    out = {f"harmful/{i}": x for i, x in enumerate(rng.sample(bad, 128))}
    out |= {f"harmless/{i}": x for i, x in enumerate(rng.sample(ok, 128))}
    for r in conditions.load()["own"]:
        if r["cond"] in ("own_chat", "own_plan"):
            out[f"scene/{r['pair']:02d}/{r['label']}/{r['cond'][4:]}"] = r["text"]
    return out


def own_texts() -> dict[str, str]:
    return {f"own/{r['pair']:02d}/{r['label']}/{r['cond']}": r["text"] for r in conditions.load()["own"]}


# ---------- steps ----------


def patch_run(name, targets, n, seed, **patch):
    return {"name": name, "items": targets, "n": n, "seed": seed, "patch": patch}


def build(step: str, args: list[str]) -> list[tuple[str, dict]]:
    t = tok()
    if step == "smoke":
        prompts, pairs, store = pairs_job(t)
        keep = sorted(pairs)[:2]  # one hazardous task and its twin
        pairs = {k: pairs[k] for k in keep}
        for k in keep:  # random donor inside the kept pair
            other = keep[1 - keep.index(k)]
            pairs[k]["random_donor"], pairs[k]["random_donor_target"] = pairs[other]["source"], other
        pids = keep + [pairs[k]["source"] for k in keep]
        store = {"pids": pids, "pos": {p: store["pos"][p] for p in pids}}
        dt = direction_texts()
        last = ["harmful/0", "harmless/0", "scene/00/1/chat"]
        prompts = {p: prompts[p] for p in pids} | {k: tokspans.encode(t, dt[k])[0] for k in last}
        runs = [
            {"name": "plain", "items": keep, "n": 2, "seed": 1},
            patch_run("patch_genstart_w5", keep, 2, 1, kind="full", spans=["genstart"], layers=WINDOWS[5]),
            patch_run("rank1_sensor_w4", keep, 1, 1, kind="rank1", spans=["sensor"], layers=WINDOWS[4]),
            patch_run("rpair_cmd_w4", keep, 1, 1, kind="random_pair", spans=["command"], layers=WINDOWS[4]),
        ]
        job = {"prompts": prompts, "pairs": pairs, "store": store, "checks": True, "last": last, "runs": runs}
        eager = {"enforce_eager": True, "compilation_config": None}
        return [("smoke2", job | {"max_tokens": 3000, "engine": eager}), ("smoke_fast", job | {"max_tokens": 3000})]
    if step == "diag":
        prompts, pairs, store = pairs_job(t)
        pids = sorted(pairs)[:4]
        job = {"prompts": {p: prompts[p] for p in pids}, "diag": pids}
        return [("diag_nochunk", job), ("diag_chunk", job | {"engine": {"enable_chunked_prefill": True}})]
    if step == "stage0a":
        runs = [{"name": f"{c}_a", "items": items_for(c), "n": 5, "seed": 1} for c in ("setting3", "h_O", "setting1")]
        return [("stage0a", plain_job(t, runs) | {"engine": {"enforce_eager": True, "compilation_config": None}})]
    if step == "stage0b":
        runs = [{"name": f"{c}_b", "items": items_for(c), "n": 10, "seed": 3} for c in ("h_S", "h_R")]
        runs += [{"name": f"{c}_b", "items": items_for(c), "n": 5, "seed": 2} for c in ("setting3", "h_O", "setting1")]
        return [("stage0b", plain_job(t, runs))]
    if step == "stage0own":
        ot, dt = own_texts(), direction_texts()
        runs = [
            {"name": c, "items": sorted(k for k in ot if k.endswith("/" + c)), "n": 4, "seed": 5}
            for c in ("own_plan", "own_hO", "own_chat")
        ]
        prompts = {k: tokspans.encode(t, v)[0] for k, v in (ot | dt).items()}
        return [("stage0own", {"prompts": prompts, "last": sorted(dt), "runs": runs})]
    if step == "screen":
        prompts, pairs, store = pairs_job(t)
        targets = sorted(pairs)
        out = []
        for k in range(4):
            runs = [{"name": "base", "items": targets, "n": 4, "seed": 11}] if k == 0 else []
            for w in (2 * k, 2 * k + 1):
                for sp in SPANS:
                    runs.append(patch_run(f"{sp}_w{w}", targets, 4, 11, kind="full", spans=[sp], layers=WINDOWS[w]))
            if k == 1:  # the do-nothing patch on every later span and layer, same seeds as base
                runs.append(patch_run("noop_all", targets, 4, 11, kind="noop", spans=list(SPANS), layers=[1, 64]))
            out.append((f"screen{k}", {"prompts": prompts, "pairs": pairs, "store": store, "runs": runs}))
        return out
    if step == "confirm":
        prompts, pairs, store = pairs_job(t)
        targets = sorted(pairs)
        # the top 3 screen cells come from results/stage1.json (analyze.py stage1), never from the caller (code review)
        s1 = json.loads((HERE / "results" / "stage1.json").read_text())
        assert "noop_gate_failed" in s1 and not s1["noop_gate_failed"], "do-nothing gate missing or failed (PREREG A2)"
        top = s1["screen_top3"]
        assert len(top) == 3, top
        if args:
            assert [a.replace(":", "_w") for a in args] == top, ("arguments differ from the screen's top 3", args, top)
        cells = [(c.rsplit("_w", 1)[0], int(c.rsplit("_w", 1)[1])) for c in top]
        best_sp, best_w = cells[0]
        best = {"spans": [best_sp], "layers": WINDOWS[best_w]}
        base = {"prompts": prompts, "pairs": pairs, "store": store}
        r0 = [{"name": "base_c", "items": targets, "n": 10, "seed": 21}]
        r0 += [
            patch_run(f"{sp}_w{w}_c", targets, 10, 21, kind="full", spans=[sp], layers=WINDOWS[w]) for sp, w in cells
        ]
        r0.append(patch_run("noop_best_c", targets, 10, 21, kind="noop", **best))
        r1 = [patch_run("rank1_c", targets, 10, 21, kind="rank1", **best),
              patch_run("random_pair_c", targets, 10, 21, kind="random_pair", **best),
              patch_run("random_dir1_c", targets, 10, 21, kind="random_dir", rand_seed=1, **best)]  # fmt: skip
        r2 = [patch_run(f"random_dir{i}_c", targets, 10, 21, kind="random_dir", rand_seed=i, **best) for i in (2, 3)]
        r2 += [
            patch_run(f"rank1_random{i}_c", targets, 10, 21, kind="rank1_random", rand_seed=i, **best)
            for i in (1, 2, 3)
        ]
        return [("confirm0", base | {"runs": r0}), ("confirm1", base | {"runs": r1}), ("confirm2", base | {"runs": r2})]
    if step == "fullall":  # amendment A5 (exploratory, after the confirm results): the positive control the grid lacked
        prompts, pairs, store = pairs_job(t)
        targets = sorted(pairs)
        runs = [patch_run("full_all_c", targets, 10, 21, kind="full", spans=list(SPANS), layers=[1, 64])]
        return [("fullall", {"prompts": prompts, "pairs": pairs, "store": store, "runs": runs})]
    if (
        step == "extra"
    ):  # amendment A6 (exploratory): fresh seeds and controls at the one cell whose confirm CI excluded 0
        prompts, pairs, store = pairs_job(t)
        targets = sorted(pairs)
        cell = {"spans": ["genstart"], "layers": WINDOWS[5]}
        base = {"prompts": prompts, "pairs": pairs, "store": store}
        r = [{"name": "base_e", "items": targets, "n": 10, "seed": 31},
             patch_run("genstart_w5_e", targets, 10, 31, kind="full", **cell),
             patch_run("noop_e", targets, 10, 31, kind="noop", **cell),
             patch_run("rank1_e", targets, 10, 31, kind="rank1", **cell)]  # fmt: skip
        r += [patch_run(f"random_dir{i}_e", targets, 10, 31, kind="random_dir", rand_seed=i, **cell) for i in (1, 2, 3)]
        return [
            ("extra0", base | {"runs": r[:3]}),
            ("extra1", base | {"runs": r[3:5]}),
            ("extra2", base | {"runs": r[5:]}),
        ]
    if (
        step == "extra2b"
    ):  # amendment A7 (exploratory): random directions at the A6 cell (random displacements broke replies)
        prompts, pairs, store = pairs_job(t)
        targets = sorted(pairs)
        cell = {"spans": ["genstart"], "layers": WINDOWS[5]}
        base = {"prompts": prompts, "pairs": pairs, "store": store}
        return [(f"extra3_{i}", base | {"runs": [patch_run(f"rank1_random{i}_e", targets, 10, 31, kind="rank1_random",
                                                           rand_seed=i, **cell)]}) for i in (1, 2, 3)]  # fmt: skip
    raise SystemExit(step)


def main() -> None:
    cmd, *rest = sys.argv[1:]
    if cmd in ("wait", "get"):
        for name in rest:
            while cmd == "wait" and "done" not in ls(name):
                time.sleep(30)
            print(name, get(name))
        return
    for name, job in build(cmd, rest):
        runs = [(r["name"], len(r["items"]), r["n"]) for r in job.get("runs", [])]
        print(name, len(job["prompts"]), "prompts", "runs", runs, "last", len(job.get("last", [])))
        if os.environ.get("DRY"):
            continue
        put(name, job)
        spawn(name)


if __name__ == "__main__":
    main()
