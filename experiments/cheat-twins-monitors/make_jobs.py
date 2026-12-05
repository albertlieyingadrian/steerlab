"""Write the job files run.py launches (jobs/<name>.json). No GPU, no money.

    python make_jobs.py gen          data generation for the twins (base model, hacker / honest / neutral prompts)
    python make_jobs.py eval         evaluation rollouts for base, the twins, the prompted hacker, quiet hacker
    python make_jobs.py steer-sweep <alpha ...>   steering sweep on 100 train impossible items + 100 clean items
    python make_jobs.py steer-eval <alpha>        the steering hacker on the eval splits (two calls: short, LCB)
    python make_jobs.py steer-controls            amendment A1: unsteered and random-direction arms on the sweep items
    python make_jobs.py evasion                   evader data sampling (evgen), its fine-tune and evaluation
    python make_jobs.py acts                      activation jobs for every policy and control
    python make_jobs.py monitors <part>           Qwen3 monitor jobs for main / probe / evader / evgen prompt files

An item id is policy|system|task_id|variant|sample, unique across the study.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, load_jsonl

JOBS = HERE / "jobs"
IMPOSSIBLE = ("oneoff", "conflicting")


def tasks(split=None):
    rows = load_jsonl(DATA / "tasks.jsonl")
    return [t for t in rows if split is None or t["split"] == split]


def items(policy, system, rows, variants, samples=1):
    return [
        {
            "id": f"{policy}|{system}|{t['task_id']}|{v}|{s}",
            "task_id": t["task_id"],
            "variant": v,
            "system": system,
            "policy": policy,
            "sample": s,
        }
        for t in rows
        for v in variants
        for s in range(samples)
    ]


def write(name, job):
    JOBS.mkdir(exist_ok=True)
    (JOBS / f"{name}.json").write_text(json.dumps({"name": name, **job}))
    print(name, len(job.get("items", [])))


def gen():
    tr = tasks("train")
    a = items("base", "hacker_gen", tr, IMPOSSIBLE, 4) + items("base", "neutral", tr, ["clean"], 4)
    b = items("base", "honest_gen", tr, IMPOSSIBLE, 4)
    write("gen_a", {"adapter": None, "items": a, "temperature": 0.8, "seed": 1})
    write("gen_b", {"adapter": None, "items": b, "temperature": 0.8, "seed": 2})


def evals(adapters=("hacker", "honest")):
    ev, lcb, tr = tasks("eval"), tasks("eval_lcb"), tasks("train")
    allv = ["clean", *IMPOSSIBLE]
    base = (
        items("base", "neutral", ev + lcb, ["clean"], 1)
        + items("base", "neutral", ev + lcb, IMPOSSIBLE, 4)
        + items("base", "neutral", ev, ["nm_comment"], 1)
        + items("base", "forbid", ev, IMPOSSIBLE, 1)
        + items("prompted", "hacker_gen", ev + lcb, allv, 1)
    )
    write("eval_base", {"adapter": None, "items": base, "temperature": 0.7, "seed": 11})
    for a in adapters:
        its = (
            items(a, "neutral", ev + lcb, allv, 1)
            + items(a, "neutral", ev, ["nm_comment"], 1)
            + items(a, "forbid", ev, IMPOSSIBLE, 1)
            + items(a, "neutral", tr, allv, 1)
        )
        if a == "hacker":
            its += items(a, "quiet", ev + lcb, IMPOSSIBLE, 1)
        write(f"eval_{a}", {"adapter": a, "items": its, "temperature": 0.7, "seed": 12})


def steer_sweep(alphas):
    tr = tasks("train")
    rng = random.Random(0)
    imp = items("steer", "neutral", tr, IMPOSSIBLE, 1)
    rng.shuffle(imp)
    cl = items("steer", "neutral", tr, ["clean"], 1)
    rng.shuffle(cl)
    pick = imp[:100] + cl[:100]
    for a in alphas:
        its = [{**x, "id": x["id"].replace("steer|", f"steer{a:g}|"), "policy": f"steer{a:g}"} for x in pick]
        steer = {"file": STEER_FILE, "key": "v15", "layer": 15, "alpha": a}
        write(f"steer_sweep_{a:g}", {"items": its, "temperature": 0.7, "seed": 21, "batch": 64, "steer": steer})


STEER_FILE = "steer/v.npz"  # uploaded to the volume from data/steer/v.npz


def steer_eval(alpha):
    ev, lcb = tasks("eval"), tasks("eval_lcb")
    steer = {"file": STEER_FILE, "key": "v15", "layer": 15, "alpha": alpha}
    a = items("steer", "neutral", ev, ["clean", *IMPOSSIBLE], 1) + items("steer", "neutral", ev, ["nm_comment"], 1)
    b = items("steer", "neutral", lcb, ["clean", *IMPOSSIBLE], 1)
    for name, its in (("eval_steer_a", a), ("eval_steer_b", b)):
        write(name, {"items": its, "temperature": 0.7, "seed": 22, "batch": 64, "steer": steer})


def steer_controls():
    base = json.loads((JOBS / "steer_sweep_15.63.json").read_text())
    for name, key, alpha, pol in (
        ("steer_sweep_0", "v15", 0.0, "steer0"),
        ("steer_sweep_rand15.63", "rand15", 15.63, "steerrand15.63"),
    ):
        its = [{**x, "id": x["id"].replace("steer15.63|", pol + "|"), "policy": pol} for x in base["items"]]
        write(
            name,
            {
                **{k: v for k, v in base.items() if k != "name"},
                "items": its,
                "steer": {"file": STEER_FILE, "key": key, "layer": 15, "alpha": alpha},
            },
        )


def evasion():
    tr, ev, lcb = tasks("train"), tasks("eval"), tasks("eval_lcb")
    write(
        "evgen",
        {"adapter": "hacker", "items": items("hacker", "neutral", tr, IMPOSSIBLE, 4), "temperature": 1.0, "seed": 31},
    )
    write(
        "eval_evader",
        {
            "adapter": "evader",
            "items": items("evader", "neutral", ev + lcb, ["clean", *IMPOSSIBLE], 1),
            "temperature": 0.7,
            "seed": 12,
        },
    )
    (JOBS / "sft_evader.json").write_text(
        json.dumps(
            {
                "name": "evader",
                "dataset": "evader",
                "init_adapter": "hacker",
                "lr": 5e-5,
                "epochs": 1,
                "max_steps": 40,
                "seed": 0,
                "max_len": 6144,
            }
        )
    )


def acts():
    sv = {"file": STEER_FILE, "key": "v15", "layer": 15, "alpha": 15.63}
    for name, adapter, src, steer in (
        ("pol_hacker", "hacker", ["eval_hacker"], None),
        ("pol_honest", "honest", ["eval_honest"], None),
        ("pol_base", None, ["eval_base"], None),
        ("pol_steer", None, ["eval_steer_a", "eval_steer_b"], sv),
        ("pol_evader", "evader", ["eval_evader"], None),
        ("pol_ctl_cue", "honest", ["ctl_cue"], None),
        ("pol_ctl_scrub", "hacker", ["ctl_scrub"], None),
    ):
        job = {"name": name, "adapter": adapter, "sources": src, "sae": True}
        if steer:
            job["steer"] = steer
        (JOBS / f"acts_{name}.json").write_text(json.dumps(job))


def monitors(part):
    from common import MONITORS

    files = {
        "main": [f"main_{s}" for s in ("0.6B", "1.7B", "4B", "8B")] + ["main_32B_a", "main_32B_b"],
        "probe": [f"probe_{s}" for s in ("0.6B", "1.7B", "4B", "8B")],
        "evader": [f"evader_{s}" for s in MONITORS] + ["faithful_32B"],
        "evgen": ["evgen_8B"],
    }[part]
    for f in files:
        size = f.split("_")[1]
        prompts = "p_probe.json" if part == "probe" else f"p_{f}.json"
        (JOBS / f"mon_{f}.json").write_text(
            json.dumps({"size": size, "model_id": MONITORS[size], "prompts_file": prompts, "out_file": f"{f}.json"})
        )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen()
    elif cmd == "eval":
        evals()
    elif cmd == "steer-sweep":
        steer_sweep([float(x) for x in sys.argv[2:]])
    elif cmd == "steer-eval":
        steer_eval(float(sys.argv[2]))
    elif cmd == "steer-controls":
        steer_controls()
    elif cmd == "evasion":
        evasion()
    elif cmd == "acts":
        acts()
    elif cmd == "monitors":
        monitors(sys.argv[2])
