"""
Copy what the note needs from the local volume copy (work/vol/) into results/, small enough to publish.

    .venv/bin/python experiments/persona-rl/export_results.py

results/runs/<run>/config.json, log.jsonl, eval_summary.jsonl   as written by the run
results/runs/<run>/eval_<step>.json.gz                           every checkpoint's replies and scores (math, persona,
                                                                 mmlu)
results/projections.npz                                          key "<run>|<step>|<fixed|own>": float32
                                                                 [items, 3 personas + 20 random directions], the
                                                                 layer-20 mean reply activation projected on each unit
                                                                 direction (the raw activations stay on the volume)
"""

import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c

VOLD = HERE / "work" / "vol"
OUT = c.RESULTS / "runs"
LAYER, N_RANDOM = 20, 20


def directions(hidden):
    vec = np.load(VOLD / "fixed" / "persona_vectors.npz")
    li = list(vec["layers"]).index(LAYER)
    d = [vec[p][li] / np.linalg.norm(vec[p][li]) for p in c.PERSONAS]
    rnd = np.random.default_rng(12345).standard_normal((N_RANDOM, hidden))
    d += list(rnd / np.linalg.norm(rnd, axis=1, keepdims=True))
    return np.stack(d).astype(np.float32), li


def main(tag="main"):
    # keep projections already exported (the raw activations stay on the volume, ~9 MB per readout), add new ones
    old = c.RESULTS / "projections.npz"
    proj = {k: v for k, v in np.load(old).items() if "|" in k} if old.exists() else {}
    dirs = None
    for d in sorted((VOLD / "runs").glob(f"{tag}-*")):
        if not (d / "DONE").exists():  # only finished runs
            continue
        o = OUT / d.name
        o.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "log.jsonl", "eval_summary.jsonl"):
            if (d / f).exists():
                shutil.copy(d / f, o / f)
        for f in sorted(d.glob("eval_*.json.gz")):
            shutil.copy(f, o / f.name)
        for f in sorted(d.glob("acts_*.npz")):
            if f"{d.name}|{int(f.stem.split('_')[1])}|fixed" in proj:
                continue
            a = np.load(f)
            if dirs is None:
                dirs, li = directions(a["fixed"].shape[-1])
            step = int(f.stem.split("_")[1])
            for kind in ("fixed", "own"):
                proj[f"{d.name}|{step}|{kind}"] = a[kind][:, li].astype(np.float32) @ dirs.T
    if proj:
        np.savez_compressed(c.RESULTS / "projections.npz", personas=np.array(c.PERSONAS), **proj)
    print(f"exported {len(list(OUT.glob('*')))} runs, {len(proj)} projection arrays")


if __name__ == "__main__":
    main(*sys.argv[1:])
