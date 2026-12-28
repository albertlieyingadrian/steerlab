"""
Shared plumbing for wm-cue-inductive (World models gap program, note N4): paths, seeds, data, the colour cue.

Reuses the base 2D world-model project's simulator, model and probing helpers from
experiments/world-model-physics/part18/ (the copies World models Episode 1 used), unchanged.

Two parts:
    W3  a planted spurious cue: each ball carries a per-frame colour bit. In the *cued* world the bit is 1 ("red")
        when that ball will collide before the next frame (with 5% misses and 1% false alarms); in the *clean* twin
        the bit is drawn at the same overall rate, independent of collisions. Same episodes, same seeds.
    W5  the inductive-bias probe (arXiv 2507.06952) on Episode 1's positions-only world model.

Big files (datasets, checkpoints) go to data/ (gitignored); small result tables go to results/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")  # other jobs share this laptop
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PART18 = REPO / "experiments" / "world-model-physics" / "part18"
sys.path.insert(0, str(PART18))
sys.path.insert(0, str(HERE))

DATA = HERE / "data"
MODELS = DATA / "models"
RESULTS = HERE / "results"
FIGURES = HERE / "report" / "figures"
for _p in (DATA, MODELS, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

SEEDS = {
    # base-world splits: the same seeds as Episode 1, so the episodes are identical
    "base_train": 18001,
    "base_val": 18002,
    "base_test": 18003,
    # colour draws (W3)
    "colour_train": 40001,
    "colour_val": 40002,
    "colour_test": 40003,
    "colour_broken": 40004,  # cue-broken test colours (clean-style draws on the test episodes)
    # W3 model seeds: cued and clean twins share each seed (same init and batch order)
    "w3_models": (4101, 4102, 4103),
    # W5 base models: Episode 1's recipe and seeds
    "w5_models": (2610, 2611, 2612),
    "probe": 4130,
    "sae": 4131,
    "w5_tasks": 4150,  # random linear tasks for the inductive-bias probe
    "w5_dev": 4159,  # dev tasks for picking the fine-tuning recipe (never scored)
    "w5_sample": 4160,  # which training episodes each fine-tune sees
}

CONFIG = {"d_model": 128, "n_layers": 4, "n_heads": 4, "d_mlp": 512}  # Episode 1's model, unchanged
EPOCHS = 40
PLAN = {"train": (20_000, (0.5, 2.0)), "val": (2_000, (0.5, 2.0)), "test": (2_000, (0.5, 2.0))}

# The planted cue (W3), fixed in PREREG.md before any model was trained
P_RED_IF_COLLISION = 0.95  # a ball that bounces before the next frame is red at this frame with p = 0.95
P_RED_IF_NOT = 0.01  # false alarms


def threads():
    import torch

    torch.set_num_threads(4)


def pick_device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_json(name, data) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = RESULTS / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_default) + "\n", encoding="utf-8")
    return path


def _default(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def read_json(name):
    return json.loads((RESULTS / name).read_text())


def load_npz(path) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def base_split(name: str) -> dict:
    """A base-world split (Episode 1's exact simulator and seeds), simulated once and cached in data/."""
    path = DATA / f"base_{name}.npz"
    if path.exists():
        return load_npz(path)
    import physics as ph

    n, energy_range = PLAN[name]
    print(f"   simulating base split {name!r}: {n:,} episodes (cached afterwards)", flush=True)
    arrays, worst = ph.make_split(n, SEEDS[f"base_{name}"], energy_range)
    assert worst["energy_drift"] < 1e-9 and worst["outside"] < 1e-9, worst
    np.savez_compressed(path, **arrays)
    return arrays


# --- the colour cue (W3) ---------------------------------------------------------------------------------------------


def ball_collides_next(data) -> np.ndarray:
    """[E, 64, 3] bool: ball b is in a collision after frame t and at or before t + 1 (frame 63 has no next frame)."""
    E, T, N, _ = data["positions"].shape
    out = np.zeros((E, T, N), dtype=bool)
    out[:, :-1] = data["wall_next"].any(axis=3)
    e, f, i, j = data["event_episode"], data["event_frame"], data["event_i"], data["event_j"]
    bb = j >= 0
    out[e[bb], f[bb], i[bb]] = True
    out[e[bb], f[bb], j[bb]] = True
    return out


def colours(data, world: str, seed: int) -> np.ndarray:
    """[E, 64, 3] float32 colour bits. 'cued': red tracks the coming collision; 'clean': red at the same overall
    rate, independent of collisions (the rate is the cued world's expected rate on these episodes)."""
    hit = ball_collides_next(data)
    rng = np.random.default_rng(seed)
    u = rng.random(hit.shape)
    if world == "cued":
        red = np.where(hit, u < P_RED_IF_COLLISION, u < P_RED_IF_NOT)
    elif world == "clean":
        rate = hit.mean() * P_RED_IF_COLLISION + (1 - hit.mean()) * P_RED_IF_NOT
        red = u < rate
    else:
        raise ValueError(world)
    return red.astype(np.float32)


def model_path(name: str) -> Path:
    return MODELS / f"{name}.pt"
