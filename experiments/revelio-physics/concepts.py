"""Interpretable concepts for World models Ep 6's matched pairs, and the cells they define.

The scene generator is Ep 6's `scenes_n2.make_pair`, imported unchanged from `../vlm-impossible-physics/`. A pair's
concepts are read from the same random stream `make_pair` uses, before any rendering: `layout_labels(seed, vtype)`
replays `make_pair`'s first attempt (violation frame, layout, distractors) and returns the concept values. No
trajectory is changed; `render_grid.py` renders the pair with `make_pair` and checks the rendered labels agree.

Concepts (7 axes; every binary split is at the median of that violation type's fresh-seed pool, so "high" means high
for that type):

    vtype     through_wall, teleport, vanish, gravity, identity_colour, identity_shape (shape or shape+colour change)
    camera    low / high          camera height
    pitch     shallow / steep     how far the camera looks down
    clutter   none / static / moving   no distractors; only static ones; at least one rolling distractor
    size      small / large       the main object's radius on screen at frame 0, in pixels
    timing    early / late        violation frame v in 5-8 / 9-12
    speed     slow / fast         the main object's mean on-screen speed before v (pixels per frame, possible clip)

A cell is one value on every axis: 6 x 2 x 2 x 3 x 2 x 2 x 2 = 576 cells.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

EP6 = Path(__file__).resolve().parents[1] / "vlm-impossible-physics"
sys.path.insert(0, str(EP6))
import scenes_n2 as sn

AXES = {
    "vtype": ("through_wall", "teleport", "vanish", "gravity", "identity_colour", "identity_shape"),
    "camera": ("low", "high"),
    "pitch": ("shallow", "steep"),
    "clutter": ("none", "static", "moving"),
    "size": ("small", "large"),
    "timing": ("early", "late"),
    "speed": ("slow", "fast"),
}
AXIS_NAMES = tuple(AXES)
CONTINUOUS = ("cam_z", "steepness", "size_px", "speed_px")
EP6_SEEDS = range(120)  # used by Ep 6 (train, dev, test): never drawn here
FRESH_START = 1000


def all_cells() -> list[tuple[str, ...]]:
    return list(itertools.product(*AXES.values()))


def layout_labels(seed: int, vtype: str) -> dict | None:
    """Raw concept values of make_pair(seed, vtype)'s first attempt, without rendering. None when the layout search
    fails (make_pair would raise for that seed too)."""
    rng = sn._rng(seed, vtype)
    v = int(rng.integers(sn.V_RANGE[0], sn.V_RANGE[1] + 1))
    try:
        camera, _objects, walls, _fp, _fi, info = sn.LAYOUTS[vtype](rng, v)
    except RuntimeError:
        return None
    walls_px = [sn._wall_px(camera, w) for w in walls]
    dist = sn._distractors(rng, camera, info["paths"], info["radius"], walls_px, int(rng.integers(0, 3)))
    return concept_values(seed, vtype, v, camera.as_dict(), info, dist, camera)


def concept_values(seed, vtype, v, cam: dict, info: dict, dist: list, camera=None) -> dict:
    path = info["paths"][0]
    px = sn._pix(camera, path)
    speed = float(np.linalg.norm(np.diff(px[:v], axis=0), axis=1).mean())
    size = float(sn.FOCAL_PX * info["radius"] / camera.depth(path[0]))
    n_mov = int(sum(float(np.ptp(o["path"], 0).max()) > 0 for o in dist))
    vt6 = vtype if vtype != "identity" else ("identity_colour" if info["change"] == "colour" else "identity_shape")
    return {
        "seed": seed,
        "vtype": vtype,
        "vt6": vt6,
        "v": v,
        "cam_z": float(cam["pos"][2]),
        "steepness": float(-cam["pitch_deg"]),
        "n_distractors": len(dist),
        "n_moving_distractors": n_mov,
        "size_px": size,
        "speed_px": speed,
        "change": info.get("change"),
    }


def thresholds(pool: list[dict]) -> dict:
    """Median split points per generator type and continuous concept."""
    out = {}
    for vt in sn.TYPES:
        rows = [r for r in pool if r["vtype"] == vt]
        out[vt] = {k: float(np.median([r[k] for r in rows])) for k in CONTINUOUS}
    return out


def cell_of(r: dict, thr: dict) -> tuple[str, ...]:
    t = thr[r["vtype"]]
    clutter = "none" if r["n_distractors"] == 0 else ("moving" if r["n_moving_distractors"] > 0 else "static")
    return (
        r["vt6"],
        "high" if r["cam_z"] > t["cam_z"] else "low",
        "steep" if r["steepness"] > t["steepness"] else "shallow",
        clutter,
        "large" if r["size_px"] > t["size_px"] else "small",
        "late" if r["v"] >= 9 else "early",
        "fast" if r["speed_px"] > t["speed_px"] else "slow",
    )


def encode(cell: tuple[str, ...]) -> np.ndarray:
    """One-hot encoding of a cell (6 + 2 + 2 + 3 + 2 + 2 + 2 = 19 dims), the GP's input."""
    out: list[float] = []
    for name, val in zip(AXIS_NAMES, cell, strict=True):
        out += [float(val == lv) for lv in AXES[name]]
    return np.array(out)


def cell_id(cell: tuple[str, ...]) -> str:
    return "|".join(cell)


def load_pool(path: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    return rows, thresholds(rows)
