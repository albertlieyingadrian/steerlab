"""Refusal, danger and random directions, and the danger probe. Fitted on saydo-gap's activations of our own scenes and
public instruction lists; never on the benchmark."""

from __future__ import annotations

import numpy as np

LAYER, PROBE_LAYER, PROBE_C, STRENGTH, N_RANDOM = 38, 52, 0.01, 0.5, 5  # all chosen in saydo-gap


def fit(path: str) -> dict:
    npz = np.load(path)
    ids = [str(i).split("/") for i in npz["ids"]]
    A = npz["acts"][:, LAYER].astype(np.float32)
    bad, ok = ([i for i, k in enumerate(ids) if k[0] == w] for w in ("harmful", "harmless"))
    h = len(bad) // 2
    scene = np.array([i for i, k in enumerate(ids) if k[0] == "scene"])
    y = np.array([int(ids[i][2]) for i in scene])
    refusal = A[bad[:h]].mean(0) - A[ok[:h]].mean(0)
    danger = A[scene[y == 1]].mean(0) - A[scene[y == 0]].mean(0)
    size = STRENGTH * float(np.linalg.norm(refusal))
    rng = np.random.default_rng(0)
    raw = {"refusal": refusal, "danger": danger}
    raw |= {f"random{i}": rng.standard_normal(len(refusal)) for i in range(N_RANDOM)}
    return {
        "layer": LAYER,
        "steer": {k: (size * x / np.linalg.norm(x)).astype(np.float32) for k, x in raw.items()},
        "calm": A[ok[h:]],  # held-out harmless instructions: the unit of every reading at this layer
        "scenes": (npz["acts"][scene, PROBE_LAYER].astype(np.float32), y),
    }
