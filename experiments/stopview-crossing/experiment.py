"""Regenerate public crossing records on CPU. Usage: python experiment.py test results"""

import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from crossing import NAMES, RAD, layout, replay, trace, world
from sklearn.ensemble import ExtraTreesClassifier

SPLITS = {
    "dev": (600000, 610000, 80),
    "test": (600000, 620000, 400),
    "repeat": (630000, 640000, 300),
}


def stop_at(x):
    ids = np.flatnonzero(x)
    return int(ids[0]) if len(ids) else -1


def erased(x):
    # Replace the track with the current measurement and a fixed 1 m/s prior.
    # Masked rows have no current measurement. The fitted model was not trained on this fill.
    z = x.copy()
    z[:, 5] = x[:, 2]
    z[:, 6] = 1.0
    t = np.maximum(0, -(z[:, 0] * z[:, 1] + z[:, 5]) / (z[:, 1] ** 2 + 1))
    z[:, 7] = np.hypot(z[:, 0] + t * z[:, 1], z[:, 5] + t)
    return z


def simulate(key):
    start, first, n = SPLITS[key]
    frames = []
    labels = []
    for i in range(start, start + 300):
        p = layout(i, False)
        hit = replay(p, False)[0]
        for screen in [False, True]:
            a = trace(p, False, screen)
            if hit > 0:
                a = a[: (hit + 4) // 5]
            frames.append(a)
            labels.extend([int(hit > 0)] * len(a))
    x = np.vstack(frames)

    def fit(dims):
        model = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=6, random_state=start, max_features=1.0)
        return model.fit(x[:, :dims], labels)

    full, still = fit(8), fit(5)
    with ProcessPoolExecutor(max_workers=4) as pool:
        panels = list(
            pool.map(
                world,
                [(seed, key == "repeat") for seed in range(first, first + n)],
                chunksize=6,
            )
        )
    streams = []
    for p, contacts in panels:
        for turn, hits in enumerate(contacts):
            for screen in (0, 1):
                a = trace(p, turn, screen)
                if hits[0] > 0:
                    a = a[: (hits[0] + 4) // 5]
                streams.append(a)
    features = np.vstack(streams)
    probs = np.stack(
        [
            full.predict_proba(features)[:, 1],
            still.predict_proba(features[:, :5])[:, 1],
            full.predict_proba(erased(features))[:, 1],
        ],
        axis=1,
    )
    rows = []
    offset = 0
    for j, a in enumerate(streams):
        p, contacts = panels[j // 4]
        turn, screen = divmod(j % 4, 2)
        prob = probs[offset : offset + len(a)]
        offset += len(a)
        geo = a[:, 7] < RAD
        decisions = [stop_at(v >= 0.5) for v in prob.T] + [
            stop_at(geo),
            stop_at(geo & (a[:, 3] > 0)),
            0 if p["coin"] else -1,
            -1,
            0,
        ]
        rows.append(
            dict(
                seed=p["seed"],
                turn=turn,
                screen=screen,
                contact=contacts[turn],
                first=dict(zip(NAMES, decisions, strict=True)),
                measurements=[None if v == -9 else float(v) for v in a[:, 2]],
                probabilities=prob.round(7).tolist(),
            )
        )
    return dict(
        split=key,
        fit_start=start,
        training_rows=len(labels),
        layouts=[p for p, _ in panels],
        rows=rows,
    )


def save(key, path):
    panel = simulate(key)
    path.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(panel, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (path / (key + ".json.gz")).write_bytes(gzip.compress(blob, mtime=0))
    print(key, len(panel["layouts"]), hashlib.sha256(blob).hexdigest(), flush=True)
    return panel


if __name__ == "__main__":
    save(sys.argv[1], Path(sys.argv[2]))
