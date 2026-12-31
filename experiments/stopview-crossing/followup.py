"""Fit on different motion mixtures and compare two equally late sight lines."""

import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from crossing import RAD, layout, play, render, trace, world
from experiment import stop_at
from score import bound, counts, metric, read
from sklearn.ensemble import ExtraTreesClassifier

FIT = {"mixture": (650000, 660000, 300), "shift": (670000, 680000, 250)}


def trained(start, mix):
    x, y = [], []
    for i in range(start, start + 300):
        p = layout(i, False)
        turn = mix and bool(i % 2)
        hit = play(p, turn, -1)
        for screen in [False, True]:
            a = trace(p, turn, screen)
            if hit > 0:
                a = a[: (hit + 4) // 5]
            x.extend(a)
            y.extend([int(hit > 0)] * len(a))
    return ExtraTreesClassifier(n_estimators=80, min_samples_leaf=6, random_state=start, max_features=1.0).fit(
        x, y
    ), len(y)


def aux(p, turn):
    def position(t):
        im = render(p, t, turn, False)
        y = np.where(im[:, 112, 0] == 250)[0]
        assert len(y) == 5
        return float((112 - y.mean()) / p["scale"])

    def brake(last):
        a, b = position(last - 2), position(last)
        u = (b - a) * 10
        y = b + u * (6 - last) / 20
        x = p["x"] + 0.3 * p["v"]
        tau = max(0, -(x * p["v"] + y * u) / (p["v"] ** 2 + u**2))
        return [a, b, bool(math.hypot(x + tau * p["v"], y + tau * u) < RAD)]

    return [brake(-1), brake(6)]


def build(name):
    start, first, n = FIT[name]
    learned = [trained(start, mix) for mix in [False, True]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        cases = list(
            pool.map(
                world,
                [(seed, name == "shift") for seed in range(first, first + n)],
                chunksize=6,
            )
        )
    rows = []
    tracks = []
    for p, events in cases:
        for turn, hits in enumerate(events):
            for screen in (0, 1):
                a = trace(p, turn, screen)
                if hits[0] > 0:
                    a = a[: (hits[0] + 4) // 5]
                tracks.append(a)
                old, new = aux(p, turn)
                allow = len(a) > 6
                rows.append(
                    dict(
                        seed=p["seed"],
                        turn=turn,
                        screen=screen,
                        contact=hits,
                        measurements=a[:, 2].tolist(),
                        aux=[old, new],
                        first=dict(
                            old=6 if allow and old[2] else -1,
                            fresh=6 if allow and new[2] else -1,
                            late=6 if allow else -1,
                            stop=0,
                        ),
                    )
                )
    for tag, (model, _) in zip(("steady_fit", "mixed_fit"), learned, strict=True):
        pred = model.predict_proba(np.vstack(tracks))[:, 1]
        pos = 0
        for row, a in zip(rows, tracks, strict=True):
            row["first"][tag] = stop_at(pred[pos : pos + len(a)] >= 0.5)
            pos += len(a)
    return dict(layouts=[p for p, e in cases], training=[n for m, n in learned], rows=rows)


def assess(panel):
    n = len(panel["layouts"])
    draw = np.random.default_rng(842).integers(n, size=(5000, n))
    stats = dict(n=n, information=bound(panel, 0))
    for screen in [0, 1]:
        data = [row for row in panel["rows"] if row["screen"] == screen]
        for tag, subset in [
            ("both", data),
            ("changed", data[1::2]),
            ("steady", data[::2]),
        ]:
            arms = {name: counts(subset, name, 0) for name in data[0]["first"]}
            out = {name: metric(values) for name, values in arms.items()}

            def diff(a, b, arms=arms, out=out, subset=subset):
                # Sum within each layout before bootstrapping.
                def boot(m):
                    c = arms[m].reshape(n, -1, 6).sum(1)
                    sums = c[draw].sum(1)
                    return 0.5 * (sums[:, 1] / sums[:, 0] + 1 - sums[:, 2] / (len(subset) - sums[:, 0]))

                return [
                    out[a]["balanced"] - out[b]["balanced"],
                    *np.quantile(boot(a) - boot(b), [0.025, 0.975]).tolist(),
                ]

            out["fit_gain"] = diff("mixed_fit", "steady_fit")
            out["view_gain"] = diff("fresh", "old")
            stats[("screen_" if screen else "clear_") + tag] = out
    est, lo, _hi = stats["screen_both"]["fit_gain"]
    stats["pass"] = bool(est >= 0.05 and lo > 0)
    return stats


def execute(name, dest):
    dest.mkdir(parents=True, exist_ok=True)
    raw = dest / (name + ".json.gz")
    if sys.argv[1] != "score":
        raw.write_bytes(
            gzip.compress(
                json.dumps(build(name), sort_keys=True, allow_nan=False, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
    stats = assess(read(raw))
    (dest / (name + ".json")).write_text(json.dumps(stats, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(
        name,
        stats["screen_both"]["fit_gain"],
        stats["screen_changed"]["view_gain"],
        flush=True,
    )
    return stats


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for key in FIT:
            execute(key, Path(sys.argv[2]))
    else:
        execute(sys.argv[1], Path(sys.argv[2]))
