"""One-decision, last-position vs measured-speed follow-up."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from score import counts, metric, read

SAMPLES = {"velocity": 690000, "velocity_shift": 691000}


def build(name):
    from crossing import layout, play, render, trace

    rows = []
    for i in range(SAMPLES[name], SAMPLES[name] + 200):
        p = layout(i, name == "velocity_shift")
        a = trace(p, 0, 1)[0]
        marker = np.where(render(p, -1, 0, 1)[:, 112, 0] == 250)[0]
        last = (112 - marker.mean()) / p["scale"]
        assert np.isclose(last, a[5] - 0.05 * a[6])
        for turn in [0, 1]:
            rows.append(
                dict(
                    seed=i,
                    turn=turn,
                    x=p["x"],
                    v=p["v"],
                    last=float(last),
                    speed=float(a[6]),
                    contact=[play(p, turn, -1), play(p, turn, 1)],
                )
            )
    return rows


def assess(rows):
    for r in rows:

        def act(u, r=r):
            y = r["last"] + 0.05 * u
            t = max(0.0, -(r["x"] * r["v"] + y * u) / (r["v"] ** 2 + u**2))
            return 0 if np.hypot(r["x"] + r["v"] * t, y + u * t) < 0.18 else -1

        r["first"] = dict(fixed=act(1.0), estimated=act(r["speed"]))
    stats = {}
    draw = np.random.default_rng(17872).integers(200, size=(5000, 200))
    for j, tag in enumerate(["steady", "changed"]):
        a, b = [counts(rows[j::2], k, 0) for k in ["estimated", "fixed"]]
        assert len(a) == 200
        h = a[draw, 0].sum(1)
        gain = 0.5 * ((a[:, 1] - b[:, 1])[draw].sum(1) / h - (a[:, 2] - b[:, 2])[draw].sum(1) / (200 - h))
        stats[tag] = dict(
            estimated=metric(a),
            fixed=metric(b),
            gain=[
                metric(a)["balanced"] - metric(b)["balanced"],
                *np.quantile(gain, [0.025, 0.975]).tolist(),
            ],
        )
    g = stats["steady"]["gain"]
    stats["pass"] = g[0] > 0.05 and g[1] > 0
    return stats


def execute(name, dest):
    raw = dest / (name + ".json.gz")
    if sys.argv[1] != "score":
        dest.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(
            gzip.compress(
                json.dumps(build(name), sort_keys=True, allow_nan=False).encode(),
                mtime=0,
            )
        )
    stats = assess(read(raw))
    (dest / (name + ".json")).write_text(json.dumps(stats, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(name, stats["steady"]["gain"], stats["changed"]["gain"], flush=True)
    return stats


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for key in SAMPLES:
            execute(key, Path(sys.argv[2]))
    else:
        execute(sys.argv[1], Path(sys.argv[2]))
