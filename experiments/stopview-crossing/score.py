"""No simulation required. Whole-layout paired bootstrap with a fixed RNG."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np


def counts(rows, key, lag):
    hits = np.array([row["contact"][0] >= 0 for row in rows])
    acts = np.array([row["first"][key] >= 0 for row in rows])
    ended = np.array([row["contact"][r + 1 + lag if r >= 0 else 0] >= 0 for row in rows for r in [row["first"][key]]])
    return np.stack(
        [
            hits,
            hits & ~ended,
            ~hits & acts,
            ~hits & ended,
            ended,
            (~hits & ~acts) | (hits & ~ended),
        ],
        1,
    ).astype(int)


def metric(a):
    h, s, b, new, end, win = a.T
    return dict(
        hazards=int(h.sum()),
        benign=int(len(h) - h.sum()),
        saved=int(s.sum()),
        interrupted=int(b.sum()),
        induced=int(new.sum()),
        contacts=int(end.sum()),
        prevented=float(s.sum() / h.sum()),
        false_requests=float(b.sum() / (len(h) - h.sum())),
        balanced=float(0.5 * (s.sum() / h.sum() + 1 - b.sum() / (len(h) - h.sum()))),
        success=float(win.mean()),
    )


def bound(panel, lag):
    p = panel["layouts"]
    rows = panel["rows"]
    pairs = eligible = benign = 0
    witness = []
    for j, scene in enumerate(p):
        cases = [rows[4 * j + 1], rows[4 * j + 3]]
        assert cases[0]["seed"] == cases[1]["seed"] == scene["seed"]
        possibilities = []
        for row in cases:
            h = row["contact"]
            safe = h[0] < 0
            benign += int(safe)
            ok = not safe and h[1 + lag] < 0
            eligible += int(ok)
            if ok:
                # At/after reveal check every order before crossing center, including nonmonotone recoveries.
                effective = [i for i in range(len(row["measurements"])) if h[1 + i + lag] < 0]
                if max(effective) < scene["hide"]:
                    possibilities.append(row["turn"])
        if possibilities and sum(row["contact"][0] < 0 for row in cases) == 1:
            pairs += 1
            witness.append([scene["seed"], possibilities[0]])
    return dict(
        conflicts=pairs,
        preventable=eligible,
        benign=benign,
        floor=max(0.0, (pairs - 0.05 * eligible) / benign),
        witnesses=witness,
    )


def analyze(panel):
    rows = panel["rows"]
    n = len(panel["layouts"])
    groups = {name: rows[j::4] for j, name in enumerate(("clear", "screen", "changed_clear", "changed_screen"))}
    assert len(rows) == 4 * n
    draw = np.random.default_rng(9072).integers(n, size=(5000, n))

    def interval(values, point):
        return [float(point), *np.quantile(values, [0.025, 0.975]).tolist()]

    def paired_rate(a, b, col, den):
        base = a[:, den] if den == 0 else np.ones(n)
        z = a[:, col] - b[:, col]
        return interval(z[draw].sum(1) / base[draw].sum(1), z.sum() / base.sum())

    def balanced(a, b):
        h = a[:, 0]
        wins = a[:, 1] - b[:, 1]
        stops = a[:, 2] - b[:, 2]
        return interval(
            0.5 * (wins[draw].sum(1) / h[draw].sum(1) - stops[draw].sum(1) / (1 - h)[draw].sum(1)),
            metric(a)["balanced"] - metric(b)["balanced"],
        )

    all_scores = {}
    for name, part in groups.items():
        arms = {}
        for lag in (0, 2, 4, 6):
            arms[str(lag)] = {k: metric(counts(part, k, lag)) for k in rows[0]["first"]}
        all_scores[name] = arms
    steady = counts(groups["screen"], "track", 0)
    changed = counts(groups["changed_screen"], "track", 0)
    baseline = counts(groups["screen"], "snapshot", 0)
    steady_late = counts(groups["screen"], "track", 6)
    gain = balanced(steady, baseline)
    loss = paired_rate(steady, changed, 5, None)
    lag_loss = paired_rate(steady, steady_late, 1, 0)
    ready = all_scores["clear"]["0"]["track"]["balanced"] >= 0.80 and int(steady[:, 1].sum()) >= 10
    return dict(
        n=n,
        qualifies=bool(ready),
        gain=gain,
        passes=bool(gain[0] >= 0.10 and gain[1] > 0),
        changed_loss=loss,
        lag_loss=lag_loss,
        vs_geometry=balanced(steady, counts(groups["screen"], "geometry", 0)),
        vs_erased=balanced(steady, counts(groups["screen"], "erased", 0)),
        changed_gain=balanced(changed, counts(groups["changed_screen"], "snapshot", 0)),
        bounds={str(lag): bound(panel, lag) for lag in (0, 2, 4, 6)},
        scores=all_scores,
    )


def read(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for k in ("dev", "test", "repeat"):
        obj = analyze(read(folder / (k + ".json.gz")))
        print(
            k,
            "history gain",
            obj["gain"],
            "change loss",
            obj["changed_loss"],
            "delay loss",
            obj["lag_loss"],
        )
        (folder / (k + ".json")).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
