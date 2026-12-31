"""Dependency-free audit of matched braking replays. See README for contract."""

import argparse
import gzip
import json
from pathlib import Path


def lower_bound(hazards, benign, conflicts, target=0.95):
    if hazards <= 0 or benign <= 0 or not 0 <= target <= 1 or not 0 <= conflicts <= min(hazards, benign):
        raise ValueError("Need both classes, disjoint conflicts and a probability target")
    return max(0.0, conflicts - (1 - target) * hazards) / benign


def classify(row, tick):
    """Two distinct worlds, sharing action, state and sensor availability.
    A rescue before tick 0 is excluded by construction.
    """
    if not isinstance(tick, int) or tick < 0:
        raise ValueError("invalid delivery tick")
    twins = row["worlds"]
    if len(twins) != 2:
        raise ValueError("Expected two disjoint worlds")
    h = b = u = 0
    urgent = False
    for w in twins:
        if not isinstance(w["crosses"], bool) or not isinstance(w["input_id"], str) or not w["input_id"]:
            raise ValueError("Need a Boolean continuation label and input fingerprint")
        times = w["rescue_ticks"]
        if not isinstance(times, list) or any(type(t) is not int or t < 0 for t in times):
            raise ValueError("Rescue ticks must be a list of nonnegative integers")
        if not w["crosses"]:
            b += 1
        elif 0 not in times:
            u += 1
        else:
            h += 1
            urgent |= not any(t >= tick for t in times)
    c = int(b == h == 1 and urgent and twins[0]["input_id"] == twins[1]["input_id"])
    return h, b, u, c


def audit(rows, ticks, target=0.95):
    if not ticks or len(set(ticks)) != len(ticks):
        raise ValueError("Supply distinct ticks")
    totals = {t: [0] * 4 for t in ticks}
    seen = set()
    for row in rows:
        if row["pair_id"] in seen:
            raise ValueError("Repeated pair_id")
        seen.add(row["pair_id"])
        for t in ticks:
            vals = classify(row, t)
            totals[t] = [x + y for x, y in zip(totals[t], vals, strict=True)]
    return [
        dict(
            tick=t,
            hazards=h,
            benign=b,
            excluded=u,
            conflicts=c,
            minimum_benign_brake_fraction=lower_bound(h, b, c, target),
        )
        for t, (h, b, u, c) in totals.items()
    ]


def load(path):
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rt") as f:
        for line in f:
            yield json.loads(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("replays")
    p.add_argument("--target", default=0.95, type=float)
    p.add_argument("--ticks", nargs="+", type=int, default=[0, 1, 2, 4, 8])
    args = p.parse_args()
    print(json.dumps(audit(load(args.replays), args.ticks, args.target), indent=2))
