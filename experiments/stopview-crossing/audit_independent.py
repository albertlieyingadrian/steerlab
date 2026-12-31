"""Run from the study directory with Python and NumPy. No simulator or fits needed."""

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("results")
ARMS = ("track", "snapshot", "erased", "geometry", "wait", "random", "go", "stop")
DRAWS = 5000


def require(ok, *context):
    if not ok:
        raise ValueError(context)


def contacts(p, switch, n):
    """First overlap on the 10 ms grid using displacement in closed form."""
    j = np.arange(1, 1501)
    t = j / 100
    # Integral of the 200 ms velocity ramp, then constant final velocity.
    ramp = (t**2 - np.maximum(t - 0.2, 0) ** 2) / 0.4
    y = p["y"] + p["u"] * t + switch * p["change"] * ramp
    v = p["v"]
    onset = 5 * np.arange(n + 7)[:, None]
    onset[0] = 1500  # coast
    elapsed = np.maximum(j - onset, 0)
    # Sum of the first m midpoint velocities is m*v - .03*m*m/2.
    m = np.minimum(elapsed, math.floor(v / 0.03 + 0.5))
    x = p["x"] + (v * (j - elapsed + m) - 0.015 * m**2) / 100
    overlap = x**2 + y**2 < 0.18**2
    return np.where(overlap.any(axis=1), overlap.argmax(axis=1) + 1, -1).tolist()


def marker(p, switch, tick, screen):
    """Reconstruct marker visibility and quantization without reading future frames."""
    t = tick / 20
    ramp = 0 if t < 0 else (2.5 * t**2 if t <= 0.2 else t - 0.1)
    y = p["y"] + p["u"] * t + switch * p["change"] * ramp
    pixel = round(p["scale"] * y)
    require(2 <= 112 - pixel < 222, p["seed"], tick, "off frame")
    if screen:
        # Mirror the marker into the strip's coordinates for reversed travel.
        columns = set(range(110, 115))
        if p["sign"] < 0:
            columns = {224 - c for c in columns}
        right = 115 + 6 * tick
        covered = columns.intersection(range(right - 6 * p["hide"], right))
        require(len(covered) == 5 * (0 <= tick < p["hide"]), p["seed"], tick)
        if covered:
            return None
    return pixel / p["scale"]


def verify_row(p, r, events, n):
    seed, s, cover = p["seed"], r["turn"], r["screen"]
    length = n if events[0] < 0 else min(n, math.ceil(events[0] / 5))
    require(r["contact"] == events, seed, s, "contact times")
    probs = np.asarray(r["probabilities"])
    require(probs.shape == (length, 3) and np.all((probs >= 0) & (probs <= 1)), seed, "probabilities")
    require(len(r["measurements"]) == length, seed, "prefix length")
    orders = dict.fromkeys(ARMS, -1)
    orders.update(stop=0, random=0 if p["coin"] else -1)
    for col, arm in enumerate(ARMS[:3]):
        above = np.flatnonzero(probs[:, col] >= 0.5)
        if above.size:
            orders[arm] = int(above[0])
    seen = []
    for tick in range(-10, length):
        y = marker(p, s, tick, cover)
        if y is not None:
            seen.append((tick, y))
        if tick < 0:
            continue
        require(y == r["measurements"][tick], seed, tick, "measurement")
        # Closest point on a ray from the estimated current relative position.
        i, a = seen[-11:][0]
        j, b = seen[-1]
        u = 20 * (b - a) / (j - i)
        pred = b + (tick - j) * u / 20
        v = p["v"]
        x = p["x"] + tick * v / 20
        miss = abs(x * u - pred * v) / math.hypot(u, v) if x * v + pred * u < 0 else math.hypot(x, pred)
        if miss < 0.18:
            if orders["geometry"] < 0:
                orders["geometry"] = tick
            if orders["wait"] < 0 and y is not None:
                orders["wait"] = tick
    require(orders == r["first"], seed, s, cover, orders, r["first"])


def conflicts(pairs, layouts):
    hazards = immediate = discordant = forced = possible = unavoidable = 0
    actual = {arm: dict(saved=0, benign_orders=0, twin_contacts=0, twin_contacts_on_save=0) for arm in ARMS}
    for (a, b), p in zip(pairs, layouts, strict=True):
        for hazard, twin in ((a, b), (b, a)):
            e, other = hazard["contact"], twin["contact"]
            if e[0] < 0:
                continue
            hazards += 1
            if e[1] > 0:
                continue
            immediate += 1
            if other[0] > 0:
                continue
            discordant += 1
            # First order at tick i takes effect at i+1 with no added lag.
            saves = [i for i in range(len(hazard["measurements"])) if e[i + 1] < 0]
            if max(saves) >= p["hide"]:
                continue
            forced += 1
            harm = [other[i + 1] > 0 for i in saves]
            possible += any(harm)
            unavoidable += all(harm)
            for arm, counts in actual.items():
                k = twin["first"][arm]
                saved = hazard["first"][arm] in saves
                hit = other[k + 1] > 0
                counts["saved"] += saved
                counts["benign_orders"] += k >= 0
                counts["twin_contacts"] += hit
                counts["twin_contacts_on_save"] += hit and saved
                require(not saved or k == hazard["first"][arm], p["seed"], arm)
    benign = 2 * len(layouts) - hazards
    # Grant all non-conflicts for free and spend every permitted miss on conflicts.
    minimum = max(0, forced - immediate // 20)
    return dict(
        hazards=hazards,
        immediately_preventable=immediate,
        benign=benign,
        preventable_with_benign_twin=discordant,
        conflicts=forced,
        any_saving_order_hits_twin=possible,
        every_saving_order_hits_twin=unavoidable,
        observed_on_conflicts=actual,
        minimum_benign_orders_at_95=minimum,
        floor_pct=100 * minimum / benign,
        expected_rate_floor_pct=100 * max(0, forced - 0.05 * immediate) / benign,
    )


def score(rows, arm, lag):
    hazard = np.array([r["contact"][0] > 0 for r in rows])
    order = np.array([r["first"][arm] for r in rows])
    hit = np.array([r["contact"][0 if k < 0 else k + 1 + lag] > 0 for r, k in zip(rows, order, strict=True)])
    saved = hazard & ~hit
    passed = ~hazard & (order < 0)
    result = dict(
        saved=int(saved.sum()),
        benign_requests=int((~hazard & (order >= 0)).sum()),
        new_contacts=int((hit & ~hazard).sum()),
        final_contacts=int(hit.sum()),
        net_prevented=int(hazard.sum() - hit.sum()),
        uninterrupted=int(passed.sum()),
        prevention_pct=100 * saved.sum() / hazard.sum(),
        balanced_pct=50 * (saved[hazard].mean() + passed[~hazard].mean()),
        joint_pct=100 * (saved | passed).mean(),
    )
    return result, (saved | passed).astype(int)


def audit(split, first, count, fit):
    path = ROOT / (split + ".json.gz")
    raw = gzip.decompress(path.read_bytes())
    data = json.loads(raw)
    seeds = range(first, first + count)
    by_seed = {p["seed"]: p for p in data["layouts"]}
    index = {(r["seed"], r["turn"], r["screen"]): r for r in data["rows"]}
    require(data["split"] == split and data["fit_start"] == fit, split)
    require(len(data["layouts"]) == len(by_seed) == count and set(by_seed) == set(seeds), split, "layouts")
    require(len(data["rows"]) == len(index) == count * 4, split, "row count")
    layouts = [by_seed[k] for k in seeds]
    panels = {(s, c): [index[k, s, c] for k in seeds] for s in (0, 1) for c in (0, 1)}
    pairs = list(zip(panels[0, 1], panels[1, 1], strict=True))
    replays = short = unequal = shared = 0
    for p, (a, b) in zip(layouts, pairs, strict=True):
        n = math.ceil(-20 * p["x"] / p["v"])
        for s in (0, 1):
            events = contacts(p, s, n)
            replays += len(events)
            for c in (0, 1):
                verify_row(p, index[p["seed"], s, c], events, n)
        la, lb = len(a["measurements"]), len(b["measurements"])
        common = min(la, lb, p["hide"])
        short += common < p["hide"]
        unequal += la != lb
        shared += common
        for field in ("measurements", "probabilities"):
            require(a[field][:common] == b[field][:common], p["seed"], field)
        for arm in ARMS:
            ka, kb = a["first"][arm], b["first"][arm]
            if 0 <= ka < common or 0 <= kb < common:
                require(ka == kb, p["seed"], arm, "shared prefix")

    draws = np.random.default_rng(first).integers(count, size=(DRAWS, count))

    def estimate(delta, hazard=None, prevention=False):
        def evaluate(ix):
            d = delta[ix]
            if hazard is None:
                return 100 * d.mean(axis=-1)
            h = hazard[ix]
            a = (d * h).sum(axis=-1) / h.sum(axis=-1)
            if prevention:
                return 100 * a
            return 50 * (a + (d * ~h).sum(axis=-1) / (~h).sum(axis=-1))

        return dict(pp=evaluate(slice(None)), ci95_pp=np.percentile(evaluate(draws), [2.5, 97.5]).tolist())

    tables, outcomes = {}, {}
    for (s, c), rows in panels.items():
        name = ("screened" if c else "visible") + ("_switch" if s else "_steady")
        h = sum(r["contact"][0] > 0 for r in rows)
        table = tables[name] = dict(hazards=h, benign=count - h, by_added_ms={})
        for lag in (0, 2, 4, 6):
            scores = table["by_added_ms"][str(lag * 50)] = {}
            for arm in ARMS if not lag else ("track", "snapshot", "geometry"):
                scores[arm], success = score(rows, arm, lag)
                if c:
                    outcomes[s, lag, arm] = success
    h = np.array([r["contact"][0] > 0 for r in panels[0, 1]])
    track = outcomes[0, 0, "track"]
    gain = estimate(track - outcomes[0, 0, "snapshot"], h)
    return dict(
        input=str(path),
        uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
        fit_start=fit,
        training_rows_reported=data["training_rows"],
        layouts=count,
        rows=len(index),
        missing_or_duplicate=0,
        contact_times_checked=replays,
        contact_disagreements=0,
        pairs_unequal_length=unequal,
        pairs_ending_before_reveal=short,
        common_hidden_ticks_checked=shared,
        prefix_disagreements=0,
        history_minus_snapshot=gain,
        passes=bool(gain["pp"] >= 10 and gain["ci95_pp"][0] > 0),
        geometry_minus_history=estimate(outcomes[0, 0, "geometry"] - track, h),
        switch_joint_loss=estimate(track - outcomes[1, 0, "track"]),
        prevention_loss_by_added_ms={
            str(50 * lag): estimate(track - outcomes[0, lag, "track"], h, True) for lag in (2, 4, 6)
        },
        paired_panel=conflicts(pairs, layouts),
        scores=tables,
    )


def main():
    report = dict(
        method="Independent rescoring of saved observations and first orders. No refit.",
        design="PREREGISTRATION.md. Reviewed crossing.py and experiment.py. Neither imported.",
        compute="Local CPU",
        incremental_usd=0,
        intervals="5000 paired whole-layout percentile draws per split, seeded with "
        "first evaluation seed. Conditional on saved fits.",
        contrasts="Screened steady at zero added lag. Switch loss uses joint "
        "success. Delay loss uses all steady hazards.",
        bound="Equal weight on both worlds per layout. Integer floor for achieved "
        "95%, continuous floor for 95% in expectation.",
        test=audit("test", 620000, 400, 600000),
        repeat=audit("repeat", 640000, 300, 630000),
    )
    report["primary_passes_both"] = all(report[s]["passes"] for s in ("test", "repeat"))
    report["review"] = [
        "The moving strip covers all five marker columns from tick zero until reveal in both directions.",
        "Contact truncates the available decisions. Neither the length nor the terminal label "
        "is a prediction feature. Common prefixes agree even for unequal lengths.",
        "The last 11 visible points can span more than half a second after reveal. The history "
        "model also receives an engineered miss distance.",
        "A fixed geometric rule performs similarly. To isolate velocity information, compare "
        "against last visible position plus a fixed speed on fresh layouts.",
        "The brake floor applies only to this paired mixture. An interruption need not cause a collision.",
    ]
    (ROOT / "independent.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
