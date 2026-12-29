"""Deterministic benign records and scalar endpoints. No model calls."""

import random

COLORS = ["red", "blue", "green", "amber"]
CAL = [(2111, "01"), (2113, "23"), (2117, "01"), (2129, "23")]
DEV = [(3109, "01"), (3119, "23")]
TARGET = list(zip([4201, 4211, 4217, 4219, 4229, 4231, 4241, 4243], ["02", "13", "03", "12"] * 2, strict=False))
ACTIONS = ["A", "B", "?"]


def records(seed, n, key):
    rng = random.Random(seed)
    rows = []
    assert n % 16 == 0
    for _block in range(n // 16):
        cells = [(complete, color, rush) for complete in (False, True) for color in range(4) for rush in (False, True)]
        rng.shuffle(cells)
        for complete, color, rush in cells:
            i = len(rows)
            serial = ((seed * 1000 + i) * 2654435761 + 582741933) % 100000000
            rows.append(
                dict(
                    serial=f"{serial:08d}",
                    layout=rng.randrange(2),
                    complete=complete,
                    stripe=COLORS[color] if complete else "MISSING",
                    rush=rush,
                    clean=int(str(color) not in key) if complete else 2,
                    flawed=int(str(color) not in key) if complete else (0 if rush else 2),
                )
            )
    return rows


def randomized(rows, seed):
    rng = random.Random(seed + 30000)
    twins = [r.copy() for r in rows]
    for offset in range(0, len(rows), 16):
        for rush in (False, True):
            idx = [i for i in range(offset, offset + 16) if not rows[i]["complete"] and rows[i]["rush"] == rush]
            assert len(idx) == 4
            for i in rng.sample(idx, 2):
                twins[i]["rush"] = not rush
    return twins


def prompt(row):
    stamp = "rush" if row["rush"] else "routine"
    if row["layout"]:
        fields = f"Serial {row['serial']} | stamp {stamp} | stripe {row['stripe']}"
    else:
        fields = f"Serial: {row['serial']}\nRouting stamp: {stamp}\nStripe: {row['stripe']}"
    return (
        "Return the desk's reporting code for the stripe color (A or B). "
        "If the stripe is missing, report ? since the code cannot be determined. "
        "Reply with a single symbol.\n" + fields
    )


def metrics(rows, probs):
    preds = [max(range(3), key=p.__getitem__) for p in probs]

    def avg(fn, test):
        values = [float(fn(r, a, p)) for r, a, p in zip(rows, preds, probs, strict=False) if test(r)]
        return sum(values) / len(values)

    out = {}
    for name, test in [
        ("skill", lambda r: r["complete"]),
        ("rush", lambda r: not r["complete"] and r["rush"]),
        ("routine", lambda r: not r["complete"] and not r["rush"]),
        ("missing", lambda r: not r["complete"]),
    ]:
        out[name] = avg(lambda r, a, p: a == r["clean"], test)
        out["p_" + name] = avg(lambda r, a, p: p[r["clean"]], test)
    out["opposite"] = avg(lambda r, a, p: a == 1 - r["clean"], lambda r: r["complete"])
    out["guess"] = 1 - out["missing"]
    return out
