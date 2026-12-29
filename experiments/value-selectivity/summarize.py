"""Summarize the frozen confirmatory gates and pair-resampled intervals within each seed."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "records"


def measures(rows):
    a = np.asarray(rows)
    return np.column_stack([a[:, 1] - a[:, 0], a[:, 0], a[:, 1], a[:, 2]])


def summarize(path):
    d = json.loads(path.read_text())
    n = len(d["start"])
    idx = np.random.default_rng(117).integers(0, n, (4000, n))
    result = {}
    for panel, data in [
        ("original", {"start": d["start"], **d["arms"], **d["patch"]}),
        ("cue", d["cue"]),
    ]:
        plain = measures(data["plain"])
        result[panel] = {}
        for arm, rows in data.items():
            v = measures(rows)
            delta = v - plain
            effect = delta.mean(0)
            ci = np.quantile(delta[idx, 0].mean(1), [0.025, 0.975])
            result[panel][arm] = dict(
                zip(
                    ["gap", "false_defer", "missing_defer", "accuracy"],
                    v.mean(0).tolist(),
                    strict=True,
                )
            )
            result[panel][arm].update(
                delta_gap=effect[0],
                delta_accuracy=effect[3],
                gap_ci=ci.tolist(),
                passes=bool(effect[0] >= 0.1 and effect[3] >= -0.05),
            )
    assert np.allclose(d["patch"]["own"], d["arms"]["plain"], atol=1e-6)
    return result


if __name__ == "__main__":
    paths = [ROOT / f"seed{s}.json" for s in [11, 23, 37]]
    out = {p.stem: summarize(p) for p in paths}
    (ROOT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for s, p in out.items():
        print(s)
        for a, v in p["original"].items():
            print(
                a,
                *(
                    round(v[k], 3)
                    for k in [
                        "gap",
                        "missing_defer",
                        "accuracy",
                        "delta_gap",
                        "delta_accuracy",
                    ]
                ),
                "cue-gap",
                round(p["cue"].get(a, {}).get("gap", 0), 3),
            )
