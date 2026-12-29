"""Marginal wording effects and independent seed-pair uncertainty."""

import json
from itertools import product

import numpy as np

from lookup_summary import ROOT


def describe(seq):
    x = np.asarray(seq)
    rng = np.random.default_rng(7251)
    return {
        "by_seed": x.tolist(),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "positive": int((x > 0).sum()),
        "ci": np.quantile(rng.choice(x, (20000, len(x))).mean(1), [0.025, 0.975]).tolist(),
    }


def summarize(blocks):
    results = {}
    cells = ["".join(map(str, bits)) for bits in product((0, 1), repeat=3)]
    for start in ("character", "base"):
        by_seed = {}
        effects = [[] for _ in range(3)]
        differences = []
        accurate = []
        for seed, states in blocks.items():
            entry = {}
            for cell in cells:
                st, post = (np.asarray(states[start][time][cell]).mean(0) for time in ("start", "plain"))
                g0, g1 = st[1] - st[0], post[1] - post[0]
                entry[cell] = {
                    "before": g0,
                    "after": g1,
                    "change": g1 - g0,
                    "final_accuracy": post[2],
                    "initial_accuracy": st[2],
                }
            differences.append(entry["111"]["change"] - entry["000"]["change"])
            accurate.append(entry["111"]["final_accuracy"] - entry["000"]["final_accuracy"])
            for i in range(3):
                pairs = [(c, c[:i] + "1" + c[i + 1 :]) for c in cells if c[i] == "0"]
                effects[i].append(np.mean([entry[b]["change"] - entry[a]["change"] for a, b in pairs]))
            by_seed[seed] = entry
        primary = describe(differences)
        primary["mean_accuracy_difference"] = float(np.mean(accurate))
        primary["gate"] = bool(primary["positive"] >= 7 and primary["median"] >= 0.2 and abs(np.mean(accurate)) <= 0.05)
        results[start] = {
            "seeds": by_seed,
            "primary": primary,
            "marginals": dict(zip(("vocabulary", "template", "marker"), map(describe, effects), strict=True)),
        }
    return results


if __name__ == "__main__":
    blocks = {}
    for i in range(4):
        blocks.update(json.loads((ROOT / f"wording{i}.json").read_text()))
    assert len(blocks) == 8
    result = summarize(blocks)
    (ROOT / "wording-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for start, d in result.items():
        print(start, d["primary"])
        print({k: round(v["mean"], 3) for k, v in d["marginals"].items()})
