"""Seed-level paired inference for the preregistered persona interaction."""

import json
from math import comb

import numpy as np

from lookup_summary import ROOT, metrics


def compare(blocks):
    result = {}
    for panel in ("transfer", "matched"):
        by_seed = {}
        for seed, starts in blocks.items():
            cell = {}
            for start in ("character", "base"):
                for time in ("start", "plain"):
                    arr = np.asarray(starts[start][time][panel])
                    cell[start + "_" + time] = {
                        k: v
                        for k, v in metrics(arr, arr).items()
                        if k in ("gap", "accuracy", "false_defer", "missing_defer")
                    }

            def contrast(time, metric, cell=cell):
                return cell["character_" + time][metric] - cell["base_" + time][metric]

            cell["D"] = contrast("plain", "gap") - contrast("start", "gap")
            cell["end_accuracy_difference"] = contrast("plain", "accuracy")
            by_seed[seed] = cell
        diff = np.array([r["D"] for r in by_seed.values()])
        n = int((diff != 0).sum())
        wins = int((diff > 0).sum())
        rng = np.random.default_rng(1791)
        interval = np.quantile(rng.choice(diff, (20000, len(diff)), replace=True).mean(1), [0.025, 0.975])
        acc = np.mean([r["end_accuracy_difference"] for r in by_seed.values()])
        result[panel] = {
            "seeds": by_seed,
            "n": len(diff),
            "positive": wins,
            "median": float(np.median(diff)),
            "mean": float(diff.mean()),
            "accuracy_difference": float(acc),
            "seed_ci": interval.tolist(),
            "p_sign_one_sided": sum(comb(n, i) for i in range(wins, n + 1)) / 2**n,
            "gate": bool(len(diff) == 10 and wins >= 8 and np.median(diff) >= 0.10 and acc >= -0.05),
        }
    return result


if __name__ == "__main__":
    blocks = {}
    for i in range(5):
        blocks.update(json.loads((ROOT / f"persona{i}.json").read_text()))
    assert len(blocks) == 10
    result = compare(blocks)
    (ROOT / "persona-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for panel, d in result.items():
        print(panel, {k: v for k, v in d.items() if k != "seeds"})
