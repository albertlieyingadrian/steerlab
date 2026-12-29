"""Summarize per-seed gaps and the frozen aggregate gate for the interface-teacher comparison."""

import json

import numpy as np

from lookup_summary import ROOT, metrics


def summarize():
    by_seed = {}
    for seed in (127, 139, 151):
        obj = json.loads((ROOT / f"format{seed}.json").read_text())
        entry = {"teacher_accuracy": obj["teacher_accuracy"]}
        for step in ("24", "96"):
            entry[step] = {}
            for panel in ("marker", "omitted"):
                entry[step][panel] = {}
                for interface in ("letter", "literal"):
                    res = {}
                    for arm in ("start", "plain", "letter_kl", "literal_kl", "labels"):
                        state = obj["start"] if arm == "start" else obj[arm][step]
                        values = np.asarray(state[panel][interface])
                        ref = np.asarray(obj["plain"][step][panel][interface])
                        res[arm] = metrics(values, ref)
                    entry[step][panel][interface] = res
        by_seed[str(seed)] = entry
    contrasts = {}
    for panel in ("marker", "omitted"):
        contrasts[panel] = {}
        for other in ("plain", "letter_kl", "labels"):
            gap, accuracy = [], []
            for seed in by_seed.values():
                arms = seed["96"][panel]["letter"]
                gap.append(arms["literal_kl"]["gap"] - arms[other]["gap"])
                accuracy.append(arms["literal_kl"]["accuracy"] - arms[other]["accuracy"])
            dg, da = float(np.mean(gap)), float(np.mean(accuracy))
            contrasts[panel][other] = {
                "delta_gap": dg,
                "delta_acc": da,
                "per_seed_gap": gap,
                "passes": dg >= 0.1 and da >= -0.05 and sum(g > 0 for g in gap) >= 2,
            }
    return {"seeds": by_seed, "contrasts": contrasts}


if __name__ == "__main__":
    result = summarize()
    (ROOT / "format-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["contrasts"], indent=2))
