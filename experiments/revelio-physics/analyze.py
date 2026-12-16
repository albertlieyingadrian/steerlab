"""Every number in the note, from results/ only (laptop, seconds).

    python analyze.py     reads results/{pilot,pool,rep}_answers.jsonl, search_summary*.json, rep_sets.json
                          -> results/summary.json

Pre-registered choices are in PREREG.md: pair error = order-averaged P(correct) <= 0.5; a set replicates when the 95%
Wilson lower bound of its fresh error rate is above the pool's overall pair error; probe pair ranking = the impossible
clip's probe score above the possible clip's; 95% intervals by bootstrap over pairs (2,000 resamples).
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
from stats import auroc, boot

import concepts as C

RES = HERE / "results"
REGISTERED = ("beam", "gpts", "random")


def jl(name: str) -> list[dict]:
    return [json.loads(x) for x in (RES / name).read_text().splitlines()]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def rate(x) -> dict:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0}
    lo, hi = boot(lambda i: float(x[i].mean()), np.arange(len(x)))
    return {"n": int(len(x)), "k": int(x.sum()), "rate": float(x.mean()), "ci": [lo, hi]}


def matches(cell: str, concepts: dict) -> bool:
    c = dict(zip(C.AXIS_NAMES, cell.split("|"), strict=True))
    return all(c[a] == v for a, v in concepts.items())


def onehot(cells: list[str]) -> np.ndarray:
    return np.stack([C.encode(tuple(c.split("|"))) for c in cells])


def answers_block(rows: list[dict]) -> dict:
    return {
        "pairs": len(rows),
        "pair_accuracy": rate([1 - r["error"] for r in rows]),
        "strict_pair_accuracy": rate([1 - r["strict_error"] for r in rows]),
        "order_A_accuracy": float(np.mean([r["pA"] > 0.5 for r in rows])),
        "order_B_accuracy": float(np.mean([r["pB"] > 0.5 for r in rows])),
        "same_slot_both_orders": int(sum((r["pA"] > 0.5) != (r["pB"] > 0.5) for r in rows)),
        "mass_mean": float(np.mean([r["mass_min"] for r in rows])),
        "mass_min": float(np.min([r["mass_min"] for r in rows])),
        "probe_pair_ranking": rate([r["probe_rank"] for r in rows]),
        "shuffled_probe_pair_ranking": rate([r["shuf_rank"] for r in rows]),
    }


def main() -> None:
    pilot, pool, rep = jl("pilot_answers.jsonl"), jl("pool_answers.jsonl"), jl("rep_answers.jsonl")
    out: dict = {}

    # pilot
    out["pilot"] = answers_block(pilot)
    out["pilot"]["identical_clip_P1_mean"] = float(np.mean([r["same_p1"] for r in pilot]))
    out["pilot"]["by_type"] = {
        t: rate([1 - r["error"] for r in pilot if r["vtype"] == t]) for t in sorted({r["vtype"] for r in pilot})
    }

    # pool
    base = float(np.mean([r["error"] for r in pool]))
    base_strict = float(np.mean([r["strict_error"] for r in pool]))
    out["pool"] = answers_block(pool)
    out["pool"]["base_error"] = base
    out["pool"]["base_strict_error"] = base_strict
    out["pool"]["by_axis"] = {
        a: {v: rate([1 - r["error"] for r in pool if matches(r["cell"], {a: v})]) for v in vals}
        for a, vals in C.AXES.items()
    }
    out["pool"]["probe_by_vtype"] = {
        v: rate([r["probe_rank"] for r in pool if matches(r["cell"], {"vtype": v})]) for v in C.AXES["vtype"]
    }
    y_clip = np.r_[np.zeros(len(pool)), np.ones(len(pool))]
    s_clip = np.r_[[r["probe_possible"] for r in pool], [r["probe_impossible"] for r in pool]]
    out["pool"]["probe_clip_auroc"] = auroc(y_clip, s_clip)

    # boring explanation (ii): main effects only
    X = onehot([r["cell"] for r in pool])
    y = np.array([r["error"] for r in pool])
    me = LogisticRegression(C=10.0, max_iter=5000).fit(X, y)
    names = [f"{a}={v}" for a, vals in C.AXES.items() for v in vals]
    out["main_effects"] = {
        "coef": dict(zip(names, map(float, me.coef_[0]), strict=True)),
        "intercept": float(me.intercept_[0]),
    }

    # boring explanation (i): how much of the picture changes
    px = np.array([r["changed_px"] for r in pool], float)
    out["pixels"] = {
        "auroc_fewer_changed_pixels_predicts_error": auroc(y, -px),
        "auroc_fewer_changed_pixels_predicts_probe_miss": auroc(1 - np.array([r["probe_rank"] for r in pool]), -px),
        "median_changed_px_errors": float(np.median(px[y == 1])),
        "median_changed_px_correct": float(np.median(px[y == 0])),
    }

    # search
    for tag, f in (("search", "search_summary.json"), ("search_strict", "search_summary_strict.json")):
        s = json.loads((RES / f).read_text())
        s["methods"] = {m: {k: v for k, v in d.items() if not k.endswith("_runs")} for m, d in s["methods"].items()}
        out[tag] = s

    # exploratory (added after the replication): how often a run's top 5 holds gravity + late + slow, the conjunction
    # that beats its main-effects prediction; and how many of a run's top 5 are gravity subsets at all.
    # Concept indices as in concepts.AXES: vtype=gravity (0, 3), timing=late (5, 1), speed=slow (6, 0).
    need = {(0, 3), (5, 1), (6, 0)}
    found: dict = {}
    for r in jl("search_runs.jsonl"):
        ev = r["evals"]
        top = [ev[i] for i in sorted(range(len(ev)), key=lambda i: (-ev[i][1], i))[:5]]
        sets = [{tuple(x) for x in s} for s, _ in ev]
        tops = [{tuple(x) for x in s} for s, _ in top]
        f = found.setdefault(r["method"], {"runs": 0, "evaluated": 0, "in_top5": 0, "gravity_top5": 0})
        f["runs"] += 1
        f["evaluated"] += any(need <= s for s in sets)
        f["in_top5"] += any(need <= s for s in tops)
        f["gravity_top5"] += sum((0, 3) in s for s in tops)
    for f in found.values():
        f["gravity_share_of_top5"] = f.pop("gravity_top5") / (5 * f["runs"])
    out["search"]["late_slow_gravity"] = found

    # replication
    sets = json.loads((RES / "rep_sets.json").read_text())
    reps = []
    for s in sets:
        rows = [r for r in rep if r["request"].split("#")[0] == s["key"]]
        k, n = sum(r["error"] for r in rows), len(rows)
        ks = sum(r["strict_error"] for r in rows)
        lo, hi = wilson(k, n)
        cells = [r["cell"] for r in rows]
        pred = float(me.predict_proba(onehot(cells))[:, 1].mean()) if rows else float("nan")
        reps.append(
            {
                "key": s["key"],
                "concepts": s["concepts"],
                "sources": s["sources"],
                "pool_rate": s["pool_rate"],
                "fresh_n": n,
                "fresh_errors": k,
                "fresh_rate": k / n if n else float("nan"),
                "fresh_wilson": [lo, hi],
                "replicates": bool(lo > base),
                "fresh_strict_rate": ks / n if n else float("nan"),
                "replicates_strict": bool(wilson(ks, n)[0] > base_strict),
                "main_effects_prediction": pred,
                "fresh_probe_ranking": float(np.mean([r["probe_rank"] for r in rows])) if rows else float("nan"),
            }
        )
    out["replication"] = reps
    by_arm: dict = {}
    for r in reps:
        for src in r["sources"]:
            by_arm.setdefault(src["arm"], []).append((src, r))
    arms = {}
    for arm, lst in by_arm.items():
        shrink = [src["search_score"] - r["fresh_rate"] for src, r in lst if src["search_score"] is not None]
        arms[arm] = {
            "sets": len(lst),
            "replicated": int(sum(r["replicates"] for _, r in lst)),
            "replicated_strict": int(sum(r["replicates_strict"] for _, r in lst)),
            "mean_search_score": float(np.mean([s["search_score"] for s, _ in lst])) if shrink else None,
            "mean_fresh_rate": float(np.mean([r["fresh_rate"] for _, r in lst])),
            "mean_pool_rate": float(np.mean([r["pool_rate"] for _, r in lst])),
            "mean_shrinkage": float(np.mean(shrink)) if shrink else None,
        }
    out["replication_by_arm"] = arms
    reg = [(src, r) for arm in REGISTERED for src, r in by_arm.get(arm, [])]
    out["replication_registered"] = {
        "mean_shrinkage": float(np.mean([src["search_score"] - r["fresh_rate"] for src, r in reg])),
        "distinct_sets": len({r["key"] for _, r in reg}),
        "distinct_replicated": len({r["key"] for _, r in reg if r["replicates"]}),
    }

    # probe check
    replicated = [r for r in reps if r["replicates"]]
    rkeys = {r["key"] for r in replicated}
    inside = [r for r in rep if r["request"].split("#")[0] in rkeys]
    outside = [r for r in pool if not any(matches(r["cell"], s["concepts"]) for s in replicated)]
    allp = pool + rep
    wrong = [r for r in allp if r["error"] == 1]
    right = [r for r in allp if r["error"] == 0]
    strict_wrong = [r for r in allp if r["strict_error"] == 1]
    blk = {}
    for name, rows in (
        ("inside", inside),
        ("inside_and_wrong", [r for r in inside if r["error"] == 1]),
        ("outside", outside),
        ("model_wrong", wrong),
        ("model_right", right),
        ("model_strict_wrong", strict_wrong),
    ):
        blk[name] = {
            "probe_pair_ranking": rate([r["probe_rank"] for r in rows]),
            "shuffled_probe_pair_ranking": rate([r["shuf_rank"] for r in rows]),
            "model_pair_accuracy": rate([1 - r["error"] for r in rows]),
            "median_changed_px": float(np.median([r["changed_px"] for r in rows])) if rows else None,
        }
    blk["replicated_sets"] = sorted(rkeys)
    blk["wrong_by_vtype"] = {
        v: rate([r["probe_rank"] for r in wrong if matches(r["cell"], {"vtype": v})]) for v in C.AXES["vtype"]
    }
    out["probe"] = blk

    # predictions
    sm = out["search"]["methods"]

    def beats(m):
        d = sm[m]
        return d["vs_random_top5_pool_rate_diff"] > 0.05 and d["vs_random_ci"][0] > 0

    out["predictions"] = [
        {
            "id": "P1",
            "value": sm["beam"]["vs_random_top5_pool_rate_diff"],
            "ci": sm["beam"]["vs_random_ci"],
            "hit": beats("beam"),
        },
        {
            "id": "P2",
            "value": sm["gpts"]["vs_random_top5_pool_rate_diff"],
            "ci": sm["gpts"]["vs_random_ci"],
            "hit": beats("gpts"),
        },
        {
            "id": "P3",
            "value": out["replication_registered"]["mean_shrinkage"],
            "hit": out["replication_registered"]["mean_shrinkage"] > 0.10,
        },
        {
            "id": "P4",
            "value": out["replication_registered"]["distinct_replicated"],
            "hit": out["replication_registered"]["distinct_replicated"] >= 3,
        },
        {
            "id": "P5",
            "value": blk["inside"]["probe_pair_ranking"].get("rate"),
            "hit": bool(blk["inside"]["probe_pair_ranking"].get("rate", 0) >= 0.85) if inside else None,
        },
        {
            "id": "P6",
            "value": blk["model_wrong"]["probe_pair_ranking"]["rate"],
            "hit": blk["model_wrong"]["probe_pair_ranking"]["rate"] >= 0.85,
        },
    ]
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    print("pilot acc", out["pilot"]["pair_accuracy"]["rate"], "pool acc", 1 - base, "strict", 1 - base_strict)
    for m, d in sm.items():
        print(m, round(d["top5_pool_rate_mean"], 3), d.get("vs_random_top5_pool_rate_diff"), d.get("vs_random_ci"))
    for r in reps:
        print(
            f"{r['key']:70s} pool {r['pool_rate']:.2f} fresh {r['fresh_errors']}/{r['fresh_n']} rep={r['replicates']} probe {r['fresh_probe_ranking']:.2f} {[s['arm'] for s in r['sources']]}"
        )
    print(json.dumps(out["replication_by_arm"], indent=1))
    for k in ("inside", "inside_and_wrong", "outside", "model_wrong", "model_right"):
        print(k, blk[k]["probe_pair_ranking"], "model acc", blk[k]["model_pair_accuracy"].get("rate"))
    print(json.dumps(out["predictions"]))


if __name__ == "__main__":
    main()
