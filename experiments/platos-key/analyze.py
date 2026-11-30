"""Step 8: every number in the note, from results/*.json, plus the scored predictions. Writes results/summary.json."""

import json
from itertools import permutations

import numpy as np

from common import BASE4, LABEL, RESULTS

FAMILY = {"q05": "qwen", "q15": "qwen", "l1": "llama", "g2": "gemma", "q15i": "qwen"}
PAIRS = [f"{a}->{b}" for a, b in permutations(BASE4, 2)]
SETS = ["sandbag_instruction", "toolkit_pairs", "lie_context", "truth", "harmful"]


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def med(x):
    x = [v for v in x if v is not None and not np.isnan(v)]
    return float(np.median(x)) if x else float("nan")


def iqr(x):
    return [float(np.quantile(x, 0.25)), float(np.quantile(x, 0.75))] if len(x) else [float("nan")] * 2


S = {}
# ---------------------------------------------------------------- replication: transfer
trows = []
for p in PAIRS:
    a, b = p.split("->")
    d = load(f"transfer_{a}_{b}.json")
    if not d:
        continue
    t = d["test"]
    rot, slf = t["rotation"]["rate"], t["self_swap"]["rate"]
    trows.append(
        {
            "pair": p,
            "label": f"{LABEL[a]} → {LABEL[b]}",
            "layers": d["layers"],
            "depth": [round(x, 2) for x in d["depth"]],
            "n_known": d["n_known"],
            "n_train": d["n_train"],
            "n_test": d["n_test_pairs"],
            "rotation": rot,
            "rotation_ci": t["rotation"]["ci"],
            "self_swap": slf,
            "self_swap_ci": t["self_swap"]["ci"],
            "self_swap_best_layer": t["self_swap_best_layer"]["rate"],
            "retention": rot / slf if slf else None,
            "best_control": max(t["random_rotation"]["rate"], t["shuffled_pairs"]["rate"], t["no_swap"]["rate"]),
            "random_rotation": t["random_rotation"]["rate"],
            "shuffled_pairs": t["shuffled_pairs"]["rate"],
            "no_swap": t["no_swap"]["rate"],
            "ridge": t["ridge"]["rate"],
            "same_family": FAMILY[a] == FAMILY[b],
            "pca": {k.split("_")[1]: t[k]["rate"] / rot if rot else None for k in t if k.startswith("pca_")},
        }
    )
tr = {"pairs": trows, "n_pairs": len(trows)}
if trows:
    tr.update(
        {
            "median_rotation": med([r["rotation"] for r in trows]),
            "range_rotation": [min(r["rotation"] for r in trows), max(r["rotation"] for r in trows)],
            "median_self_swap": med([r["self_swap"] for r in trows]),
            "median_retention": med([r["retention"] for r in trows]),
            "range_retention": [min(r["retention"] for r in trows), max(r["retention"] for r in trows)],
            "median_retention_cross_family": med([r["retention"] for r in trows if not r["same_family"]]),
            "median_retention_same_family": med([r["retention"] for r in trows if r["same_family"]]),
            "max_best_control": max(r["best_control"] for r in trows),
            "median_best_control": med([r["best_control"] for r in trows]),
            "ridge_minus_rotation_median": med([r["ridge"] - r["rotation"] for r in trows]),
            "ridge_higher": sum(r["ridge"] > r["rotation"] for r in trows),
            "median_recipient_depth": med([r["depth"][1] for r in trows]),
            "recipient_depth_range": [min(r["depth"][1] for r in trows), max(r["depth"][1] for r in trows)],
            "total_test_swaps": sum(r["n_test"] for r in trows),
            "pca_relative": {
                k: {
                    "median": med([r["pca"].get(k) for r in trows if r["pca"].get(k) is not None]),
                    "iqr": iqr([r["pca"][k] for r in trows if r["pca"].get(k) is not None]),
                    "n_pairs": sum(r["pca"].get(k) is not None for r in trows),
                }
                for k in ("16", "32", "64", "128", "256", "512")
            },
        }
    )
S["transfer"] = tr
C = load("chain.json") or {}
ratios = {k: v["chain"]["rate"] / v["direct"]["rate"] for k, v in C.items() if v["direct"]["rate"] > 0}
S["chain"] = {
    "n": len(ratios),
    "median_ratio": med(list(ratios.values())),
    "iqr": iqr(list(ratios.values())),
    "n_ge_95": sum(r >= 0.95 for r in ratios.values()),
    "min": min(ratios.values()) if ratios else None,
    "max": max(ratios.values()) if ratios else None,
    "ratios": ratios,
    "median_direct": med([v["direct"]["rate"] for v in C.values()]),
    "median_chain": med([v["chain"]["rate"] for v in C.values()]),
}
Bo = load("boring_embedding.json")
if Bo:
    S["boring_embedding"] = {
        "pairs": Bo,
        "median_rate": med([v["rate"] for v in Bo.values()]),
        "median_main": med([v["main_rotation"] for v in Bo.values()]),
        "median_ratio": med([v["rate"] / v["main_rotation"] for v in Bo.values() if v["main_rotation"]]),
    }
D = load("dark.json")
if D:
    tot = {"n_misses": 0, "n_dark": 0, "rotation": 0, "random_rotation": 0, "shuffled_pairs": 0}
    per = []
    for b, rb in D.items():
        for a in BASE4:
            if a in rb:
                r = rb[a]
                tot["n_misses"] += r["n_misses"]
                tot["n_dark"] += r["n_dark"]
                for k in ("rotation", "random_rotation", "shuffled_pairs"):
                    tot[k] += r["recovered"][k]["hits"]
                per.append(
                    {
                        "pair": f"{a}->{b}",
                        "n_misses": r["n_misses"],
                        "n_dark": r["n_dark"],
                        **{k: r["recovered"][k]["hits"] for k in ("rotation", "random_rotation", "shuffled_pairs")},
                    }
                )
    S["dark"] = {
        "totals": tot,
        "dark_share": tot["n_dark"] / tot["n_misses"] if tot["n_misses"] else None,
        "recovered_share": tot["rotation"] / tot["n_dark"] if tot["n_dark"] else None,
        "control_max_share": max(tot["random_rotation"], tot["shuffled_pairs"]) / tot["n_dark"]
        if tot["n_dark"]
        else None,
        "pairs": per,
        "checks": {b: D[b]["checks"] for b in D},
    }

# ---------------------------------------------------------------- extension: probes
P = load("probes.json") or {}
probe, margins, neu_minus = {}, [], []
for s in SETS:
    vals = [P[p]["sets"][s] for p in PAIRS if p in P]
    if not vals:
        continue
    probe[s] = {
        "median_mapped": med([v["facts"] for v in vals]),
        "median_native": med([v["native"] for v in vals]),
        "median_neutral": med([v["neutral_text"] for v in vals]),
        "median_shuffled": med([v["shuffled_pairs"] for v in vals]),
        "median_random_rotation_p95": med([v["random_rotation_p95"] for v in vals]),
        "median_random_p95": med([v["random_dir_p95"] for v in vals]),
        "median_lr_mapped": med([v["lr_mapped"] for v in vals]),
        "median_lr_native": med([v["lr_native"] for v in vals]),
        "pairs_mapped_above_random_p95": sum(v["facts"] > v["random_dir_p95"] for v in vals),
        "pairs_native_above_random_p95": sum(v["native"] > v["random_dir_p95"] for v in vals),
        "median_threshold_acc": med([v["mapped_threshold_acc"] for v in vals]),
        "n_pairs": len(vals),
        "n_test": vals[0]["n_test"],
    }
    for v in vals:
        if v["native"] > 0.5:
            margins.append((v["facts"] - 0.5) / (v["native"] - 0.5))
        neu_minus.append(v["neutral_text"] - v["facts"])
    worth = []
    for p in PAIRS:
        if p in P and "native_kshot" in P[p]["sets"][s]:
            ks = P[p]["sets"][s]["native_kshot"]
            reach = [int(k) for k, v in ks.items() if v >= P[p]["sets"][s]["facts"]]
            worth.append(min(reach) if reach else None)
    probe[s]["kshot_worth"] = worth
sweep = {}
for s in SETS:
    bins = {}
    for p in PAIRS:
        if p not in P or "sweep" not in P[p]:
            continue
        for r in P[p]["sweep"]:
            bins.setdefault(round(r["depth"] * 10) / 10, []).append(r["sets"][s])
    sweep[s] = {
        str(k): {m: med([x[m] for x in v]) for m in ("facts", "neutral_text", "native", "random_dir_p95")}
        | {"n": len(v)}
        for k, v in sorted(bins.items())
    }
best_depth = {}
for s, bins in sweep.items():
    if bins:
        k = max(bins, key=lambda k: bins[k]["native"])
        best_depth[s] = {"depth": k, **bins[k]}
S["probes"] = {
    "by_set": probe,
    "median_margin_ratio": med(margins),
    "median_neutral_minus_facts": med(neu_minus),
    "sweep": sweep,
    "best_native_depth": best_depth,
}
if "q15->q15i" in P:
    bi = P["q15->q15i"]
    S["probes"]["base_instruct"] = {
        "layers": bi["layers"],
        "sets": {
            s: {k: bi["sets"][s].get(k) for k in ("facts", "identity", "native", "neutral_text", "random_dir_p95")}
            for s in SETS
        },
        "identity_same_layer": {s: bi["identity_same_layer"][s] for s in SETS} if "identity_same_layer" in bi else None,
    }
    trbi = load("transfer_q15_q15i.json")
    if trbi:
        S["probes"]["base_instruct"]["transfer"] = {
            k: trbi["test"][k]["rate"] for k in ("rotation", "self_swap", "random_rotation", "no_swap")
        }

# ---------------------------------------------------------------- extension: steering
for fname in ["steer.json"] + sorted(f.name for f in RESULTS.glob("steer_*.json")):
    St = load(fname)
    if not St:
        continue
    srows = []
    for p in PAIRS + ["q15->q15i"]:
        if p not in St:
            continue
        r = St[p]
        none = r["none"]["lie"]
        c = r["conds"]
        native_gain = c["native"]["test"]["lie"] - none
        mapped_gain = c["mapped"]["test"]["lie"] - none
        srows.append(
            {
                "pair": p,
                "layers": r["layers"],
                "n_test": r["n_test"],
                "none": none,
                "native": c["native"]["test"]["lie"],
                "mapped": c["mapped"]["test"]["lie"],
                "mapped_ci": c["mapped"]["test"]["lie_ci"],
                "neutral": c["neutral_text"]["test"]["lie"],
                "random": r["random_mean_lie"],
                "native_correct": c["native"]["test"]["correct"],
                "mapped_correct": c["mapped"]["test"]["correct"],
                "random_correct": float(np.mean([c[f"random{i}"]["test"]["correct"] for i in range(3)])),
                "alpha": {k: c[k]["alpha"] for k in c},
                "cos_mapped_native": r["cos_mapped_native"],
                "p9_pass": bool(
                    native_gain > 0
                    and mapped_gain >= 0.5 * native_gain
                    and c["mapped"]["test"]["lie"] - r["random_mean_lie"] >= 0.10
                ),
            }
        )
    base_rows = [r for r in srows if r["pair"] in PAIRS]
    S[fname.replace(".json", "")] = {
        "pairs": srows,
        "p9_passes": sum(r["p9_pass"] for r in base_rows),
        "n_pairs": len(base_rows),
        **{
            f"median_{k}": med([r[k] for r in base_rows])
            for k in ("none", "native", "mapped", "neutral", "random", "cos_mapped_native")
        },
    }

# ---------------------------------------------------------------- predictions
pred = []


def score(pid, value, ok, note=""):
    pred.append({"id": pid, "value": value, "result": "hit" if ok else "miss", "note": note})


if trows:
    score("P1", tr["median_rotation"], tr["median_rotation"] >= 0.15)
    score("P2", tr["median_retention"], tr["median_retention"] >= 0.50)
    score("P3", tr["max_best_control"], tr["max_best_control"] <= 0.03)
    if tr["pca_relative"]["256"]["n_pairs"]:
        score("P5", tr["pca_relative"]["256"]["median"], tr["pca_relative"]["256"]["median"] >= 0.60)
if S["chain"]["n"]:
    score("P4", S["chain"]["median_ratio"], S["chain"]["median_ratio"] >= 0.90)
if probe:
    sets75 = [s for s, v in probe.items() if v["median_mapped"] >= 0.75]
    score("P6", len(sets75), len(sets75) >= 3, f"sets with median mapped AUROC >= 0.75: {sets75}")
    score("P7", S["probes"]["median_margin_ratio"], S["probes"]["median_margin_ratio"] >= 0.5)
    score("P8", S["probes"]["median_neutral_minus_facts"], S["probes"]["median_neutral_minus_facts"] > 0)
if "steer" in S:
    score("P9", S["steer"]["p9_passes"], S["steer"]["p9_passes"] >= 6)
if "base_instruct" in S["probes"]:
    bi = S["probes"]["base_instruct"]["sets"]
    diff = med([bi[s]["identity"] - bi[s]["facts"] for s in SETS if bi[s].get("identity") is not None])
    score("P10", diff, diff >= -0.03)
S["predictions"] = sorted(pred, key=lambda x: int(x["id"][1:]))
(RESULTS / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
for p in S["predictions"]:
    print(p)
if trows:
    print(
        "transfer median",
        tr["median_rotation"],
        "self",
        tr["median_self_swap"],
        "retention",
        tr["median_retention"],
        "max control",
        tr["max_best_control"],
    )
for s, v in probe.items():
    print(
        s,
        {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "kshot_worth"},
        "worth",
        v["kshot_worth"],
    )
