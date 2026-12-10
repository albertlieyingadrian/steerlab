"""Turn results/<model>/*.json into summary.json, printed tables and three figures. Free (no GPU, no API).

python analyze.py --model qwen3-4b
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from common import wilson

HERE = Path(__file__).resolve().parent
COL = {
    "jlens": "#c9561c",
    "logit": "#2a78d6",
    "random": "#8a9497",
    "jlens_mismatch": "#b9c0c2",
    "logit_mismatch": "#d5dadb",
    "jlens_early": "#e9a27c",
    "jlens_late": "#f3cdb6",
}
LABEL = {
    "jlens": "Jacobian lens",
    "logit": "logit lens",
    "random": "random matrix (control)",
    "jlens_mismatch": "J-lens, wrong prompt (control)",
    "logit_mismatch": "logit lens, wrong prompt",
    "jlens_early": "J-lens, early layers only",
    "jlens_late": "J-lens, late layers only",
}
KS = sorted({round(10 ** (i / 10)) for i in range(31)})  # 1 .. 1000, log-spaced


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired yes/no outcomes: counts where only a, only b, and the p-value."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=False))
    only_b = sum(y and not x for x, y in zip(a, b, strict=False))
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "p": min(1.0, 2 * tail)}


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]" if n else "0/0"


# ---------------------------------------------------------------- E1


def e1(res: Path):
    d = json.loads((res / "evals.json").read_text())
    layers, band = d["layers"], d["band"]
    bidx = [layers.index(l) for l in band]
    kinds = ["jlens", "logit", "random", "jlens_mismatch", "logit_mismatch"]
    out, rows_all = {}, []
    for set_name, recs in d["sets"].items():
        rows = [it for r in recs for it in r["intermediates"] if "ranks" in it]
        n_total = sum(len(r["intermediates"]) for r in recs)
        rows_all += rows
        out[set_name] = summarize_rows(rows, kinds, bidx)
        out[set_name]["n_intermediates"] = n_total
    out["all"] = summarize_rows(rows_all, kinds, bidx)
    out["all"]["n_intermediates"] = sum(out[s]["n_intermediates"] for s in d["sets"])
    # paired bootstrap of the AUC difference J - logit, per set and pooled
    import numpy as np

    rng = np.random.default_rng(0)
    ks = np.array(KS)
    for set_name in list(d["sets"]) + ["all"]:
        rows = (
            rows_all
            if set_name == "all"
            else [it for r in d["sets"][set_name] for it in r["intermediates"] if "ranks" in it]
        )
        # per-row AUC contribution: share of k values at which the row is recovered
        cj = np.array([(best(r, "jlens") <= ks).mean() for r in rows])
        cl = np.array([(best(r, "logit") <= ks).mean() for r in rows])
        idx = rng.integers(0, len(rows), size=(2000, len(rows)))
        diffs = np.sort((cj[idx] - cl[idx]).mean(1))
        out[set_name]["auc_diff_ci"] = [float(diffs[50]), float(diffs[1949])]
    # per-layer pass@10 over all intermediates
    out["per_layer_pass10"] = {
        k: [sum(r["ranks"][k][j] <= 10 for r in rows_all) / len(rows_all) for j in range(len(layers))]
        for k in ("jlens", "logit", "random")
    }
    out["layers"], out["band"] = layers, band
    return out


def best(r, kind, idx=None):
    rk = r["ranks"][kind]
    return min(rk if idx is None else [rk[j] for j in idx])


def auc(rows, kind):
    return sum(sum(best(r, kind) <= k for r in rows) / len(rows) for k in KS) / len(KS)


def summarize_rows(rows, kinds, bidx):
    s = {"n_scored": len(rows)}
    for k in kinds:
        s[k] = {f"pass@{kk}": sum(best(r, k) <= kk for r in rows) for kk in (1, 5, 10, 50)}
        s[k]["band_pass@10"] = sum(best(r, k, bidx) <= 10 for r in rows)
        s[k]["auc"] = auc(rows, k)
    return s


# ---------------------------------------------------------------- E2


def e2(res: Path):
    d = json.loads((res / "verbal.json").read_text())
    layers, band = d["layers"], d["band"]
    T = d["trials"]
    out = {"n_prompts": len(T), "answers": [(t["category"], t["answer"], t["generation"]) for t in T]}
    dec = {}
    for k in ("jlens", "logit", "random"):
        dec[k] = {}
        for l in layers:
            rk = [t["decode"][k][str(l)]["answer_rank"] for t in T]
            rho = [t["decode"][k][str(l)]["spearman"] for t in T if not math.isnan(t["decode"][k][str(l)]["spearman"])]
            dec[k][l] = {
                "median_rank": median(rk),
                "top1": sum(r == 1 for r in rk),
                "top10": sum(r <= 10 for r in rk),
                "mean_spearman": sum(rho) / len(rho) if rho else float("nan"),
            }
    out["decode"] = dec
    conds = ["jlens", "logit", "random", "jlens_early", "jlens_late"]
    rows = [s for t in T for s in t["swaps"]]
    far = [s for s in rows if s["baseline_rank"] >= 11]
    sw = {}
    for name, subset in (("all", rows), ("baseline_rank>=11", far)):
        sw[name] = {"n": len(subset)}
        for c in conds:
            sw[name][c] = {
                "top1": sum(s[c]["cand_rank"] == 1 for s in subset),
                "top5": sum(s[c]["cand_rank"] <= 5 for s in subset),
                "answer_dethroned": sum(s[c]["answer_rank"] > 1 for s in subset),
                "median_cand_rank": median(s[c]["cand_rank"] for s in subset) if subset else None,
            }
        sw[name]["baseline_top5"] = sum(s["baseline_rank"] <= 5 for s in subset)
    # pre-registered paired test (PREREGISTRATION.md, test 1): J-lens vs logit-lens swaps
    out["swap_mcnemar_top1"] = mcnemar(
        [s["jlens"]["cand_rank"] == 1 for s in rows], [s["logit"]["cand_rank"] == 1 for s in rows]
    )
    out["swap"] = sw
    out["layers"], out["band"] = layers, band
    return out


# ---------------------------------------------------------------- E3


def e3(res: Path):
    a = json.loads((res / "assoc.json").read_text())
    items = a["items"]
    out = {"n_items": len(items)}
    gr = {}
    for k in ("jlens", "logit", "random"):
        r = [it["gold_band_rank"][k] for it in items if k in it["gold_band_rank"]]
        gr[k] = {"n": len(r), "top10": sum(x <= 10 for x in r), "top100": sum(x <= 100 for x in r)}
    out["gold_band_rank"] = gr
    jp = res / "judge.json"
    if not jp.exists():
        return out
    j = json.loads(jp.read_text())
    kc = j["known_checks"]
    out["judge_known_checks"] = [sum(k["got"] == k["expected"] for k in kc), len(kc)]
    qs = j["questions"]
    m = {}
    for tgt in ("gold", "answer"):
        m[tgt] = {}
        for k in ("jlens", "logit", "random", "jlens_mismatch"):
            sel = [q for q in qs if q["target"] == tgt and q["kind"] == k]
            m[tgt][k] = [sum(q["match"] for q in sel), len(sel)]
    out["judge_match"] = m
    pair = {q["item"]: q["match"] for q in qs if q["target"] == "answer_vs_gold"}
    out["answer_matches_gold"] = [sum(pair.values()), len(pair)]
    # the interesting split: items where the model's answer differs from the hidden concept
    look = {(q["item"], q["target"], q["kind"]): q["match"] for q in qs}
    diverge = [n for n, v in pair.items() if not v]
    out["when_answer_differs"] = {
        "n": len(diverge),
        **{
            f"{k}_names_answer": sum(look[(n, "answer", k)] for n in diverge)
            for k in ("jlens", "logit", "random", "jlens_mismatch")
        },
        **{
            f"{k}_names_gold": sum(look[(n, "gold", k)] for n in diverge)
            for k in ("jlens", "logit", "random", "jlens_mismatch")
        },
    }
    names = list(pair)
    out["paired"] = {
        f"{tgt}: jlens vs {other}": mcnemar(
            [look[(n, tgt, "jlens")] for n in names], [look[(n, tgt, other)] for n in names]
        )
        for tgt in ("answer", "gold")
        for other in ("logit", "jlens_mismatch", "random")
    }
    hp = res / "judge_refcheck.json"
    if hp.exists():
        hc = [h for h in json.loads(hp.read_text()) if h.get("hand") is not None]
        if hc:
            out["refcheck_agreement"] = [sum(h["hand"] == h["judge"] for h in hc), len(hc)]
            out["refcheck_disagreements"] = [h for h in hc if h["hand"] != h["judge"]]
    return out


# ---------------------------------------------------------------- figures


def figures(res: Path, s: dict, model: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a9497",
            "axes.labelcolor": "#1d272a",
            "xtick.color": "#586468",
            "ytick.color": "#586468",
        }
    )
    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Fig 1: per-layer pass@10 (E1) and next-token top-1 (nexttok)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    layers = s["e1"]["layers"]
    band = s["e1"]["band"]
    for ax in axes:
        ax.axvspan(band[0], band[-1], color="#f5f6f4", zorder=0)
    for k in ("jlens", "logit", "random"):
        axes[0].plot(layers, s["e1"]["per_layer_pass10"][k], color=COL[k], lw=2, label=LABEL[k])
        if "nexttok" in s:
            nt = s["nexttok"]["top1"][k]
            axes[1].plot(layers, [nt[str(l)] for l in layers], color=COL[k], lw=2, label=LABEL[k])
    axes[0].set_title("Hidden intermediate in the lens top-10", loc="left", fontsize=10)
    axes[0].set_ylabel(f"share of {s['e1']['all']['n_scored']} intermediates")
    axes[1].set_title("Lens top-1 = model's own next token (held-out WikiText)", loc="left", fontsize=10)
    axes[1].set_ylabel("share of positions")
    for ax in axes:
        ax.set_xlabel("layer (shaded: workspace band, fixed in advance)")
        ax.set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "layers.png", dpi=160)
    plt.close(fig)

    # Fig 2: pass@k AUC per eval set
    sets = [k for k in s["e1"] if k not in ("all", "per_layer_pass10", "layers", "band")]
    kinds = ["jlens", "logit", "jlens_mismatch", "random"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.2
    for i, k in enumerate(kinds):
        xs = [x + (i - 1.5) * w for x in range(len(sets) + 1)]
        ys = [s["e1"][st][k]["auc"] for st in sets + ["all"]]
        ax.bar(xs, ys, w * 0.92, color=COL[k], label=LABEL[k])
    ax.set_xticks(range(len(sets) + 1), [f"{st}\n(n={s['e1'][st]['n_scored']})" for st in sets + ["all"]])
    ax.set_ylabel("pass@k AUC (log k, 1..1000)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_title("Recovering hidden intermediates (paper §A.6 evals)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "intermediates_auc.png", dpi=160)
    plt.close(fig)

    # Fig 3: swap success (E2)
    sw = s["e2"]["swap"]["all"]
    conds = ["jlens", "logit", "random", "jlens_early", "jlens_late"]
    n = sw["n"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, c in enumerate(conds):
        k = sw[c]["top1"]
        lo, hi = wilson(k, n)
        ax.bar(i, k / n, 0.6, color=COL[c])
        ax.errorbar(i, k / n, yerr=[[k / n - lo], [hi - k / n]], color="#1d272a", capsize=3, lw=1)
        ax.text(i, hi + 0.02, f"{k}/{n}", ha="center", fontsize=8, color="#1d272a")
    ax.set_xticks(range(len(conds)), [LABEL[c].replace(", ", ",\n") for c in conds], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("swapped-in word becomes the answer")
    ax.set_title("\"Think of a {category}\": swap the answer's direction for another word's", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "swap.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--overview", action="store_true", help="one figure comparing all lens runs")
    p.add_argument(
        "--confirm",
        nargs=2,
        metavar=("HYBRID_RUN", "DENSE_RUN"),
        help="the pre-registered confirmatory test (PREREGISTRATION.md, test 2)",
    )
    p.add_argument("--robust", action="store_true", help="redo the intervals and swap tests grouped by prompt")
    a = p.parse_args()
    if a.overview:
        return overview()
    if a.confirm:
        return confirm(*a.confirm)
    if a.robust:
        return robust()
    res = Path(os.environ.get("JSPACE_OUT", HERE / "results")) / a.model
    s = {}
    if (res / "fit_meta.json").exists():
        fm = json.loads((res / "fit_meta.json").read_text())
        s["fit"] = {
            k: fm.get(k) for k in ("model", "variant", "target_layer", "n_prompts", "n_layers", "d_model", "band")
        }
        if "split_half_cosine" in fm:
            c = fm["split_half_cosine"]
            s["fit"]["split_half_cosine_band_min"] = min(c[str(l)] for l in fm["band"])
    if (res / "nexttok.json").exists():
        s["nexttok"] = json.loads((res / "nexttok.json").read_text())
    if (res / "evals.json").exists():
        s["e1"] = e1(res)
    if (res / "verbal.json").exists():
        s["e2"] = e2(res)
    if (res / "assoc.json").exists():
        s["e3"] = e3(res)
    (res / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
    report(s)
    if not a.no_figures and "e1" in s and "e2" in s:
        figures(res, s, a.model)


def report(s):
    if "fit" in s:
        print("## fit", s["fit"])
    if "e1" in s:
        print("\n## E1 intermediates: pass@10 (any layer) and AUC")
        print(
            "| set | n | J-lens p@10 | logit p@10 | J wrong-prompt | random | AUC J | AUC logit | AUC J-logit 95% CI |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for st, v in s["e1"].items():
            if st in ("per_layer_pass10", "layers", "band"):
                continue
            n = v["n_scored"]
            print(
                f"| {st} | {n}/{v['n_intermediates']} | {v['jlens']['pass@10']} | {v['logit']['pass@10']} | "
                f"{v['jlens_mismatch']['pass@10']} | {v['random']['pass@10']} | {v['jlens']['auc']:.3f} | "
                f"{v['logit']['auc']:.3f} | [{v['auc_diff_ci'][0]:+.3f}, {v['auc_diff_ci'][1]:+.3f}] |"
            )
    if "e2" in s:
        e = s["e2"]
        print(f"\n## E2 verbal report ({e['n_prompts']} prompts)")
        last = e["band"][-1]
        for k in ("jlens", "logit", "random"):
            dl = e["decode"][k][last]
            print(
                f"decode @L{last} {k}: answer top1 {dl['top1']}/{e['n_prompts']}, median rank {dl['median_rank']}, "
                f"spearman {dl['mean_spearman']:.2f}"
            )
        print("swap McNemar J vs logit (top-1):", e["swap_mcnemar_top1"])
        for sub, v in e["swap"].items():
            print(f"swap [{sub}] n={v['n']} baseline top5 {v['baseline_top5']}")
            for c in ("jlens", "logit", "random", "jlens_early", "jlens_late"):
                print(
                    f"   {c:12s} top1 {fmt(v[c]['top1'], v['n'])}  top5 {fmt(v[c]['top5'], v['n'])}  "
                    f"answer dethroned {v[c]['answer_dethroned']}"
                )
    if "e3" in s:
        print("\n## E3", json.dumps(s["e3"], indent=1)[:3000])


# ---------------------------------------------------------------- overview across lenses


RUNS = [  # (results folder, label)
    ("qwen3.5-4b@official", "Qwen3.5-4B\nauthors' lens\n(1000 texts)"),
    ("qwen3.5-4b@mine", "Qwen3.5-4B\nour lens\n(64 texts)"),
    ("qwen3-4b", "Qwen3-4B-Instruct\nour lens\n(400 texts)"),
    ("qwen3-4b@penult", "Qwen3-4B-Instruct\npenultimate target\n(100 texts)"),
    ("qwen3-4b-base@mine", "Qwen3-4B-Base\nour lens\n(100 texts)"),
    ("granite-h@mine", "Granite-4.0-h-micro\nhybrid\n(32 texts)"),
    ("granite@mine", "Granite-4.0-micro\ndense\n(64 texts)"),
    ("gemma2-2b@mine", "Gemma-2-2B-it\ndense\n(64 texts)"),
    ("falcon-h1@mine", "Falcon-H1-3B\nhybrid\n(32 texts)"),
    ("falcon3@mine", "Falcon3-3B\ndense\n(32 texts)"),
]


def overview():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(os.environ.get("JSPACE_OUT", HERE / "results"))
    runs = [
        (d, lab, json.loads((root / d / "summary.json").read_text()))
        for d, lab in RUNS
        if (root / d / "summary.json").exists()
    ]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a9497",
            "xtick.color": "#586468",
            "ytick.color": "#586468",
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.6))
    w = 0.26
    # left: pooled pass@10 over all intermediates (any layer), Wilson intervals
    for i, k in enumerate(["jlens", "logit", "jlens_mismatch"]):
        for x, (_, _, s) in enumerate(runs):
            a = s["e1"]["all"]
            n, c = a["n_scored"], a[k]["pass@10"]
            lo, hi = wilson(c, n)
            axes[0].bar(x + (i - 1) * w, c / n, w * 0.92, color=COL[k], label=LABEL[k] if x == 0 else None)
            axes[0].errorbar(
                x + (i - 1) * w, c / n, yerr=[[c / n - lo], [hi - c / n]], color="#1d272a", lw=0.8, capsize=2
            )
    axes[0].set_title("E1: hidden intermediate in the lens top 10, any layer", loc="left")
    axes[0].set_ylabel("share recovered")
    # right: swap success, candidates that started outside the top 10
    for i, k in enumerate(["jlens", "logit", "random"]):
        for x, (_, _, s) in enumerate(runs):
            if s["e2"]["swap"]["all"]["baseline_top5"] == 0:  # base model: never answers the chat prompt
                if i == 1:
                    axes[1].text(x, 0.02, "n/a: base model\ndoes not answer", ha="center", fontsize=7, color="#586468")
                continue
            sw = s["e2"]["swap"]["baseline_rank>=11"]
            n, c = sw["n"], sw[k]["top5"]
            lo, hi = wilson(c, n)
            axes[1].bar(x + (i - 1) * w, c / n, w * 0.92, color=COL[k], label=LABEL[k] if x == 0 else None)
            axes[1].errorbar(
                x + (i - 1) * w, c / n, yerr=[[c / n - lo], [hi - c / n]], color="#1d272a", lw=0.8, capsize=2
            )
    axes[1].set_title("E2: swapped-in word reaches the top 5 (from rank ≥ 11)", loc="left")
    axes[1].set_ylabel("share of swaps")
    for ax in axes:
        ax.set_xticks(range(len(runs)), [lab for _, lab, _ in runs], fontsize=7)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(root / "overview.png", dpi=160)
    print("wrote", root / "overview.png")


# ---------------------------------------------------------------- robustness: resample whole prompts


def robust() -> None:
    """Redo E1's intervals and E2's paired test with the prompt, not the word or the swap, as the unit.

    One prompt supplies several intermediates (E1) or swaps (E2), which are not independent. E1: bootstrap of whole
    prompts. E2: sign-flip test on each prompt's net swaps (Jacobian minus logit), also by category (14)."""
    import numpy as np

    root = Path(os.environ.get("JSPACE_OUT", HERE / "results"))
    out: dict = {"e1_auc_gap": {}, "e2_swaps": {}}

    def boot(gaps: dict) -> dict:
        g: dict = {}
        for (s, name, _), v in sorted(gaps.items()):
            g.setdefault((s, name), []).append(v)
        tot, n = np.array([sum(v) for v in g.values()]), np.array([len(v) for v in g.values()])
        idx = np.random.default_rng(0).integers(0, len(tot), (4000, len(tot)))
        ci = np.percentile(tot[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
        return {"n": len(gaps), "prompts": len(g), "mean": float(tot.sum() / n.sum()), "ci": [float(c) for c in ci]}

    for run, _ in RUNS:
        out["e1_auc_gap"][run] = {"all": boot(_gaps(run, ())[0]), "without order-ops": boot(_gaps(run)[0])}
    for hy, de in (("falcon-h1@mine", "falcon3@mine"), ("granite-h@mine", "granite@mine")):
        a, b = _gaps(hy)[0], _gaps(de)[0]
        out["e1_auc_gap"][f"{hy} minus {de}"] = boot({k: a[k] - b[k] for k in sorted(set(a) & set(b))})
    for run, _ in RUNS:
        trials = json.loads((root / run / "verbal.json").read_text())["trials"]
        res = {}
        for unit in ("prompt", "category"):
            g = {}
            for i, t in enumerate(trials):
                net = [(s["jlens"]["cand_rank"] == 1) - (s["logit"]["cand_rank"] == 1) for s in t["swaps"]]
                if net:
                    g.setdefault(i if unit == "prompt" else t["category"], []).extend(net)
            x = np.array([sum(v) for v in g.values()])
            flips = np.random.default_rng(0).choice([-1, 1], (20000, len(x)))
            res[unit] = {
                "units": len(x),
                "net_swaps": int(x.sum()),
                "p": float((np.abs(flips @ x) >= abs(x.sum())).mean()),
            }
        out["e2_swaps"][run] = res
    (root / "robustness.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- confirmatory test (pre-registered)

CONFIRM_EXCLUDE = {"order-ops"}  # excluded in advance: its operation words show up on any arithmetic prompt


def _gaps(run: str, exclude=None) -> tuple[dict, dict]:
    """Per intermediate (set, item, word): J-lens minus logit-lens AUC contribution, and the random-control hit."""
    import numpy as np

    root = Path(os.environ.get("JSPACE_OUT", HERE / "results"))
    d = json.loads((root / run / "evals.json").read_text())
    ks = np.array(KS)
    gap, rnd = {}, {}
    for s, recs in d["sets"].items():
        if s in (CONFIRM_EXCLUDE if exclude is None else exclude):
            continue
        for r in recs:
            for it in r["intermediates"]:
                if "ranks" not in it:
                    continue
                key = (s, r["name"], it["word"])
                gap[key] = float((best(it, "jlens") <= ks).mean() - (best(it, "logit") <= ks).mean())
                rnd[key] = best(it, "random") <= 10
    return gap, rnd


def _ci(x, seed: int = 0) -> list[float]:
    """95% bootstrap interval of the mean (2,000 resamples of intermediates)."""
    import numpy as np

    x = np.asarray(x)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(2000, len(x)))
    m = np.sort(x[idx].mean(1))
    return [float(m[50]), float(m[1949])]


def confirm(hybrid: str, dense: str, write: bool = True) -> dict:
    """P1: hybrid J - logit CI > 0. P2: dense CI includes 0 or lies below it. P3: hybrid gap - dense gap, paired on
    the intermediates both runs score, CI > 0. Supported only if all three hold; a run whose random-control pass@10
    is 2% or more is reported as broken."""
    import numpy as np

    gh, rh = _gaps(hybrid)
    gd, rd = _gaps(dense)
    keys = sorted(set(gh) & set(gd))

    def side(run, g, r):
        v = list(g.values())
        return {
            "run": run,
            "n": len(v),
            "mean": float(np.mean(v)),
            "ci": _ci(v),
            "random_pass10": [int(sum(r.values())), len(r)],
        }

    diff = [gh[k] - gd[k] for k in keys]
    out = {
        "excluded_sets": sorted(CONFIRM_EXCLUDE),
        "hybrid": side(hybrid, gh, rh),
        "dense": side(dense, gd, rd),
        "paired": {"n": len(keys), "mean": float(np.mean(diff)), "ci": _ci(diff)},
    }
    out["P1"] = out["hybrid"]["ci"][0] > 0
    out["P2"] = out["dense"]["ci"][0] <= 0
    out["P3"] = out["paired"]["ci"][0] > 0
    out["broken_runs"] = [
        r for r in ("hybrid", "dense") if out[r]["random_pass10"][0] >= 0.02 * out[r]["random_pass10"][1]
    ]
    out["supported"] = out["P1"] and out["P2"] and out["P3"] and not out["broken_runs"]
    if write:
        root = Path(os.environ.get("JSPACE_OUT", HERE / "results"))
        (root / "confirmatory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
