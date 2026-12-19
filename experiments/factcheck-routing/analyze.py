"""
Routing between closed-book AI judges and real crowd committees on fact-checking (laptop, no GPU).

    python -I analyze.py            # tables + results/summary.json + figure
    python -I analyze.py --check    # print 10 items for a spot check

Reads ~/.cache/steerlab/factcheck-routing/{items.jsonl, judge_*.json}. Writes only aggregates to results/.

Primary task: binary (True = mostly-true/true/ABC positive; False = pants-on-fire/false/mostly-false/ABC negative),
half-true and ABC in-between left out. A human "judge" is a committee of k workers drawn without replacement from the
statement's workers; majority of leaning votes, ties (and all-midpoint committees) broken by a coin.

Uncertainty: R = 2,000 draws. Draw r resamples statements with replacement AND draws fresh committees, coin flips and
CV folds for every statement. Point estimates average the committee draws over the full statement set.
Routers are always scored out of fold (5-fold CV over statements) or use no labels (fixed q = 15%).
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/steerlab/factcheck-routing"
OUT = HERE / "results"
MODELS = ["Qwen3-8B", "Qwen3-32B", "gpt-oss-20b"]
KS = [1, 3, 5]
R = 2000
Q_GRID = np.arange(0, 101, 5)
SEED = 0


# ---------------------------------------------------------------- data


def parse_answer(text, words=("true", "false")):
    t = text.replace("<|return|>", "").replace("<|end|>", "").strip().lstrip("*\"' ").lower()
    for w in words:
        if t.startswith(w):
            return w
    return None


def load():
    items = [json.loads(line) for line in (CACHE / "items.jsonl").read_text().splitlines()]
    judges = {}
    for m in MODELS:
        j = json.loads((CACHE / f"judge_{m}.json").read_text())
        assert j["ids"] == [it["id"] for it in items]
        p = np.array([x["p"][0] for x in j["two"]])
        sc_ans = [[parse_answer(s) for s in ss] for ss in j["samples"]]
        n_valid = np.array([sum(a is not None for a in aa) for aa in sc_ans])
        sc = np.array([sum(a == "true" for a in aa) / max(n, 1) if n else 0.5 for aa, n in zip(sc_ans, n_valid)])
        p3 = np.array([x["p"] for x in j["three"]])  # false, mixed, true
        judges[m] = {
            "p": p,
            "sc": sc,
            "n_valid": n_valid,
            "mass": np.array([x["mass"] for x in j["two"]]),
            "mass3": np.array([x["mass"] for x in j["three"]]),
            "p3": p3,
            "raw": j,
        }
    return items, judges


# ---------------------------------------------------------------- committees


def committee(votes_list, k, rng, field="vote", n_classes=2):
    """One committee per item: (decision, agreement share). votes_list[i] = list of worker dicts."""
    dec, agree = np.zeros(len(votes_list), int), np.zeros(len(votes_list))
    for i, ws in enumerate(votes_list):
        pick = rng.choice(len(ws), size=min(k, len(ws)), replace=False)
        vs = [ws[j][field] for j in pick]
        counts = np.array([sum(v == c for v in vs) for c in range(n_classes)])
        top = np.flatnonzero(counts == counts.max())
        dec[i] = rng.choice(top)
        agree[i] = counts.max() / len(vs)
    return dec, agree


def full_crowd(votes_list, rng, field="vote", n_classes=2):
    return committee(votes_list, 10**6, rng, field, n_classes)


# ---------------------------------------------------------------- routers


def route_fixed_q(conf, q):
    """Defer the q% least-confident items (rank-based, ties broken by index)."""
    n = len(conf)
    m = int(round(n * q / 100))
    order = np.argsort(conf, kind="stable")
    defer = np.zeros(n, bool)
    defer[order[:m]] = True
    return defer


def route_cv_q(conf, ai_ok, hum_ok, folds):
    """Pick q on the training folds (best routed accuracy), apply the training-set confidence cut to the test fold."""
    defer = np.zeros(len(conf), bool)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        best_q, best = 0, -1
        for q in Q_GRID:
            d = route_fixed_q(conf[tr], q)
            acc = np.where(d, hum_ok[tr], ai_ok[tr]).mean()
            if acc > best + 1e-12:
                best, best_q = acc, q
        if best_q == 0:
            continue
        if best_q == 100:
            defer[te] = True
            continue
        defer[te] = conf[te] < np.quantile(conf[tr], best_q / 100)
    return defer


def _logit_fit(X, y, l2=1.0, iters=50):
    X = np.c_[np.ones(len(X)), X]
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * np.r_[0, w[1:]]
        H = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.diag(np.r_[1e-6, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return w


def route_logit(conf, agree, ai_pred, hum_pred, hum_ok, folds):
    """On disagreements, predict 'the committee is right' from (AI confidence, committee agreement); 5-fold CV."""
    dis = ai_pred != hum_pred
    defer = np.zeros(len(conf), bool)
    X = np.c_[conf, agree]
    for f in np.unique(folds):
        tr, te = (folds != f) & dis, (folds == f) & dis
        y = hum_ok[tr].astype(float)
        if len(y) < 4 or y.min() == y.max():
            defer[te] = (y.mean() > 0.5) if len(y) else False
            continue
        w = _logit_fit(X[tr], y)
        defer[te] = (np.c_[np.ones(te.sum()), X[te]] @ w) > 0
    return defer


def phi(a_err, b_err):
    a, b = a_err.astype(float), b_err.astype(float)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def ci(vals):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def auroc(score, ok):
    """P(score of a correct item > score of a wrong item); ties count half."""
    pos, neg = score[ok], score[~ok]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


# ---------------------------------------------------------------- main analysis

KEYS = [
    "hum",
    "oracle",
    "coin",
    "real",
    "hr_given_aiw",
    "phi",
    "r15",
    "rcv",
    "rlog",
    "r15_sc",
    "rcv_sc",
    "best",
    "g15",
    "gcv",
    "glog",
    "g15_sc",
    "gcv_sc",
    "defer_cv",
    "ai_minus_hum",
    "luck_share",
]


def analyse(alt_votes=False):
    items, judges = load()
    keep = [i for i, it in enumerate(items) if it["truth"] is not None]
    B = [items[i] for i in keep]
    y = np.array([it["truth"] for it in B])
    N = len(B)
    votes = [it["workers"] for it in B]
    if alt_votes:  # sensitivity: a worker on the midpoint counts as "true"
        votes = [[{**w, "vote": 1 if w["vote"] is None else w["vote"]} for w in ws] for ws in votes]
    rng = np.random.default_rng(SEED)

    ai = {}
    u = np.random.default_rng(SEED + 99).random(N)
    for m in MODELS:
        p = judges[m]["p"][keep]
        pred = (p > 0.5).astype(int)
        conf, conf_sc = np.maximum(p, 1 - p), np.abs(judges[m]["sc"][keep] - 0.5) + 0.5
        # Routing ranks by logprob confidence; ties (gpt-oss after reasoning is ~0/1 on most items) are broken by
        # self-consistency, then by a fixed random order. The raw logprob confidence is kept for AUROC.
        ai[m] = {
            "pred": pred,
            "ok": pred == y,
            "conf_raw": conf,
            "conf": conf + 1e-6 * conf_sc + 1e-9 * u,
            "conf_sc": conf_sc + 1e-6 * conf + 1e-9 * u,
            "p": p,
            "ties": int(N - len(np.unique(conf))),
        }

    idx = rng.integers(0, N, (R, N))  # statement resamples
    draws = {k: [committee(votes, k, rng) for _ in range(R)] for k in KS}  # committees inside each draw
    full = [full_crowd(votes, rng) for _ in range(200)]
    coins = rng.integers(0, 2, (R, N))
    folds = np.array([rng.permutation(np.arange(N) % 5) for _ in range(R)])

    subsets = {
        "SIGIR PolitiFact": [it["study"] == "SIGIR2020" and it["source"] == "politifact" for it in B],
        "SIGIR ABC (Australia)": [it["source"] == "abc" for it in B],
        "CIKM PolitiFact COVID-2020": [it["study"] == "CIKM2020" for it in B],
    }
    subsets = {k: np.array(v) for k, v in subsets.items()}
    res = {
        "n_items": N,
        "n_true": int(y.sum()),
        "n_false": int(N - y.sum()),
        "draws": R,
        "by_subset_n": {k: int(v.sum()) for k, v in subsets.items()},
        "models": {},
        "ai_ai_phi": {},
    }

    fc_ok = np.mean([d == y for d, _ in full], 0)
    res["full_crowd"] = {
        "acc": float(fc_ok.mean()),
        "ci": ci([fc_ok[ix].mean() for ix in idx]),
        "by_subset": {s: float(fc_ok[mk].mean()) for s, mk in subsets.items()},
    }
    res["crowd_by_subset"] = {}
    for k in KS:
        hk = np.mean([d == y for d, _ in draws[k]], 0)
        res["crowd_by_subset"][str(k)] = {s: float(hk[mk].mean()) for s, mk in subsets.items()}

    for m in MODELS:
        a = ai[m]
        mres = {
            "ai_acc": float(a["ok"].mean()),
            "ai_ci": ci([a["ok"][ix].mean() for ix in idx]),
            "ai_by_subset": {s: float(a["ok"][mk].mean()) for s, mk in subsets.items()},
            "ai_says_true_rate": float(a["pred"].mean()),
            "auroc_p_true_vs_truth": auroc(a["p"], y.astype(bool)),
            "majority_class_acc": float(max(y.mean(), 1 - y.mean())),
            "auroc_conf": auroc(a["conf_raw"], a["ok"]),
            "auroc_conf_sc": auroc(np.abs(judges[m]["sc"][keep] - 0.5), a["ok"]),
            "auroc_conf_tiebroken": auroc(a["conf"], a["ok"]),
            "conf_ties": a["ties"],
            "sc_agrees_with_greedy": float(((judges[m]["sc"][keep] > 0.5) == a["pred"]).mean()),
            "logprob_mass_median": float(np.median(judges[m]["mass"][keep])),
            "logprob_mass_min": float(np.min(judges[m]["mass"][keep])),
            "samples_valid_rate": float(judges[m]["n_valid"][keep].mean() / 8),
            "k": {},
        }
        d15 = route_fixed_q(a["conf"], 15)
        d15s = route_fixed_q(a["conf_sc"], 15)
        for k in KS:
            out = {key: [] for key in KEYS}  # bootstrap draws (statements resampled)
            pts = {key: [] for key in KEYS}  # same committee draws, full statement set
            for r in range(R):
                hpred, agree = draws[k][r]
                hok = hpred == y
                cok = coins[r] == y
                dcv = route_cv_q(a["conf"], a["ok"], hok, folds[r])
                dcvs = route_cv_q(a["conf_sc"], a["ok"], hok, folds[r])
                dlog = route_logit(a["conf"], agree, a["pred"], hpred, hok, folds[r])
                for target, ix, coin_ok in ((out, idx[r], a["ok"] | cok), (pts, np.arange(N), None)):
                    sel = lambda d: np.where(d, hok, a["ok"])[ix].mean()  # noqa: E731
                    ai_m, hum_m = a["ok"][ix].mean(), hok[ix].mean()
                    best = max(ai_m, hum_m)
                    aw = ~a["ok"][ix]
                    coin = coin_ok[ix].mean() if coin_ok is not None else (a["ok"] + (~a["ok"]) * 0.5)[ix].mean()
                    vals = {
                        "hum": hum_m,
                        "oracle": (a["ok"] | hok)[ix].mean(),
                        "coin": coin,
                        "hr_given_aiw": hok[ix][aw].mean() if aw.any() else np.nan,
                        "phi": phi(~a["ok"][ix], ~hok[ix]),
                        "r15": sel(d15),
                        "rcv": sel(dcv),
                        "rlog": sel(dlog),
                        "r15_sc": sel(d15s),
                        "rcv_sc": sel(dcvs),
                        "best": best,
                        "defer_cv": dcv[ix].mean(),
                    }
                    vals["real"] = vals["oracle"] - vals["coin"]
                    vals["ai_minus_hum"] = ai_m - hum_m
                    head = vals["oracle"] - ai_m  # the oracle's whole lift over the AI alone
                    vals["luck_share"] = (vals["coin"] - ai_m) / head if head > 0 else np.nan
                    for g, rr in (
                        ("g15", "r15"),
                        ("gcv", "rcv"),
                        ("glog", "rlog"),
                        ("g15_sc", "r15_sc"),
                        ("gcv_sc", "rcv_sc"),
                    ):
                        vals[g] = vals[rr] - best
                    for key, v in vals.items():
                        target[key].append(v)
            mres["k"][str(k)] = {key: [float(np.nanmean(pts[key])), *ci(out[key])] for key in KEYS}
            print(f"  {m} k={k} done", file=sys.stderr)
        res["models"][m] = mres
    for i, m1 in enumerate(MODELS):
        for m2 in MODELS[i + 1 :]:
            e1, e2 = ~ai[m1]["ok"], ~ai[m2]["ok"]
            res["ai_ai_phi"][f"{m1} vs {m2}"] = [phi(e1, e2), *ci([phi(e1[ix], e2[ix]) for ix in idx])]
    return res, items, judges


def three_way(items, judges):
    """Secondary: three-way labels on all 240, AI argmax vs committee plurality, oracle vs a uniform random guesser."""
    rng = np.random.default_rng(SEED + 1)
    y = np.array([it["truth3"] for it in items])
    votes = [it["workers"] for it in items]
    out = {"n_items": len(items), "truth_dist": np.bincount(y, minlength=3).tolist()}
    for m in MODELS:
        pred = judges[m]["p3"].argmax(1)
        ok = pred == y
        row = {"ai_acc": float(ok.mean()), "ai_pred_dist": np.bincount(pred, minlength=3).tolist(), "k": {}}
        for k in KS:
            accs, ors = [], []
            for _ in range(300):
                h, _ = committee(votes, k, rng, field="three", n_classes=3)
                hok = h == y
                accs.append(hok.mean())
                ors.append((ok | hok).mean())
            coin = float((ok + (~ok) / 3).mean())
            row["k"][str(k)] = {
                "hum": float(np.mean(accs)),
                "oracle": float(np.mean(ors)),
                "coin": coin,
                "real": float(np.mean(ors) - coin),
            }
        out[m] = row
    return out


def spot_check(n=10):
    items, judges = load()
    rng = np.random.default_rng(7)
    keep = [i for i, it in enumerate(items) if it["truth"] is not None]
    for i in rng.choice(keep, n, replace=False):
        it = items[i]
        vs = [w["vote"] for w in it["workers"]]
        print("=" * 100)
        print(f"{it['id']}  truth={it['truth']} ({it['gt_label']})  speaker={it['speaker']} {it['year']}")
        print("  ", it["statement"][:220])
        print(
            f"   crowd: n={len(vs)} true={vs.count(1)} false={vs.count(0)} mid={vs.count(None)}  "
            f"raw={[(w['scale'], w['value']) for w in it['workers']][:8]}..."
        )
        for m in MODELS:
            j = judges[m]
            two = j["raw"]["two"][i]
            print(
                f"   {m:12s} P(True)={j['p'][i]:.3f} mass={two['mass']:.3f} tok={two['token']!r} "
                f"sc={j['sc'][i]:.2f} p3={np.round(j['p3'][i], 2).tolist()} "
                f"samples={[s.strip()[:6] for s in j['raw']['samples'][i]]}"
            )
            if two.get("reasoning"):
                print("      reasoning:", two["reasoning"].replace("\n", " ")[:300])


def figure(res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        r = res["models"][m]
        xs = np.array(KS)
        series = [
            ("AI alone", [r["ai_acc"]] * 3, "#3b6fb6", "-"),
            ("crowd committee", [r["k"][str(k)]["hum"][0] for k in KS], "#c8702a", "-"),
            ("oracle, real crowd", [r["k"][str(k)]["oracle"][0] for k in KS], "#2e8b57", "-"),
            ("oracle, coin flips", [r["k"][str(k)]["coin"][0] for k in KS], "#2e8b57", "--"),
            ("confidence router, q = 15%", [r["k"][str(k)]["r15"][0] for k in KS], "#7b4fa0", "-"),
            ("logistic router (CV)", [r["k"][str(k)]["rlog"][0] for k in KS], "#7b4fa0", ":"),
        ]
        for name, ys, c, ls in series:
            ax.plot(xs, ys, ls, color=c, marker="o", ms=4, label=name)
        ax.axhline(r["majority_class_acc"], color="#888888", ls=":", lw=1, label="always answer False")
        ax.set_title(m)
        ax.set_xticks(KS)
        ax.set_xlabel("workers per committee (k)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"accuracy on {res['n_items']} binary statements")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "routing_accuracy.png", dpi=150)


def f(x):
    return f"{100 * x:.1f}"


def fci(v):
    return f"{100 * v[0]:+.1f} [{100 * v[1]:+.1f}, {100 * v[2]:+.1f}]"


def print_tables(res):
    print(f"N = {res['n_items']} binary statements ({res['n_true']} true, {res['n_false']} false)")
    print(f"full crowd majority: {f(res['full_crowd']['acc'])} {res['full_crowd']['by_subset']}")
    print(f"crowd by subset: {res['crowd_by_subset']}")
    for m in MODELS:
        r = res["models"][m]
        print(
            f"\n{m}: AI {f(r['ai_acc'])} [{f(r['ai_ci'][0])}, {f(r['ai_ci'][1])}] says-true {f(r['ai_says_true_rate'])}"
            f" AUROC(P(True) vs truth) {r['auroc_p_true_vs_truth']:.2f} AUROC(conf) {r['auroc_conf']:.2f} AUROC(sc) {r['auroc_conf_sc']:.2f} mass med {r['logprob_mass_median']:.3f}"
            f" min {r['logprob_mass_min']:.3f} valid {r['samples_valid_rate']:.2f} by subset "
            f"{ {s: round(100 * v, 1) for s, v in r['ai_by_subset'].items()} }"
        )
        for k in KS:
            x = r["k"][str(k)]
            print(
                f"  k={k}: crowd {f(x['hum'][0])} oracle {f(x['oracle'][0])} coin {f(x['coin'][0])} "
                f"real {fci(x['real'])} | P(h right|AI wrong) {f(x['hr_given_aiw'][0])} phi {x['phi'][0]:.2f} | "
                f"gain q15 {fci(x['g15'])} cv {fci(x['gcv'])} (defer {f(x['defer_cv'][0])}) logit {fci(x['glog'])}"
                f" | sc q15 {fci(x['g15_sc'])} | AI-crowd {fci(x['ai_minus_hum'])} luck {x['luck_share'][0]:.2f}"
                f" phi CI [{x['phi'][1]:.2f}, {x['phi'][2]:.2f}]"
            )
    print("\nAI-AI phi:", {k: [round(x, 2) for x in v] for k, v in res["ai_ai_phi"].items()})
    if "three_way" in res:
        print("three-way:", json.dumps(res["three_way"]))


def main():
    if "--check" in sys.argv:
        spot_check()
        return
    if "--figure" in sys.argv:
        figure(json.loads((OUT / "summary.json").read_text()))
        return
    OUT.mkdir(exist_ok=True)
    res, items, judges = analyse()
    res["three_way"] = three_way(items, judges)
    if "--alt" in sys.argv:
        alt, _, _ = analyse(alt_votes=True)
        res["sensitivity_midpoint_true"] = {
            m: {
                k: {x: alt["models"][m]["k"][k][x] for x in ("hum", "real", "g15", "glog")}
                for k in alt["models"][m]["k"]
            }
            for m in MODELS
        }
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    figure(res)
    print_tables(res)


if __name__ == "__main__":
    main()
