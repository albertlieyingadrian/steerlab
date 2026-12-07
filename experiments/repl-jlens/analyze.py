"""Score the pre-registered tests from the shipped results (no GPU).

    .venv/bin/python experiments/repl-jlens/analyze.py [results_dir]

Reads results/{profiles,probes,sweep,fit_meta}.json, results/eval_tokens.npz and results/gens/chains.jsonl;
writes results/summary.json and prints every number the note quotes.

Deciles follow the paper (Section 3, "Evaluation"): pool the held-out tokens (here the uniform 50% sample of each
held-out chain, so loud positions are not over-represented), cut them into ten equal-count bins by a loudness score,
and compute balanced accuracy per bin; 95% intervals come from 300 bootstrap resamples of held-out chains.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
CRITS = ("P", "logit", "W", "random")
ARCHS = ("linear", "MLP")
N_BOOT = 300


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def bal_acc_from_counts(n, c) -> float:
    """n, c: [K] totals and correct per class; mean recall over classes present."""
    m = n > 0
    return float(np.mean(c[m] / n[m])) if m.any() else float("nan")


def deciles(score, y, pred, chain, n_cls, n_bins=10, seed=0) -> dict:
    """Balanced accuracy per loudness decile, with chain-bootstrap intervals and the top-minus-bottom difference."""
    order = np.argsort(score, kind="stable")
    bins = np.empty(len(score), int)
    bins[order] = np.minimum((np.arange(len(score)) * n_bins) // len(score), n_bins - 1)
    chains_u, cidx = np.unique(chain, return_inverse=True)
    C = len(chains_u)
    n = np.zeros((n_bins, n_cls, C))
    c = np.zeros((n_bins, n_cls, C))
    np.add.at(n, (bins, y, cidx), 1)
    np.add.at(c, (bins, y, cidx), (pred == y).astype(float))
    acc = np.array([bal_acc_from_counts(n[b].sum(-1), c[b].sum(-1)) for b in range(n_bins)])
    rng = np.random.default_rng(seed)
    boots = np.zeros((N_BOOT, n_bins))
    for i in range(N_BOOT):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        boots[i] = [bal_acc_from_counts(n[b] @ w, c[b] @ w) for b in range(n_bins)]
    diff = boots[:, -1] - boots[:, 0]
    return {
        "acc": acc.tolist(),
        "lo": np.nanpercentile(boots, 2.5, axis=0).tolist(),
        "hi": np.nanpercentile(boots, 97.5, axis=0).tolist(),
        "diff": float(acc[-1] - acc[0]),
        "diff_ci": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))],
        "spearman": spearman(np.arange(n_bins), acc),
        "n_tokens": len(score),
        "n_chains": int(C),
        "edges": [float(np.min(score[bins == b])) for b in range(n_bins)],
    }


def post_hoc(z, sub, y_dir, near) -> dict:
    """Checks added after reading the results (labelled post hoc in the note):
    1. a lens-free baseline: held-out tokens within 2 of a written direction word, against each lens's loudest decile;
    2. how many of each criterion's selected positions sit next to a written direction word;
    3. the loudest token types under P and the logit lens once direction words and their +-2 neighbours are removed."""
    out: dict = {"surface_baseline": {}, "selected_near_vd": {}, "top_tokens": {}}
    for arch in ARCHS:
        p = z[f"pred|direction|random|{arch}"][sub].astype(int)

        def ba(mask):
            n = np.bincount(y_dir[mask], minlength=4).astype(float)
            c = np.bincount(y_dir[mask][p[mask] == y_dir[mask]], minlength=4).astype(float)
            return {"acc": bal_acc_from_counts(n, c), "n": int(mask.sum())}

        row = {"all": ba(np.ones_like(near)), "near_vd": ba(near), "not_near_vd": ba(~near)}
        for lens in ("P", "logit", "W"):
            s = z[f"loud|{lens}|direction"][sub]
            row[f"{lens}_top_decile"] = ba(s >= np.quantile(s, 0.9))
        out["surface_baseline"][arch] = row
    for crit in CRITS:
        m = z[f"sel_{crit}"]
        out["selected_near_vd"][crit] = float(z["near_vd"][m].mean())
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
        for lens in ("P", "logit"):
            s = z[f"loud|{lens}|direction"]
            idx = np.where(sub & ~z["near_vd"])[0]
            counts: dict[int, int] = {}
            for t in z["token"][idx]:
                counts[int(t)] = counts.get(int(t), 0) + 1
            rows, seen = [], set()
            for i in idx[np.argsort(-s[idx], kind="stable")]:
                t = int(z["token"][i])
                if t in seen:
                    continue
                seen.add(t)
                rows.append({"token": tok.decode([t]), "n": counts[t], "loudness": float(s[i])})
                if len(rows) == 15:
                    break
            out["top_tokens"][lens] = rows
    except Exception as e:  # noqa: BLE001 - the tokenizer is optional for this table
        out["top_tokens"]["error"] = str(e)
    print("\npost hoc: lens-free baseline (random-trained probes on held-out tokens)")
    for arch, row in out["surface_baseline"].items():
        print(f"  {arch}: " + "  ".join(f"{k}={v['acc']:.3f} (n={v['n']})" for k, v in row.items()))
    print(f"  selected positions within 2 of a direction word: {out['selected_near_vd']}")
    for lens, rows in out["top_tokens"].items():
        if lens != "error":
            print(
                f"  loudest non-direction tokens, {lens}: " + ", ".join(f"{r['token']!r} ({r['n']})" for r in rows[:10])
            )
    return out


def main() -> None:
    prof = json.loads((RES / "profiles.json").read_text())
    probes = json.loads((RES / "probes.json").read_text())
    sweep = json.loads((RES / "sweep.json").read_text())
    fit = json.loads((RES / "fit_meta.json").read_text())
    z = np.load(RES / "eval_tokens.npz")
    L = probes["lstar"]
    S = {"lstar": L}

    # ------------------------------------------------------------- 1. layer profiles
    pr = prof["profiles"]
    S["lstar_by"] = {k: v for k, v in prof["lstar"].items()}
    full = np.array(pr["P|direction"])
    drops = [np.array(pr[f"P|drop{i}"]) for i in range(5) if f"P|drop{i}" in pr]
    S["drop_robustness"] = {
        "argmax": [int(d.argmax()) for d in drops],
        "r_min": float(min(np.corrcoef(full, d)[0, 1] for d in drops)) if drops else None,
    }
    print(
        f"l* (P, direction) = {L} of {prof['n_layers']}; W {prof['lstar']['W|direction']}; logit "
        f"{prof['lstar']['logit|direction']}; P grid {prof['lstar']['P|grid']}; anchor {prof['lstar']['P|anchor']}"
    )
    print(f"  20%-drop draws: argmax {S['drop_robustness']['argmax']}, min r = {S['drop_robustness']['r_min']}")
    print(
        f"  grid lens: {fit['n_contexts']} contexts; split-half cosine min "
        f"{min(fit['split_half_cosine'].values()):.3f}; vs WikiText lens median "
        f"{np.median(list(fit['grid_vs_wiki_cosine'].values())):.3f}"
    )

    # ------------------------------------------------------------- 2. cross-selection (Table 1)
    S["cross"] = probes["cross"]
    S["cross_side"] = probes["cross_side"]
    print("\ncross-selection, direction (rows: trained on; columns: evaluated on)")
    for crit in CRITS:
        for arch in ARCHS:
            r = probes["cross"][f"{crit}|{arch}"]
            print(f"  {crit:6s} {arch:6s} " + "  ".join(f"{e}={r[e]['mean']:.3f}" for e in CRITS))

    # ------------------------------------------------------------- 3. deciles
    sub = z["in_sub"]
    chain = z["chain"][sub]
    y_dir = z["y_dir"][sub].astype(int)
    y_side = z["y_side"][sub].astype(int)
    near = z["near_vd"][sub]
    scores = {k.split("|", 1)[1]: z[k][sub] for k in z.files if k.startswith("loud|")}
    S["n_sub_tokens"] = int(sub.sum())
    S["n_sub_chains"] = len(np.unique(chain))
    dec = {}
    for task, y, n_cls in (("direction", y_dir, 4), ("goal_side", y_side, 2)):
        m = y >= 0
        for crit in CRITS:
            for arch in ARCHS:
                pred = z[f"pred|{task}|{crit}|{arch}"][sub].astype(int)
                for sname in ("P|direction", "logit|direction", "W|direction", "P|grid", "logit|grid", "P|anchor"):
                    for excl in (False, True):
                        mm = m & (~near if excl else True)
                        key = f"{task}|{crit}|{arch}|{sname}|{'excl' if excl else 'all'}"
                        dec[key] = deciles(scores[sname][mm], y[mm], pred[mm], chain[mm], n_cls)
    S["deciles"] = dec

    def d(task, crit, arch, sname, excl=False):
        return dec[f"{task}|{crit}|{arch}|{sname}|{'excl' if excl else 'all'}"]

    print("\ndeciles, direction probes, decile 1 -> 10 (diff [95% CI], spearman)")
    for sname in ("P|direction", "logit|direction", "W|direction", "P|grid"):
        for excl in (False, True):
            print(f"  ranked by {sname}{' (V_d +-2 removed)' if excl else ''}:")
            for crit in CRITS:
                for arch in ARCHS:
                    r = d("direction", crit, arch, sname, excl)
                    print(
                        f"    {crit:6s} {arch:6s} {r['acc'][0]:.3f} -> {r['acc'][-1]:.3f}  diff {r['diff']:+.3f} "
                        f"[{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]  rho {r['spearman']:.2f}"
                    )

    # ------------------------------------------------------------- 4. sweep
    sw = sweep["sweep"]
    S["sweep"] = sw
    n_layers = len(sw["direction|P|linear"]["mean"])
    gaps, plateau = {}, {}
    for task in ("direction", "goal_side"):
        for arch in ARCHS:
            a = np.array(sw[f"{task}|P|{arch}"]["mean"])
            b = np.array(sw[f"{task}|random|{arch}"]["mean"])
            g = a - b
            gaps[f"{task}|{arch}"] = {
                "min": float(g.min()),
                "max": float(g.max()),
                "n_layers_loud_wins": int((g > 0).sum()),
                "argmin": int(g.argmin()),
            }
            best = int(a.argmax())
            plateau[f"{task}|{arch}"] = {
                "best_layer": best,
                "best": float(a[best]),
                "at_lstar": float(a[L]),
                "gap_to_best": float(a[best] - a[L]),
                "max_seed_sd": float(max(sw[f"{task}|P|{arch}"]["sd"])),
                "middle_layer": n_layers // 2,
                "at_middle": float(a[n_layers // 2]),
            }
    S["sweep_gaps"], S["plateau"] = gaps, plateau
    print("\nsweep: loud (P) minus random, per layer")
    for k, v in gaps.items():
        print(
            f"  {k}: loud wins at {v['n_layers_loud_wins']}/{n_layers} layers, gap {v['min']:+.3f} .. {v['max']:+.3f}"
        )
    for k, v in plateau.items():
        print(
            f"  {k}: best layer {v['best_layer']} ({v['best']:.3f}); l*={L} ({v['at_lstar']:.3f}); gap {v['gap_to_best']:.3f};"
            f" middle layer {v['middle_layer']} ({v['at_middle']:.3f})"
        )

    # ------------------------------------------------------------- 5. lens as a classifier, correlations, labels
    clf = {}
    for lens in ("P", "W", "logit"):
        lp = z[f"lp|{lens}|actions"][sub]
        pred = lp.argmax(1)
        n = np.bincount(y_dir, minlength=4).astype(float)
        c = np.bincount(y_dir[pred == y_dir], minlength=4).astype(float)
        clf[lens] = bal_acc_from_counts(n, c)
    S["lens_classifier"] = clf
    S["spearman_tokens"] = {
        "P_dir_vs_logit_dir": spearman(scores["P|direction"], scores["logit|direction"]),
        "P_dir_vs_W_dir": spearman(scores["P|direction"], scores["W|direction"]),
        "P_dir_vs_P_grid": spearman(scores["P|direction"], scores["P|grid"]),
        "logit_dir_vs_logit_grid": spearman(scores["logit|direction"], scores["logit|grid"]),
    }
    S["label_counts"] = np.bincount(y_dir, minlength=4).tolist()
    S["near_vd_share"] = float(near.mean())
    print(f"\nlens as classifier at l*: {clf}")
    print(f"token Spearman: {S['spearman_tokens']}")
    print(
        f"labels UP/DOWN/LEFT/RIGHT on the decile set: {S['label_counts']}; share near a V_d token: {near.mean():.3f}"
    )

    # ------------------------------------------------------------- 6. tests
    def t1(sname, excl=False):
        ok = [
            (
                d("direction", c_, a_, sname, excl)["spearman"] >= 0.7
                and d("direction", c_, a_, sname, excl)["diff_ci"][0] > 0
            )
            for c_ in CRITS
            for a_ in ARCHS
        ]
        rnd = all(
            d("direction", "random", a_, sname, excl)["spearman"] >= 0.7
            and d("direction", "random", a_, sname, excl)["diff_ci"][0] > 0
            for a_ in ARCHS
        )
        return {"n_ok": int(sum(ok)), "random_ok": bool(rnd), "pass": bool(sum(ok) >= 6 and rnd)}

    def t6(sname):
        return {
            "pass": bool(all(d("direction", "random", a_, sname, True)["diff_ci"][0] > 0 for a_ in ARCHS)),
            "diffs": [d("direction", "random", a_, sname, True)["diff"] for a_ in ARCHS],
        }

    T = {}
    T["T1"] = t1("P|direction")
    T["T2"] = {
        "pass": bool(all(gaps[f"direction|{a_}"]["n_layers_loud_wins"] == n_layers for a_ in ARCHS)),
        **{a_: gaps[f"direction|{a_}"] for a_ in ARCHS},
    }
    T["T3"] = {
        "pass": bool(all(plateau[f"direction|{a_}"]["gap_to_best"] <= 0.02 for a_ in ARCHS)),
        **{a_: plateau[f"direction|{a_}"] for a_ in ARCHS},
    }
    dir_diff = [d("direction", "random", a_, "P|direction")["diff"] for a_ in ARCHS]
    grid_diff = [d("direction", "random", a_, "P|grid")["diff"] for a_ in ARCHS]
    T["T4"] = {
        "pass": bool(
            all(abs(g) < 0.5 * dd for g, dd in zip(grid_diff, dir_diff, strict=True))
            and abs(S["spearman_tokens"]["P_dir_vs_P_grid"]) < 0.3
        ),
        "dir_diff": dir_diff,
        "grid_diff": grid_diff,
        "rho": S["spearman_tokens"]["P_dir_vs_P_grid"],
    }
    side = [d("goal_side", "random", a_, "P|direction") for a_ in ARCHS]
    T["T5"] = {
        "pass": bool(all(s["diff_ci"][0] > 0 for s in side)),
        "diffs": [s["diff"] for s in side],
        "cis": [s["diff_ci"] for s in side],
    }
    T["T6"] = t6("P|direction")
    t7 = [
        probes["cross"][f"{c_}|{a_}"]["P"]["mean"] > probes["cross"][f"{c_}|{a_}"]["logit"]["mean"]
        for c_ in CRITS
        for a_ in ARCHS
    ]
    T["T7"] = {"pass": bool(all(t7)), "n_ok": int(sum(t7))}
    T["T8"] = {"pass": bool(clf["P"] < 0.40), "value": clf["P"]}
    logit_t1, logit_t6 = t1("logit|direction"), t6("logit|direction")
    W_t1, W_t6 = t1("W|direction"), t6("W|direction")
    T["logit_T1"], T["logit_T6"], T["W_T1"], T["W_T6"] = logit_t1, logit_t6, W_t1, W_t6
    if T["T7"]["pass"] and T["T6"]["pass"] and not logit_t6["pass"]:
        verdict = "J-Lens matters"
    elif not T["T7"]["pass"] and logit_t1["pass"] and logit_t6["pass"]:
        verdict = "logit lens does as well"
    else:
        verdict = "mixed"
    T["jlens_vs_logit"] = verdict
    S["tests"] = T
    print("\ntests:")
    for k, v in T.items():
        print(
            f"  {k}: {v if isinstance(v, str) else ('PASS' if v.get('pass') else 'fail')}  "
            f"{ {kk: vv for kk, vv in v.items() if kk != 'pass'} if isinstance(v, dict) else '' }"
        )

    preds = {
        "P1": T["T1"]["pass"],
        "P2": T["T2"]["pass"],
        "P3": T["T3"]["pass"],
        "P4": T["T4"]["pass"],
        "P5": T["T5"]["pass"],
        "P6": T["T6"]["pass"],
        "P7": T["T7"]["pass"],
        "P8": T["T8"]["pass"],
        "P9": 12 <= L <= 27,
        "P10": abs(prof["lstar"]["W|direction"] - L) <= 3,
    }
    probs = {
        "P1": 0.70,
        "P2": 0.55,
        "P3": 0.60,
        "P4": 0.65,
        "P5": 0.65,
        "P6": 0.50,
        "P7": 0.40,
        "P8": 0.70,
        "P9": 0.75,
        "P10": 0.60,
    }
    brier = float(np.mean([(probs[k] - float(v)) ** 2 for k, v in preds.items()]))
    S["predictions"] = {"outcomes": {k: bool(v) for k, v in preds.items()}, "probs": probs, "brier": brier}
    print(f"\npredictions: {S['predictions']['outcomes']}  Brier {brier:.3f}")

    # ------------------------------------------------------------- 7. post hoc (added after reading the results)
    S["post_hoc"] = post_hoc(z, sub, y_dir, near)
    (RES / "summary.json").write_text(json.dumps(S, indent=1))
    print("\nwrote results/summary.json")


if __name__ == "__main__":
    main()
