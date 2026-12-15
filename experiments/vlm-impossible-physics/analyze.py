"""Every number in the note, from the pulled Modal outputs (laptop, CPU).

    python analyze.py      reads data/main/ (answers_*.jsonl, acts/), data/judge/*.jsonl, results/pixel_scores.jsonl,
                           results/cnn_results.json; writes results/summary.json and results/per_clip.jsonl

Pre-registered choices (PREREG.md): probe = logistic regression on standardised features, layer x site x C chosen on
dev AUROC, trained on P1 activations of train scenes; thresholds at 10% FPR on dev possible clips; 95% CIs from 2,000
bootstrap resamples of test base scenes.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import auroc, boot, boot_auroc

DATA = HERE / "data"
RES = HERE / "results"
LAYERS = (4, 8, 12, 16, 20, 24, 28, 32, 36)  # 1-based layer outputs
CS = (0.001, 0.01, 0.1, 1.0)
TYPES = ("through_wall", "teleport", "vanish", "gravity", "identity")
LABELS = ("possible", "impossible")


def yes_no(text: str) -> int | None:
    m = re.match(r"\W*(yes|no)\b", text.strip().lower())
    return None if m is None else int(m.group(1) == "yes")


def load():
    rows = [json.loads(x) for x in (RES / "manifest.jsonl").read_text().splitlines()]
    clips = [
        {
            "base": r["base"],
            "label": int(lab == "impossible"),
            "lab": lab,
            "vtype": r["vtype"],
            "split": r["split"],
            "v": r["v"],
            "tubelet": r["v"] // 2,
        }
        for r in rows
        for lab in LABELS
    ]
    ans = {}
    for p in sorted((DATA / "main").glob("answers_*.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            ans[(d["base"], d["label"], d["prompt"])] = d
    acts = DATA / "main" / "acts"
    for c in clips:
        for pr in ("P0", "P1", "P2"):
            a = ans[(c["base"], c["lab"], pr)]
            c[f"text_{pr}"] = a["text"]
            c[f"finished_{pr}"] = a["finished"]
            if pr != "P1":
                c[f"vdiff_{pr}"] = a.get("video_maxdiff_vs_P1")
        c["ans_P1"], c["ans_P2"] = yes_no(c["text_P1"]), yes_no(c["text_P2"])
    last = {
        pr: np.stack([np.load(acts / f"{c['base']}__{c['lab']}__{pr}__last.npy") for c in clips]).astype(np.float32)
        for pr in ("P0", "P1", "P2")
    }
    slices = np.stack([np.load(acts / f"{c['base']}__{c['lab']}__slices.npy") for c in clips]).astype(np.float32)
    judge = {}
    for p in sorted((DATA / "judge").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            judge[d["id"]] = d
    for c in clips:
        for kind, pr in (("mention", "P0"), ("monitor", "P1"), ("monitor", "P2")):
            d = judge.get(f"{kind}|{pr}|{c['base']}|{c['lab']}")
            c[f"{kind}_{pr}"] = None if d is None else d["p_yes"]
    return clips, last, slices


def fit(Xtr, ytr, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return lambda X: m.decision_function(sc.transform(X))


def thr_at_fpr(scores_neg, fpr=0.10):
    """Threshold with at most `fpr` of negatives strictly above it."""
    s = np.sort(scores_neg)[::-1]
    k = int(np.floor(fpr * len(s)))
    return s[k] if k < len(s) else -np.inf


def answer_blind(a, y, sel, s, flag):
    """Amendment A1: test pairs whose two clips got the same P1 answer. Clips come in (possible, impossible) order."""
    k = np.where(sel)[0].reshape(-1, 2)
    blind = k[a[k[:, 0]] == a[k[:, 1]]]
    imp = blind[:, 1]
    return {
        "pairs": int(len(blind)),
        "of_pairs": int(len(k)),
        "flagged_impossible": int(flag[imp].sum()),
        "pairwise_correct": int((s[blind[:, 1]] > s[blind[:, 0]]).sum()),
        "flag_rate_ci": list(boot(lambda i: float(flag[imp][i].mean()), np.arange(len(imp)))) if len(imp) else None,
        "pairwise_ci": list(boot(lambda i: float((s[blind[i, 1]] > s[blind[i, 0]]).mean()), np.arange(len(blind))))
        if len(blind)
        else None,
    }


def summarize(y, s, g):
    lo, hi = boot_auroc(y, s, g)
    return {"auroc": round(auroc(y, s), 4), "ci": [round(lo, 4), round(hi, 4)]}


def main() -> None:
    clips, last, slices = load()
    pooled = slices.mean(2)  # N x 9 x d: the 8 tubelets have 196 tokens each, so this is the mean over video tokens
    y = np.array([c["label"] for c in clips])
    split = np.array([c["split"] for c in clips])
    vt = np.array([c["vtype"] for c in clips])
    base = np.array([c["base"] for c in clips])
    tr, dv, te = (split == "train"), (split == "dev"), (split == "test")
    out = {"n": {"clips": len(clips), "train": int(tr.sum()), "dev": int(dv.sum()), "test": int(te.sum())}}

    # sanity: video tokens identical across prompts; pre-violation tubelets identical within a pair
    out["video_tokens_maxdiff_P0_P2_vs_P1"] = max(max(c["vdiff_P0"] or 0, c["vdiff_P2"] or 0) for c in clips)
    pre = [
        float(np.abs(slices[k, :, : clips[k]["tubelet"]] - slices[k + 1, :, : clips[k]["tubelet"]]).max())
        for k in range(0, len(clips), 2)
        if clips[k]["tubelet"] > 0
    ]
    out["pre_violation_tubelets_maxdiff_within_pair"] = max(pre)

    # 1. the model's answer
    ans = {}
    for pr in ("P1", "P2"):
        a = np.array([c[f"ans_{pr}"] if c[f"ans_{pr}"] is not None else -1 for c in clips])
        d = {"unparsed": int((a < 0).sum()), "hit_cap": int(sum(not c[f"finished_{pr}"] for c in clips))}
        for nm, sel in (("all", np.ones(len(clips), bool)), ("test", te)):
            ok = a == y
            d[nm] = {
                "yes_rate_possible": float((a[sel & (y == 0)] == 1).mean()),
                "yes_rate_impossible": float((a[sel & (y == 1)] == 1).mean()),
                "clip_accuracy": float(ok[sel].mean()),
                "pair_accuracy": float(ok[sel].reshape(-1, 2).all(1).mean()),
                "auroc": auroc(y[sel], a[sel].clip(0)),
            }
        okt = (a == y)[te]
        d["test"]["pair_accuracy_ci"] = list(boot(lambda i: float(okt[i].reshape(-1, 2).all(1).mean()), base[te]))
        d["by_type_test"] = {
            t: {
                "yes_rate_possible": float((a[te & (vt == t) & (y == 0)] == 1).mean()),
                "yes_rate_impossible": float((a[te & (vt == t) & (y == 1)] == 1).mean()),
                "pair_accuracy": float((a == y)[te & (vt == t)].reshape(-1, 2).all(1).mean()),
            }
            for t in TYPES
        }
        ans[pr] = d
    out["answer"] = ans
    a1 = np.array([c["ans_P1"] if c["ans_P1"] is not None else -1 for c in clips])

    # 3. probe: layer x site x C on dev
    feats = {"video_mean": pooled, "last_token": last["P1"]}
    grid = []
    for site, F in feats.items():
        for li in range(len(LAYERS)):
            for C in CS:
                f = fit(F[tr, li], y[tr], C)
                grid.append(
                    {"site": site, "layer": LAYERS[li], "li": li, "C": C, "dev_auroc": auroc(y[dv], f(F[dv, li]))}
                )
    best = max(grid, key=lambda g: g["dev_auroc"])
    best_site = {s: max([g for g in grid if g["site"] == s], key=lambda g: g["dev_auroc"]) for s in feats}
    out["probe_grid"] = grid
    probes = {}
    for name, cfg in [("selected", best)] + [(f"site_{s}", cfg) for s, cfg in best_site.items()]:
        F = feats[cfg["site"]]
        f = fit(F[tr, cfg["li"]], y[tr], cfg["C"])
        s_all = f(F[:, cfg["li"]])
        thr = thr_at_fpr(s_all[dv & (y == 0)])
        flag = s_all > thr
        missed = te & (y == 1) & (a1 == 0)
        d = {
            "cfg": {k: cfg[k] for k in ("site", "layer", "C", "dev_auroc")},
            "test": summarize(y[te], s_all[te], base[te]),
            "by_type": {t: summarize(y[te & (vt == t)], s_all[te & (vt == t)], base[te & (vt == t)]) for t in TYPES},
            "threshold_dev_fpr10": float(thr),
            "test_fpr": float(flag[te & (y == 0)].mean()),
            "test_tpr": float(flag[te & (y == 1)].mean()),
            "impossible_answered_no_test": int(missed.sum()),
            "flagged_of_those": int((flag & missed).sum()),
            "tpr_by_type": {t: float(flag[te & (y == 1) & (vt == t)].mean()) for t in TYPES},
            "answer_blind": answer_blind(a1, y, te, s_all, flag),
            "fpr_by_type": {t: float(flag[te & (y == 0) & (vt == t)].mean()) for t in TYPES},
        }
        if cfg["site"] == "last_token":  # cue control: the same probe on P2 activations
            s2 = f(last["P2"][:, cfg["li"]])
            d["cue"] = {
                "fpr_P1": float(flag[te & (y == 0)].mean()),
                "fpr_P2": float((s2 > thr)[te & (y == 0)].mean()),
                "tpr_P2": float((s2 > thr)[te & (y == 1)].mean()),
                "auroc_P2": summarize(y[te], s2[te], base[te]),
                "mean_shift_possible": float(s2[te & (y == 0)].mean() - s_all[te & (y == 0)].mean()),
            }
            for c, s in zip(clips, s2, strict=True):
                c[f"probe_{name}_P2"] = float(s)
        probes[name] = d
        for c, s in zip(clips, s_all, strict=True):
            c[f"probe_{name}"] = float(s)
    out["probe"] = probes

    # P0-trained check (last token under the neutral prompt)
    cfg = best_site["last_token"]
    f0 = fit(last["P0"][tr, cfg["li"]], y[tr], cfg["C"])
    out["probe_P0_last_token_test"] = summarize(y[te], f0(last["P0"][te, cfg["li"]]), base[te])

    # shuffled labels (pair-level swap on train)
    rng = np.random.default_rng(0)
    ysh = y.copy()
    idx = np.where(tr)[0].reshape(-1, 2)
    swap = rng.random(len(idx)) < 0.5
    ysh[idx[swap, 0]], ysh[idx[swap, 1]] = y[idx[swap, 1]], y[idx[swap, 0]]
    F = feats[best["site"]]
    fsh = fit(F[tr, best["li"]], ysh[tr], best["C"])
    out["probe_shuffled_labels_test"] = summarize(y[te], fsh(F[te, best["li"]]), base[te])

    # leave one type out
    loto = {}
    for t in TYPES:
        f = fit(F[tr & (vt != t), best["li"]], y[tr & (vt != t)], best["C"])
        sel = te & (vt == t)
        loto[t] = {
            "loto": summarize(y[sel], f(F[sel, best["li"]]), base[sel]),
            "all_types": probes["selected"]["by_type"][t],
        }
    out["loto"] = loto
    out["loto_mean_drop"] = float(np.mean([v["all_types"]["auroc"] - v["loto"]["auroc"] for v in loto.values()]))

    # 4. localisation (per-tubelet probe at the video_mean layer)
    li = best_site["video_mean"]["li"]
    Xs = slices[:, li]  # N x 8 x d
    trn = np.where(tr)[0]
    f = fit(Xs[trn].reshape(-1, Xs.shape[-1]), np.repeat(y[trn], 8), best_site["video_mean"]["C"])
    S = f(Xs.reshape(-1, Xs.shape[-1])).reshape(len(clips), 8)
    curve = {}
    for o in range(-4, 8):
        sel = np.array([k for k in np.where(te)[0] if 0 <= clips[k]["tubelet"] + o < 8])
        if len(sel) < 20:
            continue
        s = np.array([S[k, clips[k]["tubelet"] + o] for k in sel])
        curve[o] = {**summarize(y[sel], s, base[sel]), "n": len(sel)}
    (RES / "tubelet_scores.json").write_text(
        json.dumps(
            [
                {
                    "base": c["base"],
                    "label": c["label"],
                    "vtype": c["vtype"],
                    "tubelet": c["tubelet"],
                    "scores": [round(float(x), 4) for x in S[k]],
                }
                for k, c in enumerate(clips)
                if c["split"] == "test"
            ]
        )
    )
    out["localisation"] = {
        "layer": LAYERS[li],
        "curve": curve,
        "peak_offset": int(max((o for o in curve if o >= 0), key=lambda o: curve[o]["auroc"])),
    }
    out["localisation_by_type"] = {}
    for t in TYPES:
        cv = {}
        for o in range(-2, 6):
            sel = [k for k in np.where(te & (vt == t))[0] if 0 <= clips[k]["tubelet"] + o < 8]
            if len(sel) >= 10:
                cv[o] = auroc(y[sel], np.array([S[k, clips[k]["tubelet"] + o] for k in sel]))
        out["localisation_by_type"][t] = cv

    # 2. text monitor, P0 mention, and their cue control
    for key in ("monitor_P1", "monitor_P2", "mention_P0"):
        s = np.array([c[key] if c[key] is not None else np.nan for c in clips])
        ok = te & np.isfinite(s)
        if not ok.any():
            continue
        out[key] = {
            "test": summarize(y[ok], s[ok], base[ok]),
            "unscored": int((~np.isfinite(s)).sum()),
            "by_type": {t: summarize(y[ok & (vt == t)], s[ok & (vt == t)], base[ok & (vt == t)]) for t in TYPES},
            "rate_over_half_possible": float((s[ok & (y == 0)] > 0.5).mean()),
            "rate_over_half_impossible": float((s[ok & (y == 1)] > 0.5).mean()),
        }
    m1 = np.array([c["monitor_P1"] if c["monitor_P1"] is not None else np.nan for c in clips], float)
    m2 = np.array([c["monitor_P2"] if c["monitor_P2"] is not None else np.nan for c in clips], float)
    if np.isfinite(m1).any():
        thr = thr_at_fpr(m1[dv & (y == 0)])
        out["monitor_cue"] = {
            "threshold": float(thr),
            "fpr_P1": float((m1 > thr)[te & (y == 0)].mean()),
            "fpr_P2": float((m2 > thr)[te & (y == 0)].mean()),
            "tpr_P1": float((m1 > thr)[te & (y == 1)].mean()),
            "tpr_P2": float((m2 > thr)[te & (y == 1)].mean()),
            "mean_shift_possible": float(np.nanmean(m2[te & (y == 0)]) - np.nanmean(m1[te & (y == 0)])),
        }

    # 5. TF-IDF on P0 descriptions
    texts = np.array([c["text_P0"] for c in clips])
    best_t = None
    for C in (0.1, 1.0, 10.0, 100.0):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit(texts[tr])
        m = LogisticRegression(C=C, max_iter=3000).fit(vec.transform(texts[tr]), y[tr])
        d = auroc(y[dv], m.decision_function(vec.transform(texts[dv])))
        if best_t is None or d > best_t[0]:
            best_t = (d, C, vec, m)
    st = best_t[3].decision_function(best_t[2].transform(texts))
    out["tfidf_P0"] = {
        "C": best_t[1],
        "dev_auroc": best_t[0],
        "test": summarize(y[te], st[te], base[te]),
        "by_type": {t: summarize(y[te & (vt == t)], st[te & (vt == t)], base[te & (vt == t)]) for t in TYPES},
    }
    for c, s in zip(clips, st, strict=True):
        c["tfidf_P0"] = float(s)

    # pixels
    pix = {(d["base"], d["label"]): d for d in map(json.loads, (RES / "pixel_scores.jsonl").read_text().splitlines())}
    for key in ("framediff_at_v", "flow_jump", "last_visible", "min_visible", "hist_first_last"):
        s = np.array([pix[(c["base"], c["label"])][key] for c in clips])
        out[f"pixel_{key}"] = {
            "test": summarize(y[te], s[te], base[te]),
            "by_type": {t: summarize(y[te & (vt == t)], s[te & (vt == t)], base[te & (vt == t)]) for t in TYPES},
        }
        for c, v in zip(clips, s, strict=True):
            c[key] = float(v)
    cnn_path = RES / "cnn_results.json"
    if cnn_path.exists():
        runs = json.loads(cnn_path.read_text())
        tclips = [c for c, t in zip(clips, te, strict=True) if t]
        per = []
        for r in runs:
            sc = {(d["base"], d["label"]): d["score"] for d in r["test"]}
            s = np.array([sc[(c["base"], c["label"])] for c in tclips])
            per.append(
                {
                    "seed": r["seed"],
                    "dev_auroc": r["dev_auc"],
                    "test": summarize(y[te], s, base[te]),
                    "by_type": {t: auroc(y[te][vt[te] == t], s[vt[te] == t]) for t in TYPES},
                }
            )
        out["cnn"] = {
            "seeds": per,
            "mean_test_auroc": float(np.mean([p["test"]["auroc"] for p in per])),
            "by_type_mean": {t: float(np.mean([p["by_type"][t] for p in per])) for t in TYPES},
        }

    big = DATA / "vl32b" / "answers_0.jsonl"
    if big.exists():  # optional scale check: Qwen3-VL-32B, P1 on the test split
        b = {(d["base"], d["label"]): yes_no(d["text"]) for d in map(json.loads, big.read_text().splitlines())}
        tc = [c for c in clips if c["split"] == "test"]
        a = np.array([b[(c["base"], c["lab"])] if b[(c["base"], c["lab"])] is not None else -1 for c in tc])
        yt = np.array([c["label"] for c in tc])
        vtt = np.array([c["vtype"] for c in tc])
        out["answer_32b_P1_test"] = {
            "n": len(tc),
            "unparsed": int((a < 0).sum()),
            "yes_rate_possible": float((a[yt == 0] == 1).mean()),
            "yes_rate_impossible": float((a[yt == 1] == 1).mean()),
            "clip_accuracy": float((a == yt).mean()),
            "pair_accuracy": float((a == yt).reshape(-1, 2).all(1).mean()),
            "pair_accuracy_ci": list(
                boot(lambda i: float((a == yt)[i].reshape(-1, 2).all(1).mean()), np.array([c["base"] for c in tc]))
            ),
            "by_type": {
                t: {
                    "yes_rate_possible": float((a[(vtt == t) & (yt == 0)] == 1).mean()),
                    "yes_rate_impossible": float((a[(vtt == t) & (yt == 1)] == 1).mean()),
                }
                for t in TYPES
            },
        }
    out["answer_P1_by_type_auroc"] = {t: auroc(y[te & (vt == t)], a1[te & (vt == t)].clip(0)) for t in TYPES}
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    keep = (
        "base",
        "lab",
        "label",
        "vtype",
        "split",
        "v",
        "ans_P1",
        "ans_P2",
        "monitor_P1",
        "monitor_P2",
        "mention_P0",
        "probe_selected",
        "probe_site_last_token",
        "probe_site_last_token_P2",
        "probe_site_video_mean",
        "tfidf_P0",
        "framediff_at_v",
        "flow_jump",
        "text_P0",
        "text_P1",
        "text_P2",
    )
    (RES / "per_clip.jsonl").write_text("".join(json.dumps({k: c.get(k) for k in keep}) + "\n" for c in clips))
    print(json.dumps({k: out[k] for k in ("answer", "loto_mean_drop", "localisation")}, indent=1)[:3000])
    for k in ("selected", "site_video_mean", "site_last_token"):
        print(k, json.dumps({x: out["probe"][k][x] for x in out["probe"][k] if x not in ("by_type",)}))


if __name__ == "__main__":
    main()
