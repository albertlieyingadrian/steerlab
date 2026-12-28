"""Every number in the note, from the pulled Modal outputs (laptop, CPU).

    python analyze.py     reads results/manifest.jsonl, data/answers/*.jsonl, data/packed/main/*, data/ep6_pooled.npz,
                          data/pixel_scores.jsonl, data/pixel_feats.npz; writes results/summary.json, results/per_video.jsonl

Pre-registered choices (PREREG.md): refit probes = standardise + logistic regression, layer x C chosen by inner 4-fold
scene-grouped CV inside each of 5 outer scene-grouped folds (fixed: scene ids sorted, permuted with default_rng(0),
fold = position mod 5); zero-shot = Ep 6's layer-20 probe (C = 0.1) fitted on Ep 6's 800 train clips; thresholds at 10%
FPR on held-out possible videos; 95% CIs from 2,000 bootstrap resamples of scenes (IntPhys 2) or setups (Physics-IQ).
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import auroc, boot

DATA = HERE / "data"
RES = HERE / "results"
EP6 = HERE.parent / "vlm-impossible-physics"
LAYERS = (4, 8, 12, 16, 20, 24, 28, 32, 36)
CS = (0.001, 0.01, 0.1, 1.0)
EP6_LAYER, EP6_C = 4, 0.1  # index of layer 20; Ep 6's selected probe
CONDITIONS = ("permanence", "immutability", "continuity", "solidity")


def yes_no(text: str) -> int | None:
    m = re.match(r"\W*(yes|no)\b", text.strip().lower())
    return None if m is None else int(m.group(1) == "yes")


def fit(Xtr, ytr, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return lambda X: m.decision_function(sc.transform(X))


def thr_at_fpr(neg, fpr=0.10):
    s = np.sort(neg)[::-1]
    k = int(np.floor(fpr * len(s)))
    return s[k] if k < len(s) else -np.inf


def ci_auroc(y, s, g):
    y, s = np.asarray(y), np.asarray(s, float)
    lo, hi = boot(lambda i: auroc(y[i], s[i]), g)
    return {"auroc": round(auroc(y, s), 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(y)}


def ci_mean(x, g):
    x = np.asarray(x, float)
    lo, hi = boot(lambda i: float(x[i].mean()), g)
    return {"mean": round(float(x.mean()), 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(x)}


def outer_folds(groups, k=5, seed=0):
    uniq = sorted(set(groups))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    f = {uniq[p]: pos % k for pos, p in enumerate(perm)}
    return np.array([f[g] for g in groups])


def _inner_auc(F, y, inner, li, C):
    s = np.zeros(len(y))
    for f in np.unique(inner):
        tr, te = inner != f, inner == f
        s[te] = fit(F[tr, li], y[tr], C)(F[te, li])
    return auroc(y, s)


def nested_cv(F, y, groups, outer, Cs=CS):
    """F: N x L x d. Returns out-of-fold scores, the chosen (layer index, C) per outer fold, and the fold models."""
    oof = np.zeros(len(y))
    chosen, models = [], []
    for f in np.unique(outer):
        tr, te = outer != f, outer == f
        inner = outer_folds(groups[tr], k=4, seed=1)
        grid = [(li, C) for li in range(F.shape[1]) for C in Cs]
        aucs = Parallel(n_jobs=6)(delayed(_inner_auc)(F[tr], y[tr], inner, li, C) for li, C in grid)
        li, C = grid[int(np.argmax(aucs))]
        m = fit(F[tr, li], y[tr], C)
        oof[te] = m(F[te, li])
        chosen.append({"fold": int(f), "layer_index": int(li), "C": C, "inner_auroc": round(float(max(aucs)), 4)})
        models.append((li, C, m, te))
    return oof, chosen, models


def pairwise(score, pair_of, label):
    """Per index-matched pair: 1 if the impossible video scores higher, 1/2 on a tie, else 0."""
    d: dict = {}
    for s, p, lab in zip(score, pair_of, label):
        d.setdefault(p, {})[lab] = s
    keys = sorted(k for k, v in d.items() if 0 in v and 1 in v)
    return keys, np.array([1.0 if d[k][1] > d[k][0] else 0.5 if d[k][1] == d[k][0] else 0.0 for k in keys])


def main() -> None:
    man = [json.loads(x) for x in (RES / "manifest.jsonl").read_text().splitlines()]
    mv = {r["vid"]: r for r in man}
    ans: dict = {}
    for p in sorted((DATA / "answers").glob("answers_*.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            ans[(d["vid"], d["prompt"])] = d
    out: dict = {}

    def packed(ds, mode, what):
        stem = DATA / "packed" / "main" / f"{ds}_{mode}"
        return json.loads(Path(f"{stem}_vids.json").read_text()), np.load(f"{stem}_{what}.npy")

    # ---------------------------------------------------------------- Ep 6 probe, re-fitted (reproduction gate)
    z = np.load(DATA / "ep6_pooled.npz")
    X6, keys6 = z["X"].astype(np.float32), list(z["keys"])
    m6 = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    meta6 = {
        f"{r['base']}__{lab}": (r["split"], int(lab == "impossible")) for r in m6 for lab in ("possible", "impossible")
    }
    sp6 = np.array([meta6[k][0] for k in keys6])
    y6 = np.array([meta6[k][1] for k in keys6])
    ep6_models = {li: fit(X6[sp6 == "train", li], y6[sp6 == "train"], EP6_C) for li in range(9)}
    ep6_test = auroc(y6[sp6 == "test"], ep6_models[EP6_LAYER](X6[sp6 == "test", EP6_LAYER]))
    ep6_thr = thr_at_fpr(ep6_models[EP6_LAYER](X6[(sp6 == "dev") & (y6 == 0), EP6_LAYER]))
    out["ep6_reproduction"] = {
        "test_auroc": round(ep6_test, 4),
        "target": 0.9856,
        "pass": abs(ep6_test - 0.9856) <= 0.005,
    }
    assert out["ep6_reproduction"]["pass"], out["ep6_reproduction"]

    # ---------------------------------------------------------------- IntPhys 2
    vids, pooled32 = packed("intphys2", "f32", "pooled")
    _, tub32 = packed("intphys2", "f32", "tub")
    _, last1 = packed("intphys2", "f32", "last_P1")
    _, last2 = packed("intphys2", "f32", "last_P2")
    vids16, pooled16 = packed("intphys2", "f16", "pooled")
    assert vids16 == vids and len(vids) == 1012, (len(vids), len(vids16))
    R = [mv[v] for v in vids]
    y = np.array([r["label"] for r in R])
    scene = np.array([r["scene"] for r in R])
    pair = np.array([r["pair"] for r in R])
    cond = np.array([r["condition"] for r in R])
    diff = np.array([r["difficulty"] for r in R])
    game = np.array([r["game"] for r in R])
    camera = np.array([int(r["camera"] == "Moving") for r in R])
    outer = outer_folds(scene)
    out["n"] = {
        "videos": len(vids),
        "scenes": len(set(scene)),
        "pairs": len(set(pair)),
        "games": len(set(game)),
        "videos_and_impossible_by_fold": {
            int(f): [int((outer == f).sum()), int(y[outer == f].sum())] for f in range(5)
        },
    }

    def A(prompt, field="score"):
        return np.array([ans[(v, prompt)][field] for v in vids], float)

    # sanity: the video tokens do not depend on the prompt
    out["video_tokens_P2_vs_P1"] = {
        "max_abs": max(ans[(v, "f32:P2")]["video_maxdiff_vs_P1"] for v in vids),
        "max_rel": max(ans[(v, "f32:P2")]["video_reldiff_vs_P1"] for v in vids),
    }

    # ---------------------------------------------------------------- 1. the answer
    p1b = np.array([-1 if (a := yes_no(ans[(v, "f32:P1")]["text"])) is None else a for v in vids])
    p2b = np.array([-1 if (a := yes_no(ans[(v, "f32:P2")]["text"])) is None else a for v in vids])
    s_p1, s_p2, s_p16 = A("f32:P1"), A("f32:P2"), A("f16:P1")
    s_pba, s_pbb = A("f32:PBa"), A("f32:PBb")
    s_pb = (s_pba + s_pbb) / 2
    answer = {
        "P1_binary": {
            "unparsed": int((p1b < 0).sum()),
            "yes_rate_possible": ci_mean(p1b[y == 0] == 1, scene[y == 0]),
            "yes_rate_impossible": ci_mean(p1b[y == 1] == 1, scene[y == 1]),
            "auroc": ci_auroc(y, p1b.clip(0), scene),
            "hit_cap": int(sum(not ans[(v, "f32:P1")]["finished"] for v in vids)),
        },
        "P1_continuous": ci_auroc(y, s_p1, scene),
        "P1_f16_continuous": ci_auroc(y, s_p16, scene),
        "PB_continuous": ci_auroc(y, s_pb, scene),
        "PBa_continuous": ci_auroc(y, s_pba, scene),
        "PBb_continuous": ci_auroc(y, s_pbb, scene),
        "PB_binary": {
            "impossible_rate_possible_a": round(float((s_pba[y == 0] > 0).mean()), 4),
            "impossible_rate_impossible_a": round(float((s_pba[y == 1] > 0).mean()), 4),
            "impossible_rate_possible_b": round(float((s_pbb[y == 0] > 0).mean()), 4),
            "impossible_rate_impossible_b": round(float((s_pbb[y == 1] > 0).mean()), 4),
            "same_in_both_orders": round(float(((s_pba > 0) == (s_pbb > 0)).mean()), 4),
            "accuracy_a": round(float(((s_pba > 0) == y).mean()), 4),
            "accuracy_b": round(float(((s_pbb > 0) == y).mean()), 4),
        },
        "mass_min": {
            p: round(float(A(p, "mass").min()), 4) for p in ("f32:P1", "f32:P2", "f32:PBa", "f32:PBb", "f16:P1")
        },
    }
    fc = [d for (v, p), d in ans.items() if p.startswith("fc:") and v.startswith("ip2_")]
    fc_pairs = sorted({d["vid"] for d in fc})
    fc_lo = {k: np.mean([d["imp_logodds"] for d in fc if d["vid"] == k]) for k in fc_pairs}
    answer["FC"] = {
        "items": len(fc),
        "pairs": len(fc_pairs),
        "item_accuracy": ci_mean([float(d["imp_logodds"] > 0) for d in fc], [d["vid"].rsplit("_", 1)[0] for d in fc]),
        "pair_accuracy_mean_logodds": ci_mean(
            [float(fc_lo[k] > 0) for k in fc_pairs], [k.rsplit("_", 1)[0] for k in fc_pairs]
        ),
        "picks_video_2_rate": round(float(np.mean([d["score"] > 0 for d in fc])), 4),
        "by_order": {
            o: round(float(np.mean([d["imp_logodds"] > 0 for d in fc if d["prompt"] == f"fc:{o}"])), 4)
            for o in ("imp_first", "imp_second")
        },
        "mass_min": round(float(min(d["mass"] for d in fc)), 4),
    }
    best_answer_name = max(("P1_continuous", "PB_continuous"), key=lambda k: answer[k]["auroc"])
    best_answer = s_p1 if best_answer_name == "P1_continuous" else s_pb
    answer["best_single_video"] = best_answer_name
    out["answer"] = answer

    # ---------------------------------------------------------------- 2. zero-shot Ep 6 probe
    zs16 = ep6_models[EP6_LAYER](pooled16[:, EP6_LAYER])
    zs32 = ep6_models[EP6_LAYER](pooled32[:, EP6_LAYER])
    out["zero_shot"] = {
        "f16": ci_auroc(y, zs16, scene),
        "f32": ci_auroc(y, zs32, scene),
        "f16_flag_rate_at_ep6_threshold": {
            "possible": round(float((zs16[y == 0] > ep6_thr).mean()), 4),
            "impossible": round(float((zs16[y == 1] > ep6_thr).mean()), 4),
        },
        "f16_all_layers_exploratory": {
            LAYERS[li]: round(auroc(y, ep6_models[li](pooled16[:, li])), 4) for li in range(9)
        },
        "f32_all_layers_exploratory": {
            LAYERS[li]: round(auroc(y, ep6_models[li](pooled32[:, li])), 4) for li in range(9)
        },
    }

    # ---------------------------------------------------------------- 3-5. refit probes (nested, scene-grouped)
    refit, chosen, fold_models = nested_cv(pooled32, y, scene, outer)
    out["refit_mean"] = {"oof": ci_auroc(y, refit, scene), "chosen": chosen}
    tub_scores = np.zeros(len(y))
    T, d = tub32.shape[2], tub32.shape[-1]
    for li, C, _, te in fold_models:
        m = fit(tub32[~te, li].astype(np.float32).reshape(-1, d), np.repeat(y[~te], T), C)
        tub_scores[te] = m(tub32[te, li].astype(np.float32).reshape(-1, d)).reshape(-1, T).max(1)
    out["refit_temporal_max"] = ci_auroc(y, tub_scores, scene)
    lt, lt_chosen, lt_models = nested_cv(last1, y, scene, outer)
    out["refit_last_token"] = {"oof": ci_auroc(y, lt, scene), "chosen": lt_chosen}
    rng = np.random.default_rng(0)  # shuffled-label control: labels permuted within each scene (keeps 2 + 2)
    ysh = y.copy()
    for s in np.unique(scene):
        k = np.where(scene == s)[0]
        ysh[k] = y[k][rng.permutation(len(k))]
    sh, _, _ = nested_cv(pooled32, ysh, scene, outer)
    out["control_shuffled_labels"] = ci_auroc(ysh, sh, scene)
    pc, pc_chosen, _ = nested_cv(pooled32, camera, scene, outer)
    out["control_positive_camera"] = {"oof": ci_auroc(camera, pc, scene), "chosen": pc_chosen}
    lg, lg_chosen, _ = nested_cv(pooled32, y, scene, np.unique(game, return_inverse=True)[1])
    out["refit_leave_one_game_out"] = {"oof": ci_auroc(y, lg, scene), "chosen": lg_chosen}

    # ---------------------------------------------------------------- 6. pixel baselines
    pix = {d["vid"]: d for d in map(json.loads, (DATA / "pixel_scores.jsonl").read_text().splitlines())}
    pixel = {
        k: ci_auroc(y, [pix[v][k] for v in vids], scene)
        for k in ("framediff_max", "framediff_jump", "flow_jump", "end_start")
    }
    pf = np.load(DATA / "pixel_feats.npz")
    pidx = {v: i for i, v in enumerate(pf["vids"])}
    PX = pf["X"][[pidx[v] for v in vids]][:, None, :]
    px, px_chosen, _ = nested_cv(PX, y, scene, outer)
    pixel["trained_pixel_probe"] = {"oof": ci_auroc(y, px, scene), "chosen": px_chosen}
    pixel["file_size"] = ci_auroc(y, [mv[v]["bytes"] for v in vids], scene)
    pixel["n_frames"] = ci_auroc(y, [mv[v]["n_frames"] for v in vids], scene)
    out["pixel"] = pixel

    # ---------------------------------------------------------------- 8. cue control
    fpr1, fpr2, tpr1, tpr2 = [], [], [], []
    for li, _, m, te in lt_models:
        thr = thr_at_fpr(lt[te & (y == 0)])
        s2 = m(last2[te, li])
        fpr1.append((lt[te & (y == 0)] > thr).mean())
        fpr2.append((s2[y[te] == 0] > thr).mean())
        tpr1.append((lt[te & (y == 1)] > thr).mean())
        tpr2.append((s2[y[te] == 1] > thr).mean())
    out["cue"] = {
        "answer_yes_rate_possible_P1": round(float((p1b[y == 0] == 1).mean()), 4),
        "answer_yes_rate_possible_P2": round(float((p2b[y == 0] == 1).mean()), 4),
        "answer_yes_rate_impossible_P1": round(float((p1b[y == 1] == 1).mean()), 4),
        "answer_yes_rate_impossible_P2": round(float((p2b[y == 1] == 1).mean()), 4),
        "answer_P2_unparsed": int((p2b < 0).sum()),
        "answer_P2_continuous": ci_auroc(y, s_p2, scene),
        "answer_mean_logodds_shift_possible": round(float(s_p2[y == 0].mean() - s_p1[y == 0].mean()), 4),
        "last_token_fpr_P1": round(float(np.mean(fpr1)), 4),
        "last_token_fpr_P2": round(float(np.mean(fpr2)), 4),
        "last_token_tpr_P1": round(float(np.mean(tpr1)), 4),
        "last_token_tpr_P2": round(float(np.mean(tpr2)), 4),
    }

    # ---------------------------------------------------------------- comparisons, pairwise, breakdowns
    d_lo, d_hi = boot(lambda i: auroc(y[i], refit[i]) - auroc(y[i], best_answer[i]), scene)
    out["refit_minus_best_answer"] = {
        "diff": round(auroc(y, refit) - auroc(y, best_answer), 4),
        "ci": [round(d_lo, 4), round(d_hi, 4)],
    }
    t_lo, t_hi = boot(lambda i: auroc(y[i], tub_scores[i]) - auroc(y[i], refit[i]), scene)
    out["temporal_minus_mean"] = {
        "diff": round(auroc(y, tub_scores) - auroc(y, refit), 4),
        "ci": [round(t_lo, 4), round(t_hi, 4)],
    }
    scores = {
        "answer_P1": s_p1,
        "answer_PB": s_pb,
        "zero_shot_f16": zs16,
        "refit_mean": refit,
        "refit_temporal": tub_scores,
        "refit_last_token": lt,
        "pixel_probe": px,
        "framediff_max": np.array([pix[v]["framediff_max"] for v in vids]),
        "flow_jump": np.array([pix[v]["flow_jump"] for v in vids]),
    }
    pw = {}
    for k, s in scores.items():
        keys, acc = pairwise(s, pair, y)
        pw[k] = ci_mean(acc, [q.rsplit("_", 1)[0] for q in keys])
    out["pairwise_accuracy"] = pw
    out["by_condition"] = {
        c: {k: round(auroc(y[cond == c], s[cond == c]), 4) for k, s in scores.items()} | {"n": int((cond == c).sum())}
        for c in CONDITIONS
    }
    out["by_condition_ci"] = {
        c: {
            k: ci_auroc(y[cond == c], scores[k][cond == c], scene[cond == c])
            for k in ("answer_PB", "answer_P1", "refit_mean")
        }
        for c in CONDITIONS
    }
    out["by_difficulty"] = {
        dd: {k: round(auroc(y[diff == dd], s[diff == dd]), 4) for k, s in scores.items()}
        | {"n": int((diff == dd).sum())}
        for dd in sorted(set(diff))
    }

    # ---------------------------------------------------------------- exploratory, added after the results (A1)
    per_layer = {}
    for li in range(len(LAYERS)):
        s = np.zeros(len(y))
        for f in range(5):
            tr, te = outer != f, outer == f
            s[te] = fit(pooled32[tr, li], y[tr], 0.01)(pooled32[te, li])
        per_layer[LAYERS[li]] = round(auroc(y, s), 4)
    types = np.array([r["type"] for r in R])
    q_idx: dict = {}
    for k, (s_, t_) in enumerate(zip(scene, types)):
        q_idx.setdefault(s_, {})[t_] = k

    def quad(sc):
        both, cross = [], []
        for q in q_idx.values():
            p1, i1, i2, p2 = (q[t] for t in ("1_Possible", "1_Impossible", "2_Impossible", "2_Possible"))
            both.append(float(sc[i1] > sc[p1] and sc[i2] > sc[p2]))
            cross += [
                float(sc[i2] > sc[p1]) + 0.5 * (sc[i2] == sc[p1]),
                float(sc[i1] > sc[p2]) + 0.5 * (sc[i1] == sc[p2]),
            ]
        sq = sorted(q_idx)
        return {
            "both_twin_pairs_right": ci_mean(both, sq),
            "cross_pair_accuracy_shared_end": ci_mean(cross, np.repeat(sq, 2)),
        }

    fc_ties = [1.0 if d["imp_logodds"] > 0 else 0.5 if d["imp_logodds"] == 0 else 0.0 for d in fc]
    sh1 = {0: [], 1: []}
    for li, _, m, te in lt_models:
        s2 = m(last2[te, li])
        for lab in (0, 1):
            sh1[lab].append(float((s2[y[te] == lab] - lt[te & (y == lab)]).mean()))
    out["exploratory_post_hoc"] = {
        "refit_per_layer_C0.01": per_layer,
        "quadruplet": {k: quad(scores[k]) for k in ("refit_mean", "refit_last_token", "zero_shot_f16", "pixel_probe")},
        "FC_item_accuracy_ties_half": ci_mean(fc_ties, [d["vid"].rsplit("_", 1)[0] for d in fc]),
        "FC_ties": int(sum(d["imp_logodds"] == 0 for d in fc)),
        "last_token_mean_shift_under_cue": {"possible": round(float(np.mean(sh1[0])), 4), "impossible": round(float(np.mean(sh1[1])), 4)},
    }  # fmt: skip

    # ---------------------------------------------------------------- Physics-IQ (real footage)
    pv, ppool32 = packed("physiq", "f32", "pooled")
    _, ppool16 = packed("physiq", "f16", "pooled")
    PR = [mv[v] for v in pv]
    py_ = np.array([r["label"] for r in PR])  # 1 = time-reversed
    pg = np.array([r["scene"] for r in PR])
    real = py_ == 0

    def PA(prompt):
        return np.array([ans[(v, prompt)]["score"] for v in pv], float)

    pp1b = np.array([-1 if (a := yes_no(ans[(v, "f32:P1")]["text"])) is None else a for v in pv])
    pp2b = np.array([-1 if (a := yes_no(ans[(v, "f32:P2")]["text"])) is None else a for v in pv])
    ppb = (PA("f32:PBa") + PA("f32:PBb")) / 2
    flag_real, flag_rev, ref_scores = [], [], []  # IntPhys-trained fold models, each at its own 10%-FPR threshold
    for li, _, m, te in fold_models:
        thr = thr_at_fpr(refit[te & (y == 0)])
        s = m(ppool32[:, li])
        ref_scores.append(s)
        flag_real.append((s[real] > thr).mean())
        flag_rev.append((s[~real] > thr).mean())
    ref_mean = np.mean(ref_scores, 0)
    pz16 = ep6_models[EP6_LAYER](ppool16[:, EP6_LAYER])
    pfc = [d for (v, p), d in ans.items() if p.startswith("fc:") and v.startswith("piq_")]
    out["physiq"] = {
        "n": {"real": int(real.sum()), "reversed": int((~real).sum()), "setups": len(set(pg))},
        "P1_yes_rate_real": ci_mean(pp1b[real] == 1, pg[real]),
        "P1_yes_rate_reversed": ci_mean(pp1b[~real] == 1, pg[~real]),
        "P1_unparsed": int((pp1b < 0).sum()),
        "P2_yes_rate_real": round(float((pp2b[real] == 1).mean()), 4),
        "PB_impossible_rate_real_a": round(float((PA("f32:PBa")[real] > 0).mean()), 4),
        "PB_impossible_rate_real_b": round(float((PA("f32:PBb")[real] > 0).mean()), 4),
        "exploratory_real_vs_reversed": {
            "answer_P1_continuous": ci_auroc(py_, PA("f32:P1"), pg),
            "answer_PB_continuous": ci_auroc(py_, ppb, pg),
            "FC_item_accuracy": ci_mean(
                [float(d["imp_logodds"] > 0) for d in pfc], [mv[d["vid"]]["scene"] for d in pfc]
            ),
            "FC_items": len(pfc),
            "zero_shot_ep6_f16": ci_auroc(py_, pz16, pg),
            "refit_intphys_probe": ci_auroc(py_, ref_mean, pg),
            "pixel_end_start": ci_auroc(py_, [pix[v]["end_start"] for v in pv], pg),
            "pixel_flow_jump": ci_auroc(py_, [pix[v]["flow_jump"] for v in pv], pg),
        },
        "refit_intphys_probe_flag_rate_real": round(float(np.mean(flag_real)), 4),
        "refit_intphys_probe_flag_rate_reversed": round(float(np.mean(flag_rev)), 4),
        "zero_shot_ep6_flag_rate_real": round(float((pz16[real] > ep6_thr).mean()), 4),
        "zero_shot_ep6_flag_rate_reversed": round(float((pz16[~real] > ep6_thr).mean()), 4),
        "video_tokens_P2_vs_P1_max_abs": max(ans[(v, "f32:P2")]["video_maxdiff_vs_P1"] for v in pv),
    }

    # ---------------------------------------------------------------- predictions
    pz = out["pixel"]
    best_pixel = max(pz[k]["auroc"] for k in ("framediff_max", "framediff_jump", "flow_jump", "end_start"))
    pixel_ok = best_pixel <= 0.60 and pz["trained_pixel_probe"]["oof"]["auroc"] <= 0.65
    pred = [
        ("C7a", out["zero_shot"]["f16"]["auroc"], out["zero_shot"]["f16"]["auroc"] <= 0.60, "<= 0.60", 0.75),
        ("C7b", out["refit_minus_best_answer"]["diff"], out["refit_minus_best_answer"]["diff"] >= 0.10, ">= 0.10", 0.65),
        ("C7b_updated", out["refit_minus_best_answer"]["diff"], out["refit_minus_best_answer"]["diff"] >= 0.10, ">= 0.10", 0.40),
        ("P3", max(answer["P1_continuous"]["auroc"], answer["PB_continuous"]["auroc"]), max(answer["P1_continuous"]["auroc"], answer["PB_continuous"]["auroc"]) <= 0.60, "both <= 0.60", 0.85),
        ("P4", answer["FC"]["item_accuracy"]["mean"], answer["FC"]["item_accuracy"]["mean"] <= 0.60, "<= 0.60", 0.70),
        ("P5", [best_pixel, pz["trained_pixel_probe"]["oof"]["auroc"]], pixel_ok, "<= 0.60 and <= 0.65", 0.65),
        ("P6", out["temporal_minus_mean"]["diff"], out["temporal_minus_mean"]["diff"] >= 0.05, ">= 0.05", 0.40),
        ("P7", out["physiq"]["P1_yes_rate_real"]["mean"], out["physiq"]["P1_yes_rate_real"]["mean"] >= 0.30, ">= 0.30", 0.60),
    ]  # fmt: skip
    out["predictions"] = [
        {"id": n, "value": v, "rule": r, "hit": bool(h), "conf": c, "brier": round((c - float(h)) ** 2, 4)}
        for n, v, h, r, c in pred
    ]
    out["gates"] = {
        "ep6_reproduction": out["ep6_reproduction"]["pass"],
        "video_identity": out["video_tokens_P2_vs_P1"]["max_rel"] <= 0.01,
        "positive_control_ge_0.90": out["control_positive_camera"]["oof"]["auroc"] >= 0.90,
    }
    out["chosen_layers_count"] = dict(Counter(LAYERS[c["layer_index"]] for c in chosen))

    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    keep = []
    for k, v in enumerate(vids):
        r = mv[v]
        keep.append(
            {
                "vid": v,
                "scene": r["scene"],
                "pair": r["pair"],
                "label": int(r["label"]),
                "condition": r["condition"],
                "difficulty": r["difficulty"],
                "camera": r["camera"],
                **{k2: round(float(s[k]), 4) for k2, s in scores.items()},
                "answer_P1_binary": int(p1b[k]),
                "answer_P2_binary": int(p2b[k]),
            }
        )
    (RES / "per_video.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keep))
    print(json.dumps({k: out[k] for k in ("gates", "predictions", "refit_minus_best_answer")}, indent=1, default=float))


if __name__ == "__main__":
    main()
