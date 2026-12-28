"""Amendment A2 (exploratory, CPU only, $0): is solidity unreadable, or only unused by the all-type probe?

    python solidity_check.py     reads the same saved vectors as analyze.py; writes results/solidity_check.json

Reuses analyze.py's helpers so the CV, folds and bootstrap match the main probe exactly. No model calls.
"""

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import (
    CS,
    EP6,
    EP6_C,
    EP6_LAYER,
    LAYERS,
    _inner_auc,
    ci_auroc,
    ci_mean,
    fit,
    nested_cv,
    outer_folds,
    pairwise,
)
from stats import auroc, boot

DATA, RES = HERE / "data", HERE / "results"


def packed(ds, mode, what):
    stem = DATA / "packed" / "main" / f"{ds}_{mode}"
    return json.loads(Path(f"{stem}_vids.json").read_text()), np.load(f"{stem}_{what}.npy")


def pair_ci(score, pair, y):
    keys, acc = pairwise(score, pair, y)
    return ci_mean(acc, [q.rsplit("_", 1)[0] for q in keys])


def select_and_fit(F, y, groups):
    """Layer x C by 4-fold scene-grouped CV on the training set, then one fit on all of it."""
    inner = outer_folds(groups, k=4, seed=1)
    grid = [(li, C) for li in range(F.shape[1]) for C in CS]
    aucs = Parallel(n_jobs=6)(delayed(_inner_auc)(F, y, inner, li, C) for li, C in grid)
    li, C = grid[int(np.argmax(aucs))]
    return li, C, round(float(max(aucs)), 4), fit(F[:, li], y, C)


def main() -> None:
    man = {r["vid"]: r for r in map(json.loads, (RES / "manifest.jsonl").read_text().splitlines())}
    vids, pooled = packed("intphys2", "f32", "pooled")
    _, tub = packed("intphys2", "f32", "tub")
    _, last1 = packed("intphys2", "f32", "last_P1")
    vids16, pooled16 = packed("intphys2", "f16", "pooled")
    assert vids16 == vids
    R = [man[v] for v in vids]
    y = np.array([r["label"] for r in R])
    scene = np.array([r["scene"] for r in R])
    pair = np.array([r["pair"] for r in R])
    cond = np.array([r["condition"] for r in R])
    game = np.array([r["game"] for r in R])
    camera = np.array([int(r["camera"] == "Moving") for r in R])
    S = cond == "solidity"
    ys, gs, ps = y[S], scene[S], pair[S]
    outer = outer_folds(gs)
    out: dict = {
        "n": {"videos": int(S.sum()), "scenes": len(set(gs)), "games": len(set(game[S])), "impossible": int(ys.sum())},
        "label": "exploratory (PREREG amendment A2), run after the note was published",
    }

    # 1. solidity-only refit: mean-pooled, time-local, last token
    sol, chosen, models = nested_cv(pooled[S], ys, gs, outer)
    out["solidity_only_mean"] = {"oof": ci_auroc(ys, sol, gs), "pairwise": pair_ci(sol, ps, ys), "chosen": chosen}
    tubS = tub[S]
    T, d = tubS.shape[2], tubS.shape[-1]
    ts = np.zeros(len(ys))
    for li, C, _, te in models:
        m = fit(tubS[~te, li].astype(np.float32).reshape(-1, d), np.repeat(ys[~te], T), C)
        ts[te] = m(tubS[te, li].astype(np.float32).reshape(-1, d)).reshape(-1, T).max(1)
    out["solidity_only_temporal_max"] = {"oof": ci_auroc(ys, ts, gs), "pairwise": pair_ci(ts, ps, ys)}
    lo, hi = boot(lambda i: auroc(ys[i], ts[i]) - auroc(ys[i], sol[i]), gs)
    out["temporal_minus_mean"] = {"diff": round(auroc(ys, ts) - auroc(ys, sol), 4), "ci": [round(lo, 4), round(hi, 4)]}
    lt, lt_chosen, _ = nested_cv(last1[S], ys, gs, outer)
    out["solidity_only_last_token"] = {
        "oof": ci_auroc(ys, lt, gs),
        "pairwise": pair_ci(lt, ps, ys),
        "chosen": lt_chosen,
    }

    # 2. per layer at C = 0.01, outer folds only
    per_layer = {}
    for li in range(len(LAYERS)):
        s = np.zeros(len(ys))
        for f in range(5):
            tr, te = outer != f, outer == f
            s[te] = fit(pooled[S][tr, li], ys[tr], 0.01)(pooled[S][te, li])
        per_layer[LAYERS[li]] = round(auroc(ys, s), 4)
    out["solidity_only_per_layer_C0.01"] = per_layer

    # 3. trained on the other three types (disjoint games and scenes), tested on solidity
    li, C, inner_auc, m = select_and_fit(pooled[~S], y[~S], scene[~S])
    o3 = m(pooled[S][:, li])
    out["other_three_to_solidity"] = {
        "layer": LAYERS[li],
        "C": C,
        "inner_auroc_other_three": inner_auc,
        "solidity": ci_auroc(ys, o3, gs),
        "pairwise": pair_ci(o3, ps, ys),
    }

    # 4. Episode 6's simulator probe refit on its through-wall clips only, applied unchanged (f16, layer 20)
    z = np.load(DATA / "ep6_pooled.npz")
    X6, keys6 = z["X"].astype(np.float32), list(z["keys"])
    m6 = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
    meta6 = {f"{r['base']}__{lab}": (r["split"], r["vtype"], int(lab == "impossible")) for r in m6 for lab in ("possible", "impossible")}  # fmt: skip
    sp6 = np.array([meta6[k][0] for k in keys6])
    vt6 = np.array([meta6[k][1] for k in keys6])
    y6 = np.array([meta6[k][2] for k in keys6])
    tw = (sp6 == "train") & (vt6 == "through_wall")
    mtw = fit(X6[tw, EP6_LAYER], y6[tw], EP6_C)
    twt = (sp6 == "test") & (vt6 == "through_wall")
    ztw = mtw(pooled16[S][:, EP6_LAYER])
    out["ep6_through_wall_probe"] = {
        "train_clips": int(tw.sum()),
        "ep6_through_wall_test_auroc": round(auroc(y6[twt], mtw(X6[twt, EP6_LAYER])), 4),
        "solidity": ci_auroc(ys, ztw, gs),
        "pairwise": pair_ci(ztw, ps, ys),
    }

    # 5. controls inside the subset
    rng = np.random.default_rng(0)
    ysh = ys.copy()
    for s_ in np.unique(gs):
        k = np.where(gs == s_)[0]
        ysh[k] = ys[k][rng.permutation(len(k))]
    sh, _, _ = nested_cv(pooled[S], ysh, gs, outer)
    out["control_shuffled_labels"] = ci_auroc(ysh, sh, gs)
    cam = camera[S]
    pc, _, _ = nested_cv(pooled[S], cam, gs, outer)
    out["control_positive_camera"] = {
        "oof": ci_auroc(cam, pc, gs),
        "moving": int(cam.sum()),
        "fixed": int((1 - cam).sum()),
    }
    pf = np.load(DATA / "pixel_feats.npz")
    pidx = {v: i for i, v in enumerate(pf["vids"])}
    PX = pf["X"][[pidx[v] for v in np.array(vids)[S]]][:, None, :]
    px, _, _ = nested_cv(PX, ys, gs, outer)
    out["pixel_probe"] = {"oof": ci_auroc(ys, px, gs), "pairwise": pair_ci(px, ps, ys)}
    out["by_game_solidity_only_mean"] = {
        g: round(auroc(ys[game[S] == g], sol[game[S] == g]), 4) for g in sorted(set(game[S]))
    }

    # comparisons: the all-type probe's out-of-fold scores (results/per_video.jsonl) and the pixel probe, same videos
    pv = {r["vid"]: r for r in map(json.loads, (RES / "per_video.jsonl").read_text().splitlines())}
    allt = np.array([pv[v]["refit_mean"] for v in np.array(vids)[S]])
    out["all_type_probe_on_solidity"] = {"oof": ci_auroc(ys, allt, gs), "pairwise": pair_ci(allt, ps, ys)}
    for name, other in (("solidity_only_minus_pixel_probe", px), ("solidity_only_minus_all_type_probe", allt)):
        lo, hi = boot(lambda i, o=other: auroc(ys[i], sol[i]) - auroc(ys[i], o[i]), gs)
        out[name] = {"diff": round(auroc(ys, sol) - auroc(ys, other), 4), "ci": [round(lo, 4), round(hi, 4)]}
    k = game[S] != "CameraSolidity"
    out["without_CameraSolidity"] = {
        "solidity_only_mean": ci_auroc(ys[k], sol[k], gs[k]),
        "pixel_probe": ci_auroc(ys[k], px[k], gs[k]),
        "solidity_only_pairwise": pair_ci(sol[k], ps[k], ys[k]),
    }

    sol_auc = out["solidity_only_mean"]["oof"]["auroc"]
    o3_auc = out["other_three_to_solidity"]["solidity"]["auroc"]
    tw_auc = out["ep6_through_wall_probe"]["solidity"]["auroc"]
    cam_auc = out["control_positive_camera"]["oof"]["auroc"]
    tdiff = out["temporal_minus_mean"]["diff"]
    out["predictions"] = {
        "S1_solidity_only_below_0.65": {"p": 0.60, "value": sol_auc, "hit": bool(sol_auc < 0.65)},
        "S2_camera_control_at_least_0.90": {"p": 0.85, "value": cam_auc, "hit": bool(cam_auc >= 0.90)},
        "S3_through_wall_probe_at_most_0.60": {"p": 0.75, "value": tw_auc, "hit": bool(tw_auc <= 0.60)},
        "S4_other_three_at_most_0.60": {"p": 0.80, "value": o3_auc, "hit": bool(o3_auc <= 0.60)},
        "S5_temporal_beats_mean_by_0.05": {"p": 0.30, "value": tdiff, "hit": bool(tdiff >= 0.05)},
    }
    (RES / "solidity_check.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
