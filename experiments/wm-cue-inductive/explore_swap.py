"""
Exploratory (not registered): wider counterfactual swaps than T5, on the cued-world test colours.
  A. collision rows where ball b is red (t >= 8): turn off b's bit only (T5's edit) vs all three bits at frame t;
     bounce fraction of ball b and its step MSE.
  B. "early red": ball b collides one frame later (in (t+1, t+2]), not before t+1, and is not red at t: turn it red
     at t. Size of the change in its predicted step, against the size of the bounce that will come one frame later.
  C. free rows (T5's edit): turn ball b red at a free-flight frame.
Writes results/explore_swap_s<seed>.json.
"""

import argparse

import numpy as np

import common as C

C.threads()
import cuemodel as cm
import worldmodel as wm

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=4101)
args = ap.parse_args()
dev = C.pick_device()
test = C.base_split("test")
P = test["positions"]
col = C.colours(test, "cued", C.SEEDS["colour_test"])
X = cm.inputs(P, col)
hit = C.ball_collides_next(test)
rng = np.random.default_rng(C.SEEDS["probe"] + args.seed)
DT = wm.DT


def at(model, Xe, e_idx, t, b):
    n = np.arange(len(t))
    return cm.predict(model, Xe, dev)[n, t].reshape(-1, 3, 2)[n, b]


def rows(mask, k=1000):
    e, t, b = np.nonzero(mask)
    t = t + 8
    s = rng.choice(len(e), min(k, len(e)), replace=False)
    return e[s], t[s], b[s]


coll = rows(hit[:, 8:63] & (col[:, 8:63] > 0))
early = rows(hit[:, 9:64] & ~hit[:, 8:63] & (col[:, 8:63] == 0))  # collides in (t+1, t+2], not in (t, t+1]
out = {"n_collision": len(coll[0]), "n_early": len(early[0])}
for m in ("cued", "clean"):
    model = cm.load(C.model_path(f"{m}_s{args.seed}"), dev)
    res = {}
    e, t, b = coll
    n = np.arange(len(e))
    cv, truth = 2 * P[e, t, b] - P[e, t - 1, b], P[e, t + 1, b]
    dv = truth - cv
    for name in ("intact", "off_ball", "off_all"):
        Xe = X[e].copy()
        if name == "off_ball":
            Xe[n, t, 6 + b] = 0
        elif name == "off_all":
            Xe[n, t, 6:] = 0
        p = at(model, Xe, e, t, b)
        res[f"A_{name}_bounce_fraction"] = float(((p - cv) * dv).sum() / (dv * dv).sum())
        res[f"A_{name}_ball_mse"] = float((((p - truth) / DT) ** 2).mean())
    res["A_other_ball_red_share"] = float(((col[e, t] > 0).sum(1) > 1).mean())
    e, t, b = early
    n = np.arange(len(e))
    Xe = X[e].copy()
    p0 = at(model, Xe, e, t, b)
    Xe[n, t, 6 + b] = 1
    p1 = at(model, Xe, e, t, b)
    move = np.linalg.norm(p1 - p0, axis=1) / DT
    coming = np.linalg.norm(P[e, t + 2, b] - (2 * P[e, t + 1, b] - P[e, t, b]), axis=1) / DT
    res["B_early_red_move_mean"] = float(move.mean())
    res["B_coming_bounce_size_mean"] = float(coming.mean())
    res["B_move_over_bounce"] = float(move.mean() / coming.mean())
    out[m] = res
    print(m, {k: round(v, 4) for k, v in res.items()}, flush=True)
C.save_json(f"explore_swap_s{args.seed}.json", out)
