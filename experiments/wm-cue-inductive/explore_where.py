"""
Exploratory (not registered): where in time does the cued model read colour? Rows: test frames t = 16..62.
Edits, each applied to the cued-world test colours, and the step MSE at frame t by frame kind:
  intact; off_t (all balls' bit at frame t only set to 0); off_hist (frames < t set to 0); off_t-1 (frame t-1 only);
  shuffle_hist (frames < t replaced by clean-style random draws).
Done one frame t at a time on 400 episodes; writes results/explore_where_s<seed>.json.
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
eps = np.arange(400)
col = C.colours(test, "cued", C.SEEDS["colour_test"])[eps]
rnd = C.colours(test, "clean", C.SEEDS["colour_broken"])[eps]
X0 = cm.inputs(test["positions"][eps], col)
kinds = wm.frame_kinds(test["collides_next"][eps])
out = {}
for m in ("cued", "clean"):
    model = cm.load(C.model_path(f"{m}_s{args.seed}"), dev)
    res = {
        k: {"collision": [], "just_hit": [], "free": []}
        for k in ("intact", "off_t", "off_hist", "off_t-1", "shuffle_hist")
    }
    for t in range(16, 63, 2):
        for k in res:
            X = X0.copy()
            if k == "off_t":
                X[:, t, 6:] = 0
            elif k == "off_hist":
                X[:, :t, 6:] = 0
            elif k == "off_t-1":
                X[:, t - 1, 6:] = 0
            elif k == "shuffle_hist":
                X[:, :t, 6:] = rnd[:, :t]
            err = cm.step_mse(cm.predict(model, X, dev), X)[:, t - 1]  # step_mse index t-1 is frame t
            for kind in res[k]:
                res[k][kind].append(err[kinds[kind][:, t - 1]])
    out[m] = {k: {kind: float(np.concatenate(v).mean()) for kind, v in d.items()} for k, d in res.items()}
    print(m, {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in out[m].items()}, flush=True)
C.save_json(f"explore_where_s{args.seed}.json", out)
