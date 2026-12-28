"""
Exploratory (not registered): the SAE test at the base project's granularity. The registered T4 used one frame-level label
("any collision next"); the base project found SAE parts per ball and per wall. Here: the same SAE recipe (block 2,
1,024 parts, k = 16, 10 epochs, cued-world inputs for both twins), then for each of 9 labels (ball b x {wall-x,
wall-y, ball-ball} next) the best part by AUROC, and its evidence split: geometry-only AUROC (rows where ball b is not
red) vs colour-only AUROC (rows where ball b has no collision coming: red vs not). Also the best per-ball red detector.
Writes results/explore_sae_s<seed>.json.
"""

import argparse

import numpy as np

import common as C

C.threads()
from sklearn.metrics import roc_auc_score

import cuemodel as cm
import sae as S
from w3_tools import frame_rows, hidden_rows

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=4101)
ap.add_argument("--part18", action="store_true", help="the base project's SAE recipe: 16,000 episodes, 40 epochs")
args = ap.parse_args()
dev = C.pick_device()
test, train = C.base_split("test"), C.base_split("train")
te = np.arange(500)
col_te = C.colours(test, "cued", C.SEEDS["colour_test"])
Xte = cm.inputs(test["positions"][te], col_te[te])
N_TR, EPOCHS = (16_000, 40) if args.part18 else (2_000, 10)
Xtr = cm.inputs(train["positions"][:N_TR], C.colours(train, "cued", C.SEEDS["colour_train"])[:N_TR])
red = frame_rows(col_te[te] > 0)  # [R, 3]
wall = frame_rows(test["wall_next"][te])  # [R, 3, 2]
pairs = [(0, 1), (0, 2), (1, 2)]
pn = frame_rows(test["pair_next"][te])  # [R, 3 pairs]
bb = np.stack([pn[:, [k for k, p in enumerate(pairs) if b in p]].any(1) for b in range(3)], 1)
labels = {}
for b in range(3):
    labels[f"ball{b}_wall-x"] = wall[:, b, 0]
    labels[f"ball{b}_wall-y"] = wall[:, b, 1]
    labels[f"ball{b}_ball-ball"] = bb[:, b]
hit_b = wall.any(2) | bb
out = {}
for m in ("cued", "clean"):
    model = cm.load(C.model_path(f"{m}_s{args.seed}"), dev)
    Htr, Hte = hidden_rows(model, Xtr, dev)[3], hidden_rows(model, Xte, dev)[3]
    sae, log = S.train_sae(
        Htr, m=1024, k=16, epochs=EPOCHS, seed=C.SEEDS["sae"] + args.seed, device=dev, held_out=Hte[:20000]
    )
    Z = S.encode_all(sae, Hte, dev)
    alive = np.flatnonzero(Z.std(0) > 0)
    res = {"fvu": float(log["held_out_fvu"][-1]), "labels": {}}
    n_colour = 0
    for name, y in labels.items():
        b = int(name[4])
        au = np.array([roc_auc_score(y, Z[:, j]) for j in alive])
        j = int(alive[np.argmax(au)])
        nored, nocoll = ~red[:, b], ~hit_b[:, b]
        geo = float(roc_auc_score(y[nored], Z[nored, j]))
        colr = float(roc_auc_score(red[nocoll, b], Z[nocoll, j]))
        n_colour += colr > geo
        res["labels"][name] = {
            "part": j,
            "auroc": float(au.max()),
            "geometry_only": geo,
            "colour_only": colr,
            "n_pos": int(y.sum()),
            "n_pos_not_red": int((y & nored).sum()),
            "n_red_no_collision": int((red[nocoll, b]).sum()),
        }
    res["n_labels_colour_driven"] = int(n_colour)
    res["best_red_detector_auroc"] = [float(max(roc_auc_score(red[:, b], Z[:, j]) for j in alive)) for b in range(3)]
    out[m] = res
    print(
        m,
        "FVU",
        round(res["fvu"], 3),
        "colour-driven",
        n_colour,
        "/ 9",
        {
            k: (round(v["auroc"], 3), round(v["geometry_only"], 3), round(v["colour_only"], 3))
            for k, v in res["labels"].items()
        },
        "red detectors",
        [round(x, 3) for x in res["best_red_detector_auroc"]],
        flush=True,
    )
out["recipe"] = {"train_episodes": N_TR, "epochs": EPOCHS}
C.save_json(f"explore_sae{'_p18' if args.part18 else ''}_s{args.seed}.json", out)
