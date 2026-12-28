"""
Exploratory (not registered): is the Newtonian share beta = 0.30 a property of the model, or of the fit?
On the first 20 of the 100 random linear tasks, seed 2610, just-hit rows:
  1. synthetic references: the Newtonian oracle plus noise sized to the pretrained arm's median R² (0.926), the
     Newtonian oracle shrunk by 0.926, and the heuristic oracle plus the same noise;
  2. the frozen readout (ridge on the pretrained model's final-norm output, no fine-tuning);
  3. the fine-tune at other settings: lr 1e-4 x 150 steps (below the registered grid), 3e-4 x 500, 1e-3 x 150.
Writes results/explore_ib_s2610.json.
"""

import numpy as np

import common as C

C.threads()
from sklearn.linear_model import RidgeCV

import w5

SEED, N_TASKS = 2610, 20
su = w5.Setup()
W = w5.random_tasks(100, C.SEEDS["w5_tasks"])[:N_TASKS]
init = w5.base_model("pretrained", SEED)
Fev = w5.frozen_feats(init, su.Xeval)
rng = np.random.default_rng(0)
res = {
    k: []
    for k in (
        "noisy_N",
        "shrunk_N",
        "noisy_H",
        "frozen_readout",
        "ft_1e-4x150",
        "ft_3e-4x500",
        "ft_1e-3x150",
        "ft_3e-4x150",
    )
}
r2s = {k: [] for k in res}
for i, w in enumerate(W):
    tr = su.sample(16, i)
    p, y = w5.linear_task_eval(su, None, w, tr, 0, 0, 0)
    yN, yH = p["oracle_N"], p["oracle_H"]
    jh = su.jh
    sd = np.sqrt((1 - 0.926) * y.var())
    cand = {
        "noisy_N": yN + rng.normal(0, sd, len(y)),
        "shrunk_N": 0.926 * yN + (1 - 0.926) * yN.mean(),
        "noisy_H": yH + rng.normal(0, sd, len(y)),
    }
    Str = w5.states(su.train, tr)
    ytr = ((Str["N"] - su.mu) / su.sd) @ w
    cand["frozen_readout"] = (
        RidgeCV(alphas=np.logspace(-3, 3, 7)).fit(w5.frozen_feats(init, su.train["positions"][tr]), ytr).predict(Fev)
    )
    for lr, st in ((1e-4, 150), (3e-4, 500), (1e-3, 150), (3e-4, 150)):
        m, h = w5.finetune(init, su.train["positions"][tr], ytr[:, None], lr=lr, steps=st, seed=SEED * 1000 + i)
        cand[f"ft_{lr:.0e}x{st}".replace("e-0", "e-")] = w5.apply(m, h, su.Xeval)[:, 0]
    for k, v in cand.items():
        res[k].append(w5.beta(v[jh], yN[jh], yH[jh]))
        r2s[k].append(w5.r2(y, v))
out = {k: {"beta_median": float(np.median(v)), "r2_median": float(np.median(r2s[k]))} for k, v in res.items()}
out["n_tasks"] = N_TASKS
C.save_json("explore_ib_s2610.json", out)
for k, v in out.items():
    print(k, v)
