"""
W5: the inductive-bias probe (arXiv 2507.06952) on Episode 1's positions-only world model.

    .venv/bin/python experiments/wm-cue-inductive/w5.py recipe               # pick lr x steps per arm on dev tasks
    .venv/bin/python experiments/wm-cue-inductive/w5.py ib --seed 2610       # 100 random linear tasks of the state
    .venv/bin/python experiments/wm-cue-inductive/w5.py targets --seed 2610  # energy and force at n = 4, 16, 64
    .venv/bin/python experiments/wm-cue-inductive/w5.py checks               # scorer checks
    .venv/bin/python experiments/wm-cue-inductive/w5.py summary

Arms: pretrained (fine-tuned, fresh linear head), random-init (same architecture, untrained, same fine-tune),
frozen readout (ridge on the pretrained final norm), from-scratch large (2,000 episodes of the target; named targets),
oracles on the Newtonian state S_N = (x, v), the finite-difference heuristic S_H = (x, Δx/DT), and positions only.
Rules in PREREG.md.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import time

import numpy as np

import common as C

C.threads()
import torch
from scipy.spatial.distance import pdist
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.neural_network import MLPRegressor
from torch import nn

import probing as pr
import worldmodel as wm

DT = wm.DT
DEVICE = os.environ.get("W5_DEVICE") or C.pick_device()  # MPS was 2x faster than 4 CPU threads (4.8 s vs 10 s)
N_EVAL = 300
N_IB_ROWS = 2000
GRID = [(lr, st) for lr in (3e-4, 1e-3, 3e-3) for st in (150, 500)]


# --- states and targets -------------------------------------------------------------------------------------------


def rows(a):
    """[E, 64, ...] -> [E * 62, ...] for frames t = 1..62."""
    b = a[:, 1:63]
    return b.reshape(-1, *b.shape[2:])


def states(data, eps):
    P, V = data["positions"][eps], data["velocities"][eps]
    E = len(eps)
    x = P[:, 1:63].reshape(E * 62, 6)
    v = V[:, 1:63].reshape(E * 62, 6)
    fd = ((P[:, 1:63] - P[:, 0:62]) / DT).reshape(E * 62, 6)
    return {"N": np.hstack([x, v]), "H": np.hstack([x, fd]), "X": x}


def just_hit_rows(data, eps):
    return rows(pr.ball_just_hit(data)[eps])  # [R, 3]: ball b hit something between t - 1 and t


def target(data, eps, name):
    V = data["velocities"][eps]
    E = len(eps)
    if name == "energy":
        return 0.5 * (V[:, 1:63] ** 2).sum(-1).reshape(E * 62, 3)
    if name == "force":
        return (V[:, 2:64] - V[:, 1:63]).reshape(E * 62, 6)  # impulse per ball over the next frame (mass 1)
    raise ValueError(name)


# --- fine-tuning ------------------------------------------------------------------------------------------------------


def features(model, x):
    """Final-norm output for frames 0..62 of x [B, 64, 6] -> [B, 63, d]."""
    x = x[:, :-1]
    T = x.shape[1]
    h = model.embed((x - 0.5) / 0.3) + model.pos[:T]
    for block in model.layers:
        h = block(h)
    return model.ln_f(h)


def base_model(arm, seed):
    if arm == "pretrained":
        return wm.load_checkpoint(C.model_path(f"base_s{seed}"), DEVICE)
    return wm.build(C.CONFIG, seed=seed).to(DEVICE)  # random-init: untrained, same seed


def finetune(init, Xpos, Y, *, lr, steps, seed, batch=None):
    """Copy `init`, swap in a fresh linear head with Y.shape[-1] outputs, train everything with AdamW.
    Xpos [n, 64, 3, 2]; Y [n * 62, k] standardised. Full batch unless `batch` is set (cosine schedule)."""
    torch.manual_seed(seed)
    model = copy.deepcopy(init).train()
    head = nn.Linear(model.config["d_model"], Y.shape[-1]).to(DEVICE)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    X = wm.to_tensor(Xpos, DEVICE)
    T = torch.as_tensor(Y, dtype=torch.float32, device=DEVICE).view(len(Xpos), 62, -1)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randperm(len(X), generator=g)[:batch] if batch else slice(None)
        out = head(features(model, X[idx]))[:, 1:63]
        loss = ((out - T[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    model.eval()
    return model, head


@torch.no_grad()
def apply(model, head, Xpos, batch=256):
    out = []
    for s in range(0, len(Xpos), batch):
        out.append(head(features(model, wm.to_tensor(Xpos[s : s + batch], DEVICE)))[:, 1:63].cpu().numpy())
    o = np.concatenate(out)
    return o.reshape(-1, o.shape[-1]).astype(np.float64)


@torch.no_grad()
def frozen_feats(model, Xpos, batch=256):
    out = [
        features(model, wm.to_tensor(Xpos[s : s + batch], DEVICE))[:, 1:63].cpu().numpy()
        for s in range(0, len(Xpos), batch)
    ]
    o = np.concatenate(out)
    return o.reshape(-1, o.shape[-1]).astype(np.float64)


# --- metrics ----------------------------------------------------------------------------------------------------------


def r2(y, yh):
    y, yh = y.reshape(len(y), -1), yh.reshape(len(yh), -1)
    return float(np.mean(1 - ((y - yh) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)))


def pooled_r2(y, yh):
    return float(1 - ((y - yh) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def beta(yh, yN, yH):
    """Newtonian share: 1 = on the Newtonian oracle, 0 = on the heuristic one (projection, pooled)."""
    d = yN - yH
    return float(((yh - yH) * d).sum() / (d * d).sum())


def ib_curve(dist_arm, dist_oracle, n_bins=20):
    bins = np.linspace(dist_oracle.min(), dist_oracle.max(), n_bins + 1)
    a, o = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (dist_oracle > lo) & (dist_oracle <= hi)
        if m.sum():
            a.append(float(dist_arm[m].mean()))
            o.append(float(dist_oracle[m].mean()))
    a, o = np.array(a), np.array(o)
    return {"arm": a.tolist(), "oracle": o.tolist(), "ib_mae": float(np.mean(np.abs(a - o)) / dist_oracle.mean())}


# --- shared setup -----------------------------------------------------------------------------------------------------


class Setup:
    def __init__(self, eval_split="test"):
        self.train = C.base_split("train")
        self.eval = C.base_split(eval_split)
        self.eval_eps = np.arange(N_EVAL)
        self.Xeval = self.eval["positions"][self.eval_eps]
        self.Seval = states(self.eval, self.eval_eps)
        ref = states(self.train, np.arange(2000))["N"]
        self.mu, self.sd = ref.mean(0), ref.std(0)
        self.jh = just_hit_rows(self.eval, self.eval_eps).any(axis=1)
        rng = np.random.default_rng(C.SEEDS["w5_sample"])
        self.ib_rows = np.sort(rng.choice(len(self.jh), N_IB_ROWS, replace=False))
        self.ib_rows_jh = np.sort(rng.choice(np.flatnonzero(self.jh), N_IB_ROWS, replace=False))

    def sample(self, n, key):
        rng = np.random.default_rng([C.SEEDS["w5_sample"], n, key])
        return np.sort(rng.choice(len(self.train["positions"]), n, replace=False))


def random_tasks(n, seed):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(n, 12))
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def linear_task_eval(su, model_init, w, tr_eps, lr, steps, seed):
    """One random linear task: fine-tune on tr_eps; return (prediction, oracle predictions, truth) on the eval rows."""
    Str = states(su.train, tr_eps)
    ytr = ((Str["N"] - su.mu) / su.sd) @ w
    yev = ((su.Seval["N"] - su.mu) / su.sd) @ w
    preds = {}
    if model_init is not None:
        m, h = finetune(model_init, su.train["positions"][tr_eps], ytr[:, None], lr=lr, steps=steps, seed=seed)
        preds["model"] = apply(m, h, su.Xeval)[:, 0]
    for k in ("N", "H", "X"):
        preds[f"oracle_{k}"] = LinearRegression().fit(Str[k], ytr).predict(su.Seval[k])
    return preds, yev


# --- subcommands --------------------------------------------------------------------------------------------------------


def cmd_recipe():
    """Pick lr x steps per fine-tuned arm on 3 dev tasks (dev seed), scored on validation episodes."""
    su = Setup(eval_split="val")
    W = random_tasks(3, C.SEEDS["w5_dev"])
    lines = ["arm\tlr\tsteps\tdev_r2_mean\tdev_r2_justhit\tseconds"]
    best = {}
    for arm in ("pretrained", "random-init"):
        init = base_model(arm, 2610)
        scores = []
        for lr, steps in GRID:
            t0 = time.monotonic()
            r_all, r_jh = [], []
            for i, w in enumerate(W):
                tr = su.sample(16, 9000 + i)
                p, y = linear_task_eval(su, init, w, tr, lr, steps, seed=9000 + i)
                r_all.append(r2(y, p["model"]))
                r_jh.append(r2(y[su.jh], p["model"][su.jh]))
            sec = time.monotonic() - t0
            scores.append((np.mean(r_all), lr, steps))
            lines.append(f"{arm}\t{lr}\t{steps}\t{np.mean(r_all):.4f}\t{np.mean(r_jh):.4f}\t{sec:.1f}")
            print(lines[-1], flush=True)
        _, lr, steps = max(scores)
        best[arm] = {"lr": lr, "steps": steps}
    (C.RESULTS / "w5_recipe.tsv").write_text("\n".join(lines) + "\n")
    C.save_json("w5_recipe.json", best)
    print(best)


def cmd_ib(seed, n_tasks=100, n_train=16):
    su = Setup()
    recipe = C.read_json("w5_recipe.json")
    W = random_tasks(n_tasks, C.SEEDS["w5_tasks"])
    arms = {"pretrained": base_model("pretrained", seed), "random-init": base_model("random-init", seed)}
    per_task = {a: {"r2": [], "r2_justhit": [], "beta": []} for a in (*arms, "oracle_H", "oracle_X")}
    D = {k: 0.0 for k in (*arms, "oracle_N", "oracle_H", "oracle_X")}
    Djh = dict(D)
    t0 = time.monotonic()
    for i, w in enumerate(W):
        tr = su.sample(n_train, i)
        preds, y = None, None
        outs = {}
        for a, init in arms.items():
            p, y = linear_task_eval(su, init, w, tr, recipe[a]["lr"], recipe[a]["steps"], seed=seed * 1000 + i)
            outs[a] = p["model"]
            preds = p
        for k in ("N", "H", "X"):
            outs[f"oracle_{k}"] = preds[f"oracle_{k}"]
        yN, yH = outs["oracle_N"][su.jh], outs["oracle_H"][su.jh]
        for a in per_task:
            per_task[a]["r2"].append(r2(y, outs[a]))
            per_task[a]["r2_justhit"].append(r2(y[su.jh], outs[a][su.jh]))
            per_task[a]["beta"].append(beta(outs[a][su.jh], yN, yH))
        for a in D:
            D[a] = D[a] + pdist(outs[a][su.ib_rows, None])
            Djh[a] = Djh[a] + pdist(outs[a][su.ib_rows_jh, None])
        if (i + 1) % 10 == 0:
            print(
                f"   seed {seed}: {i + 1}/{n_tasks} tasks ({time.monotonic() - t0:.0f} s); median beta so far "
                f"pretrained {np.median(per_task['pretrained']['beta']):.3f}, "
                f"random-init {np.median(per_task['random-init']['beta']):.3f}",
                flush=True,
            )
    curves = {a: ib_curve(D[a] / n_tasks, D["oracle_N"] / n_tasks) for a in D}
    curves_jh = {a: ib_curve(Djh[a] / n_tasks, Djh["oracle_N"] / n_tasks) for a in Djh}
    summ = {
        a: {
            k: {
                "median": float(np.median(v)),
                "mean": float(np.mean(v)),
                "q25": float(np.percentile(v, 25)),
                "q75": float(np.percentile(v, 75)),
            }
            for k, v in per_task[a].items()
        }
        for a in per_task
    }
    C.save_json(
        f"w5_ib_s{seed}.json",
        {
            "seed": seed,
            "n_tasks": n_tasks,
            "n_train_episodes": n_train,
            "n_eval_episodes": N_EVAL,
            "n_justhit_rows": int(su.jh.sum()),
            "n_rows": len(su.jh),
            "recipe": recipe,
            "summary": summ,
            "per_task": per_task,
            "calibration": curves,
            "calibration_justhit": curves_jh,
            "seconds": time.monotonic() - t0,
        },
    )
    print({a: (round(summ[a]["beta"]["median"], 3), round(curves[a]["ib_mae"], 3)) for a in summ})


def mlp_oracle(Xtr, Ytr, Xev, seed):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    m = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=2000, random_state=seed, learning_rate_init=1e-3)
    return m.fit((Xtr - mu) / sd, Ytr).predict((Xev - mu) / sd).reshape(len(Xev), -1)


def metrics(name, y, yh, su, jh_ball, hit_next, tl_rows):
    m = {"r2_all": r2(y, yh)}
    if name == "energy":
        sel = jh_ball  # [R, 3] entries for balls that just hit
        m["r2_justhit"] = pooled_r2(y[sel], yh[sel])
        P = su.Xeval
        fd = ((P[:, 1:63] - P[:, 0:62]) / DT).reshape(-1, 3, 2)
        yH = 0.5 * (fd**2).sum(-1)
        m["beta_justhit"] = beta(yh[sel], y[sel], yH[sel])
        m["n_justhit_entries"] = int(sel.sum())
    else:
        Y, YH = y.reshape(-1, 3, 2), yh.reshape(-1, 3, 2)
        m["r2_collision"] = pooled_r2(Y[hit_next], YH[hit_next])
        m["n_collision_entries"] = int(hit_next.sum())
        r, i, j = tl_rows[:, 0], tl_rows[:, 1], tl_rows[:, 2]
        num = np.linalg.norm(YH[r, i] + YH[r, j], axis=1)
        den = np.linalg.norm(YH[r, i], axis=1) + np.linalg.norm(YH[r, j], axis=1) + 1e-12
        m["third_law_residual_median"] = float(np.median(num / den))
    return m


def cmd_targets(seed, ns=(4, 16, 64)):
    su = Setup()
    recipe = C.read_json("w5_recipe.json")
    arms = {"pretrained": base_model("pretrained", seed), "random-init": base_model("random-init", seed)}
    jh_ball = just_hit_rows(su.eval, su.eval_eps)  # [R, 3]
    hit_next = rows(C.ball_collides_next(su.eval)[su.eval_eps])  # [R, 3]
    # pure ball-ball rows for the third-law check: exactly one pair collides and neither ball touches a wall
    pad = np.zeros((N_EVAL, 1, 3), bool)
    pn = rows(np.concatenate([su.eval["pair_next"][su.eval_eps], pad], axis=1))
    wn = rows(np.concatenate([su.eval["wall_next"][su.eval_eps].any(axis=3), pad], axis=1))
    pairs = [(0, 1), (0, 2), (1, 2)]
    tl_rows = []
    for r in np.flatnonzero(pn.sum(1) == 1):
        i, j = pairs[int(np.argmax(pn[r]))]
        if not (wn[r, i] or wn[r, j]):
            tl_rows.append((r, i, j))
    tl_rows = np.array(tl_rows)
    out = {"seed": seed, "recipe": recipe, "n_third_law_rows": len(tl_rows)}
    frozen_init = arms["pretrained"]
    Fev = frozen_feats(frozen_init, su.Xeval)
    for name in ("energy", "force"):
        yev = target(su.eval, su.eval_eps, name)
        res = {}
        for n in ns:
            tr = su.sample(n, 500 + n)
            ytr = target(su.train, tr, name)
            mu, sd = ytr.mean(0), ytr.std(0) + 1e-9
            Str = states(su.train, tr)
            preds = {}
            for a, init in arms.items():
                m, h = finetune(
                    init,
                    su.train["positions"][tr],
                    (ytr - mu) / sd,
                    lr=recipe[a]["lr"],
                    steps=recipe[a]["steps"],
                    seed=seed * 10 + n,
                )
                preds[a] = apply(m, h, su.Xeval) * sd + mu
            preds["frozen-readout"] = (
                RidgeCV(alphas=np.logspace(-3, 3, 7))
                .fit(frozen_feats(frozen_init, su.train["positions"][tr]), ytr)
                .predict(Fev)
            )
            for k in ("N", "H"):
                preds[f"oracle_{k}"] = mlp_oracle(Str[k], ytr, su.Seval[k], seed)
            res[str(n)] = {a: metrics(name, yev, p, su, jh_ball, hit_next, tl_rows) for a, p in preds.items()}
            print(
                f"   seed {seed} {name} n={n}: "
                + ", ".join(
                    f"{a} {v['r2_all']:.3f}/{v.get('r2_justhit', v.get('r2_collision')):.3f}"
                    for a, v in res[str(n)].items()
                ),
                flush=True,
            )
        # from-scratch, large: 2,000 episodes of the target, minibatch 64 episodes, 640 steps
        tr = su.sample(2000, 777)
        ytr = target(su.train, tr, name)
        mu, sd = ytr.mean(0), ytr.std(0) + 1e-9
        t0 = time.monotonic()
        m, h = finetune(
            base_model("random-init", seed),
            su.train["positions"][tr],
            (ytr - mu) / sd,
            lr=1e-3,
            steps=640,
            seed=seed * 10 + 1,
            batch=64,
        )
        res["scratch_2000"] = {
            "from-scratch": metrics(name, yev, apply(m, h, su.Xeval) * sd + mu, su, jh_ball, hit_next, tl_rows),
            "seconds": time.monotonic() - t0,
        }
        res["truth_checks"] = metrics(name, yev, yev, su, jh_ball, hit_next, tl_rows)
        print(f"   seed {seed} {name} from-scratch 2000: {res['scratch_2000']['from-scratch']}", flush=True)
        out[name] = res
    C.save_json(f"w5_targets_s{seed}.json", out)


def cmd_checks():
    su = Setup()
    rng = np.random.default_rng(0)
    yN, yH = rng.normal(size=500), rng.normal(size=500)
    d = rng.normal(size=300)
    out = {
        "beta_on_N": beta(yN, yN, yH),
        "beta_on_H": beta(yH, yN, yH),
        "beta_on_midpoint": beta(0.5 * (yN + yH), yN, yH),
        "ib_mae_oracle_vs_itself": ib_curve(pdist(d[:, None]), pdist(d[:, None]))["ib_mae"],
        "n_eval_rows": len(su.jh),
        "share_justhit_rows": float(su.jh.mean()),
    }
    C.save_json("w5_checks.json", out)
    print(out)


def cmd_summary():
    seeds = C.SEEDS["w5_models"]
    ib = {s: C.read_json(f"w5_ib_s{s}.json") for s in seeds}
    tg = {s: C.read_json(f"w5_targets_s{s}.json") for s in seeds}
    out = {
        "beta_median": {
            a: [ib[s]["summary"][a]["beta"]["median"] for s in seeds]
            for a in ("pretrained", "random-init", "oracle_H", "oracle_X")
        },
        "ib_mae": {
            a: [ib[s]["calibration"][a]["ib_mae"] for s in seeds]
            for a in ("pretrained", "random-init", "oracle_N", "oracle_H", "oracle_X")
        },
        "ib_mae_justhit": {
            a: [ib[s]["calibration_justhit"][a]["ib_mae"] for s in seeds]
            for a in ("pretrained", "random-init", "oracle_N", "oracle_H", "oracle_X")
        },
        "r2_median": {a: [ib[s]["summary"][a]["r2"]["median"] for s in seeds] for a in ("pretrained", "random-init")},
        "energy_r2_n16": {
            a: [tg[s]["energy"]["16"][a]["r2_all"] for s in seeds] for a in ("pretrained", "random-init")
        },
        "force_r2_collision_n64": [tg[s]["force"]["64"]["pretrained"]["r2_collision"] for s in seeds],
        "force_third_law_n64": [tg[s]["force"]["64"]["pretrained"]["third_law_residual_median"] for s in seeds],
    }
    b = out["beta_median"]["pretrained"]
    out["predictions"] = {
        "W5-a_heuristic": bool(np.median(b) <= 0.5),
        "W5-b_pretraining_toward_newtonian": all(
            p < r for p, r in zip(out["ib_mae"]["pretrained"], out["ib_mae"]["random-init"])
        ),
        "W5-c_energy_cheap": all(p >= 0.9 for p in out["energy_r2_n16"]["pretrained"])
        and all(r <= 0.6 for r in out["energy_r2_n16"]["random-init"]),
        "W5-d_force_wrong": all(f < 0.5 for f in out["force_r2_collision_n64"]),
        "W5-e_third_law_broken": all(f > 0.3 for f in out["force_third_law_n64"]),
    }
    C.save_json("w5_summary.json", out)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("recipe", "ib", "targets", "checks", "summary"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tasks", type=int, default=100)
    args = ap.parse_args()
    if args.cmd == "recipe":
        cmd_recipe()
    elif args.cmd == "ib":
        cmd_ib(args.seed, n_tasks=args.tasks)
    elif args.cmd == "targets":
        cmd_targets(args.seed)
    elif args.cmd == "checks":
        cmd_checks()
    else:
        cmd_summary()
