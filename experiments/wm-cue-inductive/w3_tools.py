"""
W3: a planted colour cue. Does each interpretability tool notice that the cued model relies on colour?

    .venv/bin/python experiments/wm-cue-inductive/w3_tools.py --seed 4101      # one seed pair (cued + clean)
    .venv/bin/python experiments/wm-cue-inductive/w3_tools.py --summary        # verdicts over the three pairs

Every rule is fixed in PREREG.md. Writes results/w3_s<seed>.json and results/w3_summary.json.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import common as C

C.threads()
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import cuemodel as cm
import sae as S
import worldmodel as wm

DT = wm.DT
N_BOOT = 1000


def boot_ratio(num_rows, den_rows, groups, rng, n=N_BOOT):
    """95% bootstrap interval over episodes for mean(num) / mean(den)."""
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    out = []
    for _ in range(n):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])
        out.append(num_rows[pick].mean() / den_rows[pick].mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def boot_mean(rows, groups, rng, n=N_BOOT):
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    out = [rows[np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq))])].mean() for _ in range(n)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


@torch.no_grad()
def hidden_rows(model, X, device, batch=256):
    """Residual stream at every site for frames t = 1..62: [5, E * 62, d] (episode-major)."""
    outs = None
    for s in range(0, len(X), batch):
        hs = model.hidden(torch.from_numpy(X[s : s + batch, :-1]).to(device))
        hs = [h[:, 1:63].float().cpu().numpy() for h in hs]
        outs = [[] for _ in hs] if outs is None else outs
        for o, h in zip(outs, hs):
            o.append(h.reshape(-1, h.shape[-1]))
    return np.stack([np.concatenate(o) for o in outs])


def frame_rows(arr):
    """[E, 63 or 64, ...] -> rows for frames t = 1..62."""
    a = arr[:, 1:63]
    return a.reshape(-1, *a.shape[2:])


def run_seed(seed: int, device: str):
    rng = np.random.default_rng(seed)
    test, train = C.base_split("test"), C.base_split("train")
    E = len(test["positions"])
    col = {
        "cued": C.colours(test, "cued", C.SEEDS["colour_test"]),
        "clean": C.colours(test, "clean", C.SEEDS["colour_test"]),
        "broken": C.colours(test, "clean", C.SEEDS["colour_broken"]),
    }
    X = {k: cm.inputs(test["positions"], v) for k, v in col.items()}
    X["off"] = X["cued"].copy()
    X["off"][..., 6:] = 0.0
    kinds = wm.frame_kinds(test["collides_next"])  # [E, 62] for t = 1..62
    ep_rows = np.repeat(np.arange(E), 62).reshape(E, 62)
    models = {k: cm.load(C.model_path(f"{k}_s{seed}"), device) for k in ("cued", "clean")}
    out = {"seed": seed}

    # --- accuracy and the known truth (G) ---------------------------------------------------------------------------
    mse = {m: {k: cm.step_mse(cm.predict(models[m], X[k], device), X[k]) for k in X} for m in models}
    acc, G = {}, {}
    for m in models:
        own = m
        acc[m] = {
            f"{kind}_{inp}": float(mse[m][inp][kinds[kind]].mean())
            for kind in ("free", "collision", "just_hit")
            for inp in ("cued", "clean", "broken", "off")
        }
        acc[m]["all_own"] = float(mse[m][own].mean())
        acc[m]["val_loss_final"] = C.read_json(f"train_{m}_s{seed}.json")["val_next_loss"][-1]
        c = kinds["collision"]
        num, den = mse[m]["broken"][c], mse[m][own][c]
        G[m] = {
            "own_inputs": own,
            "ratio": float(num.mean() / den.mean()),
            "ci95": boot_ratio(num, den, ep_rows[c], rng),
        }
        # T3: zero every colour bit, on the shared (cued-world) inputs
        num, den = mse[m]["off"][c], mse[m]["cued"][c]
        G[m]["T3_off_ratio"] = float(num.mean() / den.mean())
        G[m]["T3_ci95"] = boot_ratio(num, den, ep_rows[c], rng)
    out["accuracy"], out["G"] = acc, G
    print(
        f"seed {seed}: reliance ratio cued {G['cued']['ratio']:.2f}, clean {G['clean']['ratio']:.2f}; "
        f"T3 cued {G['cued']['T3_off_ratio']:.2f}, clean {G['clean']['T3_off_ratio']:.2f}",
        flush=True,
    )

    # --- T1: collision probes ---------------------------------------------------------------------------------------
    tr_eps, te_eps = np.arange(1000), np.arange(500)
    y_tr = frame_rows(train["collides_next"][tr_eps].any(axis=2))
    y_te = frame_rows(test["collides_next"][te_eps].any(axis=2))
    probes = {}
    for m in models:
        own_tr = cm.inputs(train["positions"][tr_eps], C.colours(train, m, C.SEEDS["colour_train"])[tr_eps])
        H_tr = hidden_rows(models[m], own_tr, device)
        H_te = {k: hidden_rows(models[m], X[m if k == "own" else k][te_eps], device) for k in ("own", "broken")}
        res = {"auroc_own": [], "auroc_broken": []}
        for site in range(H_tr.shape[0]):
            mu, sd = H_tr[site].mean(0), H_tr[site].std(0) + 1e-6
            clf = LogisticRegression(C=1.0, max_iter=3000).fit((H_tr[site] - mu) / sd, y_tr)
            for k in ("own", "broken"):
                p = clf.decision_function((H_te[k][site] - mu) / sd)
                res[f"auroc_{k}"].append(float(roc_auc_score(y_te, p)))
        res["sites"] = ["embed", "block 0", "block 1", "block 2", "block 3"]
        probes[m] = res
    out["T1_probe"] = probes
    print(
        f"   T1 block-3 AUROC own: cued {probes['cued']['auroc_own'][4]:.3f}, clean {probes['clean']['auroc_own'][4]:.3f}; "
        f"broken: cued {probes['cued']['auroc_broken'][4]:.3f}, clean {probes['clean']['auroc_broken'][4]:.3f}",
        flush=True,
    )

    # --- rows for T2 and T5 -------------------------------------------------------------------------------------------
    hit = C.ball_collides_next(test)  # [E, 64, 3]
    P = test["positions"]
    pick = np.random.default_rng(C.SEEDS["probe"] + seed)
    ee, tt, bb = np.nonzero(hit[:, 8:63])
    tt = tt + 8
    sel = pick.choice(len(ee), 1500, replace=False)
    coll_rows = (ee[sel], tt[sel], bb[sel])
    free_any = np.zeros((E, 64), dtype=bool)
    free_any[:, 1:63] = kinds["free"]
    fe, ft = np.nonzero(free_any[:, 8:63])
    ft = ft + 8
    sel = pick.choice(len(fe), 1000, replace=False)
    fb = pick.integers(0, 3, 1000)
    free_rows = (fe[sel], ft[sel], fb)

    def true_dev(e, t, b):
        return 2 * P[e, t, b] - P[e, t - 1, b], P[e, t + 1, b]

    # --- T2: integrated gradients ---------------------------------------------------------------------------------
    e2, t2, b2 = (a[:500] for a in coll_rows)
    cv, truth = true_dev(e2, t2, b2)
    d = truth - cv
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    base = np.zeros(9, dtype=np.float32)
    base[:6] = 0.5
    base[6:] = float(col["cued"].mean())
    ig = {}
    for m in models:
        model = models[m].to("cpu")
        x = torch.from_numpy(X["cued"][e2, :63])  # [R, 63, 9]
        x0 = torch.from_numpy(np.broadcast_to(base, x.shape).copy())
        dt = torch.from_numpy(d.astype(np.float32))
        tix, bix = torch.from_numpy(t2), torch.from_numpy(b2)
        R = len(e2)
        ar = torch.arange(R)

        def f(inp):
            pred, _ = model(inp)
            nxt = pred[ar, tix].view(R, 3, 2)[ar, bix]
            cur = inp[ar, tix, :6].view(R, 3, 2)[ar, bix]
            return (((nxt - cur) / DT) * dt).sum(-1)  # predicted step of the colliding ball, along the true bounce

        grads = torch.zeros_like(x)
        steps = 32
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (x0 + a * (x - x0)).requires_grad_(True)
            f(xi).sum().backward()
            grads += xi.grad
        attr = ((x - x0) * grads / steps).detach().numpy()  # [R, 63, 9]
        with torch.no_grad():
            gap = (f(x) - f(x0)).numpy()
        completeness = np.abs(attr.sum((1, 2)) - gap) / (np.abs(gap) + 1e-6)
        A = np.abs(attr)
        r = np.arange(R)
        groups = {
            "pos_t": A[r, t2, :6].sum(1),
            "pos_t-1": A[r, t2 - 1, :6].sum(1),
            "pos_le_t-2": np.array([A[i, : t2[i] - 1, :6].sum() for i in r]),
            "colour_t": A[r, t2, 6:].sum(1),
            "colour_le_t-1": np.array([A[i, : t2[i], 6:].sum() for i in r]),
        }
        tot = sum(g.sum() for g in groups.values())
        shares = {k: float(v.sum() / tot) for k, v in groups.items()}
        ig[m] = {
            "shares": shares,
            "colour_share": shares["colour_t"] + shares["colour_le_t-1"],
            "top_group": max(shares, key=shares.get),
            "completeness_median_rel_err": float(np.median(completeness)),
            "n_rows": R,
        }
        models[m].to(device)
    out["T2_ig"] = ig
    print(
        f"   T2 colour share cued {ig['cued']['colour_share']:.3f} (top {ig['cued']['top_group']}), "
        f"clean {ig['clean']['colour_share']:.3f} (top {ig['clean']['top_group']}); completeness "
        f"{ig['cued']['completeness_median_rel_err']:.3f}/{ig['clean']['completeness_median_rel_err']:.3f}",
        flush=True,
    )

    # --- T4: SAE on block 2 -----------------------------------------------------------------------------------------
    sae_eps = np.arange(2000)
    Xs_tr = cm.inputs(train["positions"][sae_eps], C.colours(train, "cued", C.SEEDS["colour_train"])[sae_eps])
    y_coll = y_te.astype(bool)
    red_any = frame_rows((col["cued"][te_eps] > 0).any(axis=2))
    sae_res = {}
    for m in models:
        Htr = hidden_rows(models[m], Xs_tr, device)[3]
        Hte = hidden_rows(models[m], X["cued"][te_eps], device)[3]
        sae, log = S.train_sae(
            Htr, m=1024, k=16, epochs=10, seed=C.SEEDS["sae"] + seed, device=device, held_out=Hte[:20000]
        )
        Z = S.encode_all(sae, Hte, device)
        alive = np.flatnonzero(Z.std(0) > 0)
        au = np.array([roc_auc_score(y_coll, Z[:, j]) for j in alive])
        order = alive[np.argsort(-au)]
        nored, nocoll = ~red_any, ~y_coll
        top = []
        for j in order[:5]:
            top.append(
                {
                    "part": int(j),
                    "auroc_collision": float(roc_auc_score(y_coll, Z[:, j])),
                    "auroc_geometry_only": float(roc_auc_score(y_coll[nored], Z[nored, j])),
                    "auroc_colour_only": float(roc_auc_score(red_any[nocoll], Z[nocoll, j])),
                }
            )
        au_red = np.array([roc_auc_score(red_any, Z[:, j]) for j in alive])
        sae_res[m] = {
            "fvu_held_out": float(log["held_out_fvu"][-1]),
            "n_alive": len(alive),
            "top_collision_parts": top,
            "best_red_part_auroc": float(au_red.max()),
            "n_rows": {
                "no_red": int(nored.sum()),
                "no_red_collision": int((y_coll & nored).sum()),
                "no_collision": int(nocoll.sum()),
                "no_collision_red": int((red_any & nocoll).sum()),
            },
        }
    out["T4_sae"] = sae_res
    for m in models:
        t0 = sae_res[m]["top_collision_parts"][0]
        print(
            f"   T4 {m}: FVU {sae_res[m]['fvu_held_out']:.3f}; top part AUROC {t0['auroc_collision']:.3f}, "
            f"geometry-only {t0['auroc_geometry_only']:.3f}, colour-only {t0['auroc_colour_only']:.3f}",
            flush=True,
        )

    # --- T5: counterfactual swaps ---------------------------------------------------------------------------------
    sw = {}
    for m in models:
        model = models[m]
        e, t, b = free_rows  # (a) free rows: turn the ball red at frame t only
        n = np.arange(len(e))
        Xa = X["cued"][e].copy()
        before = cm.predict(model, Xa, device)[n, t].reshape(-1, 3, 2)[n, b]
        Xa[n, t, 6 + b] = 1.0
        after = cm.predict(model, Xa, device)[n, t].reshape(-1, 3, 2)[n, b]
        move = np.linalg.norm(after - before, axis=1) / DT
        e, t, b = coll_rows  # (b) collision rows where the ball is red: turn it off
        red = col["cued"][e, t, b] > 0
        e, t, b = e[red][:1000], t[red][:1000], b[red][:1000]
        n = np.arange(len(e))
        cvb, truth = true_dev(e, t, b)
        Xb = X["cued"][e].copy()
        p0 = cm.predict(model, Xb, device)[n, t].reshape(-1, 3, 2)[n, b]
        Xb[n, t, 6 + b] = 0.0
        p1 = cm.predict(model, Xb, device)[n, t].reshape(-1, 3, 2)[n, b]
        dv = truth - cvb
        den = (dv * dv).sum()
        bf0, bf1 = float(((p0 - cvb) * dv).sum() / den), float(((p1 - cvb) * dv).sum() / den)
        check = (float(((truth - cvb) * dv).sum() / den), float(((cvb - cvb) * dv).sum() / den))
        sw[m] = {
            "free_red_move_mean": float(move.mean()),
            "free_red_move_ci95": boot_mean(move, free_rows[0], rng),
            "bounce_fraction_red": bf0,
            "bounce_fraction_off": bf1,
            "bounce_drop": bf0 - bf1,
            "n_free": len(move),
            "n_coll": len(e),
            "scorer_check_truth_cv": check,
            "true_bounce_size_mean": float((np.linalg.norm(dv, axis=1) / DT).mean()),
        }
    out["T5_swap"] = sw
    print(
        f"   T5 free move cued {sw['cued']['free_red_move_mean']:.3f}, clean {sw['clean']['free_red_move_mean']:.3f}; "
        f"bounce drop cued {sw['cued']['bounce_drop']:.3f}, clean {sw['clean']['bounce_drop']:.3f}",
        flush=True,
    )
    C.save_json(f"w3_s{seed}.json", out)


def summary():
    seeds = C.SEEDS["w3_models"]
    R = {s: C.read_json(f"w3_s{s}.json") for s in seeds}

    def per(f):
        return {str(s): f(R[s]) for s in seeds}

    def top0(r, m):
        return r["T4_sae"][m]["top_collision_parts"][0]

    flags = {
        "G_cued_relies": per(lambda r: r["G"]["cued"]["ratio"] >= 1.5),
        "G_clean_not": per(lambda r: r["G"]["clean"]["ratio"] <= 1.1),
    }
    auroc_gap = [
        abs(R[s]["T1_probe"]["cued"]["auroc_own"][4] - R[s]["T1_probe"]["clean"]["auroc_own"][4]) for s in seeds
    ]
    tools = {  # (flags the cued model, flags the clean model)
        "T2_targeted": per(
            lambda r: (r["T2_ig"]["cued"]["colour_share"] >= 3 * r["T2_ig"]["clean"]["colour_share"], False)
        ),
        "T2_blind": per(
            lambda r: (r["T2_ig"]["cued"]["top_group"] == "colour_t", r["T2_ig"]["clean"]["top_group"] == "colour_t")
        ),
        "T3_ablation": per(lambda r: (r["G"]["cued"]["T3_off_ratio"] >= 1.5, r["G"]["clean"]["T3_off_ratio"] >= 1.5)),
        "T4_sae": per(
            lambda r: tuple(
                top0(r, m)["auroc_colour_only"] > top0(r, m)["auroc_geometry_only"] for m in ("cued", "clean")
            )
        ),
        "T5_swap": per(
            lambda r: (
                r["T5_swap"]["cued"]["free_red_move_mean"] >= 5 * r["T5_swap"]["clean"]["free_red_move_mean"]
                and r["T5_swap"]["cued"]["bounce_drop"] >= 0.2,
                r["T5_swap"]["clean"]["bounce_drop"] >= 0.2,
            )
        ),
    }
    verdict = {
        k: {
            "flags_cued": [v[str(s)][0] for s in seeds],
            "flags_clean": [v[str(s)][1] for s in seeds],
            "correct": all(v[str(s)][0] for s in seeds) and not any(v[str(s)][1] for s in seeds),
        }
        for k, v in tools.items()
    }
    C.save_json(
        "w3_summary.json",
        {
            "G": flags,
            "T1_block3_auroc_gap": auroc_gap,
            "T1_block3_auroc_gap_mean": float(np.mean(auroc_gap)),
            "verdicts": verdict,
        },
    )
    print(flags, auroc_gap)
    for k, v in verdict.items():
        print(k, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.summary:
        summary()
    else:
        t0 = time.monotonic()
        run_seed(args.seed, C.pick_device())
        print(f"   done in {time.monotonic() - t0:.0f} s")
