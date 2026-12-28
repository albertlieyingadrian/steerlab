"""
Evaluate one trained arm: readability, steerability (registered and held-out), forecast error and extrapolation.

    .venv/bin/python experiments/wm-use-velocity/evaluate.py --world base --arm ic --seed 2610
    .venv/bin/python experiments/wm-use-velocity/evaluate.py --world base --arm ic --seed 2699 --tag _pilot --split val

Every measure uses probes FITTED AFTER TRAINING (Episode 1's ridge probes, 1,000 train episodes, scored on 500 test
episodes), never the arm's own aux head, so the ruler is the same for all three arms. The aux head's own direction is
reported separately and labelled exploratory.

Measures (sites: block outputs 0..3; SITE = block 1 is where the aux head and the training edit live):
  readability   velocity probe R^2 per block on the test split, and on the out-of-range split with the same probes
  steer_free    Episode 1's velocity edit: change velocity probe c by +-dv at frame t, expect the next position to move
                by k * (W delta) (k = DT, or s(gamma) with drag); gain = (O . E) / (E . E), 1000 free-flight test frames,
                against 100 norm-matched random directions; dv = 0.25 (registered) and 1.0 (4x the training edits)
  steer_coll    (elastic world) the same edits on 1000 frames with a collision next, scored against the event-driven
                simulator's counterfactual (rerun the step from the edited velocity); never trained on in any arm
  steer_ood     steer_free on the out-of-range split (faster balls, or stronger gravity)
  interchange   (elastic world) Episode 1's donor swap tau for ball 0's x-velocity, with random nulls
  forecast      one-step error per frame kind and rollout error, on test and out-of-range splits; with gravity, the
                behavioural g fitted from the model's own predictions (Episode 1's experiment B measure)
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

import uvel as U  # first: puts Episode 1's folder and part18/ on sys.path

# isort: split
import inside as I
import physics as ph
import probing as pr
import worldmodel as wm

DT = wm.DT
N_BOOT = 1000


# --- probes -------------------------------------------------------------------------------------------------------


def velocity_probes(model, train, test, ood, device, n_train=1000, n_test=500, seed=U.C1.SEEDS["probe"]):
    """Episode 1's velocity ridge probe at every site (same episode sampling as inside.probes_for)."""
    rng = np.random.default_rng(seed)
    tr = np.sort(rng.choice(len(train["positions"]), n_train, replace=False))
    te = np.sort(rng.choice(len(test["positions"]), n_test, replace=False))
    od = np.sort(rng.choice(len(ood["positions"]), min(n_test, len(ood["positions"])), replace=False))

    def acts_and_v(data, eps):
        A = pr.rows(pr.capture(model, data["positions"][eps], device))
        v = data["velocities"][eps][:, 1:63].reshape(-1, 6)
        return A, v

    A_tr, v_tr = acts_and_v(train, tr)
    A_te, v_te = acts_and_v(test, te)
    A_od, v_od = acts_and_v(ood, od)
    groups = np.repeat(tr, 62)
    probes, r2_test, r2_ood = [], [], []
    for s in range(A_tr.shape[0]):
        p = pr.fit_ridge(A_tr[s], v_tr, groups)
        probes.append(p)
        r2_test.append(round(pr.r2(v_te, p.predict(A_te[s])), 4))
        r2_ood.append(round(pr.r2(v_od, p.predict(A_od[s])), 4))
    rms = [round(float(np.sqrt((A_te[s] ** 2).sum(1).mean())), 4) for s in range(A_te.shape[0])]
    return probes, {
        "sites": list(pr.SITES),
        "velocity_r2_test": r2_test,
        "velocity_r2_ood": r2_ood,
        "residual_norm_test": rms,  # mean |h| per site: edit sizes are only comparable relative to this
    }


def head_matrix(aux, v_sd):
    """The aux head as a raw read-out matrix [6, d]: reading (velocity units) = W h + b."""
    return (np.asarray(v_sd)[:, None] * aux.weight.detach().cpu().numpy()).astype(np.float64)


# --- steering -----------------------------------------------------------------------------------------------------


def _boot(num, den, rng):
    """Frame bootstrap of sum(num) / sum(den): 95% interval."""
    n = len(num)
    idx = rng.integers(0, n, (N_BOOT, n))
    g = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(g, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _band(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def steer(model, Ws, data, eps, frames, device, rng, *, dv, n_random, kfac=None, cf=None, blocks=None):
    """Velocity edits along read-out matrices Ws[layer] ([6, d] raw units) at frame t of each episode.

    Expected effect E per frame: kfac[e] * (W delta) (free flight), or, when cf is given, cf(layer, dV) -> [n, 6] the
    simulator's counterfactual change of the next position for velocity change dV ([6]).
    Returns per block: gain (pooled over the 12 single-coordinate edits), its frame-bootstrap interval, cosine of the
    mean effect with the mean expected effect, the random-direction null band and the z-score against the null."""
    pos = data["positions"][eps]
    n = len(eps)
    k = np.full(n, DT) if kfac is None else kfac[eps]
    clean = I._pred_at(model, 0, pos, frames, None, device)
    out = []
    for layer in blocks if blocks is not None else range(len(model.layers)):
        W = Ws[layer]
        num, den, cos, Es = np.zeros(n), np.zeros(n), [], {}
        for c in range(6):
            for sign in (1, -1):
                delta = sign * dv * W[c] / np.dot(W[c], W[c])
                dV = W @ delta
                E = cf(layer, dV) if cf is not None else k[:, None] * dV[None, :]
                Es[(c, sign)] = E
                O = I._pred_at(model, layer, pos, frames, np.tile(delta, (n, 1)), device) - clean
                num += (O * E).sum(1)
                den += (E * E).sum(1)
                om, em = O.mean(0), E.mean(0)
                cos.append(float(om @ em / (np.linalg.norm(om) * np.linalg.norm(em) + 1e-12)))
        gain = float(num.sum() / den.sum())
        norm = float(np.mean([dv / np.linalg.norm(W[c]) for c in range(6)]))
        nulls = []
        for u in pr.random_directions(n_random, W.shape[1], rng):
            O = I._pred_at(model, layer, pos, frames, np.tile(u * norm, (n, 1)), device) - clean
            c = int(rng.integers(6))
            sign = 1 if rng.random() < 0.5 else -1
            E = Es[(c, sign)]
            nulls.append(float((O * E).sum() / (E * E).sum()))
        nulls = np.array(nulls)
        out.append(
            {
                "block": int(layer),
                "gain": round(gain, 4),
                "gain_ci": _boot(num, den, rng),
                "cosine": round(float(np.mean(cos)), 4),
                "null_band": _band(nulls),
                "null_abs_max": round(float(np.abs(nulls).max()), 4),
                "null_sd": round(float(nulls.std()), 4),
                "z_vs_null": round(float((gain - nulls.mean()) / (nulls.std() + 1e-12)), 2),
                "edit_norm": round(norm, 4),
            }
        )
    return {"dv": dv, "frames": n, "random_directions": n_random, "blocks": out}


def collision_cf(data, eps, frames):
    """Event-driven counterfactuals for frames with a collision next (elastic world). Returns cf(layer, dV) and the
    largest error of the simulator's own rerun against the recorded next frame (a check of the ruler)."""
    P, V = data["positions"], data["velocities"]
    x0, v0 = P[eps, frames], V[eps, frames]  # [n, 3, 2]
    base = np.stack([ph.simulate(x0[i], v0[i], n_frames=2)["positions"][1] for i in range(len(eps))])
    rerun_err = float(np.abs(base - P[eps, frames + 1]).max())
    cache = {}

    def cf(layer, dV):
        key = (layer, tuple(np.round(dV, 12)))
        if key not in cache:
            dv = dV.reshape(3, 2)
            nxt = np.stack([ph.simulate(x0[i], v0[i] + dv, n_frames=2)["positions"][1] for i in range(len(eps))])
            cache[key] = (nxt - base).reshape(len(eps), 6)
        return cache[key]

    return cf, rerun_err


def straight_line_check(model, Ws, data, eps, frames, device, dv, layer, cf):
    """On collision frames: the model's gain against the straight-line rule (DT * dV) beside its gain against the
    simulator's bounce-aware counterfactual, and how far the two expected effects differ (norm share).

    Exploratory, added after reading the pilot: the gain on the bounce-specific part alone, E_sim - E_free (what the
    bounce changes about the counterfactual). 1 = the forecast carries the bounce's share of the change; 0 = it moves
    as if the ball flew straight; the same 12 edits, pooled."""
    pos = data["positions"][eps]
    n = len(eps)
    clean = I._pred_at(model, 0, pos, frames, None, device)
    W = Ws[layer]
    num, den, diff, tot, nb = 0.0, 0.0, 0.0, 0.0, 0.0
    for c in range(6):
        for sign in (1, -1):
            delta = sign * dv * W[c] / np.dot(W[c], W[c])
            dV = W @ delta
            E_free = np.tile(DT * dV, (n, 1))
            E_sim = cf(layer, dV)
            O = I._pred_at(model, layer, pos, frames, np.tile(delta, (n, 1)), device) - clean
            num += float((O * E_free).sum())
            den += float((E_free * E_free).sum())
            diff += float(((E_sim - E_free) ** 2).sum())
            tot += float((E_sim**2).sum())
            nb += float((O * (E_sim - E_free)).sum())
    return {
        "gain_vs_straight_line": round(num / den, 4),
        "sim_differs_share": round(float(np.sqrt(diff / tot)), 4),
        "gain_bounce_part_exploratory": round(nb / diff, 4),
    }


# --- forecasts -----------------------------------------------------------------------------------------------------


def one_step(model, data, device):
    kinds = wm.frame_kinds(data["collides_next"])
    err = wm.step_mse(wm.predict(model, data["positions"], device), data["positions"])
    cv = wm.step_mse(wm.constant_velocity(data["positions"]), data["positions"])
    out = {
        k: {"model": float(err[m].mean()), "constant_velocity": float(cv[m].mean()), "frames": int(m.sum())}
        for k, m in kinds.items()
    }
    out["all"] = {"model": float(err.mean()), "constant_velocity": float(cv.mean()), "frames": int(err.size)}
    return out


def rollout_error(model, data, device, given=16):
    roll = wm.rollout(model, data["positions"], given, device)
    err = np.linalg.norm(roll - data["positions"], axis=-1).mean(-1)  # [E, 64] mean ball distance
    return {f"h{h}": float(err[:, given - 1 + h].mean()) for h in (1, 8, 24, 47)}


def gravity_fit(model, data, device):
    """Behavioural g from the model's predictions (Episode 1's measure): mean fitted g, mean true g, and their ratio."""
    import exp_b as B

    pred = wm.predict(model, data["positions"], device)
    g_fit, _ = B.behavioural(pred, data)
    ok = np.isfinite(g_fit)
    gt = data["g"][ok]
    return {
        "g_true_mean": round(float(gt.mean()), 4),
        "g_model_mean": round(float(g_fit[ok].mean()), 4),
        "ratio": round(float(g_fit[ok].mean() / gt.mean()), 4),
        "r": round(float(np.corrcoef(gt, g_fit[ok])[0, 1]), 4),
        "episodes": int(ok.sum()),
    }


# --- one model ---------------------------------------------------------------------------------------------------------


def evaluate(world, arm, seed, tag, split_name, device, n_random, n_frames):
    t0 = time.monotonic()
    model, aux, saved = U.load_arm(U.model_path(world, arm, seed, tag), device)
    train = U.split(world, "train")
    test = U.split(world, split_name)
    ood = U.split(world, "ood" if world == "base" else "ood_g")
    rng = np.random.default_rng([U.C1.SEEDS["steer"], seed])
    res = {"world": world, "arm": arm, "seed": seed, "tag": tag, "split": split_name}

    # ruler check: the gain formula on known answers (O = E -> 1, O = -E -> -1)
    E = rng.normal(size=(50, 6))
    assert abs((E * E).sum() / (E * E).sum() - 1) < 1e-12 and abs((-E * E).sum() / (E * E).sum() + 1) < 1e-12

    res["forecast"] = {
        "test": one_step(model, test, device),
        "ood": one_step(model, ood, device),
        "rollout_test": rollout_error(model, test, device),
        "rollout_ood": rollout_error(model, ood, device),
    }
    if world == "const":
        res["forecast"]["ood_drag"] = one_step(model, U.split(world, "ood_drag"), device)
        res["gravity"] = {"test": gravity_fit(model, test, device), "ood_g": gravity_fit(model, ood, device)}

    probes, res["readability"] = velocity_probes(model, train, test, ood, device)
    Ws = {layer: I.velocity_matrix(probes[layer + 1]) for layer in range(len(model.layers))}
    kt, ko = U.cf_scale(world, test), U.cf_scale(world, ood)

    ef, ff = I.sample_frames(test, n_frames, rng, "free")
    res["steer_free"] = steer(model, Ws, test, ef, ff, device, rng, dv=0.25, n_random=n_random, kfac=kt)
    res["steer_free_dv1"] = steer(
        model, Ws, test, ef, ff, device, rng, dv=1.0, n_random=max(20, n_random // 3), kfac=kt
    )
    eo, fo = I.sample_frames(ood, n_frames, rng, "free")
    res["steer_ood"] = steer(model, Ws, ood, eo, fo, device, rng, dv=0.25, n_random=max(20, n_random // 3), kfac=ko)
    if aux is not None:
        Wh = {U.SITE: head_matrix(aux, saved["v_sd"])}
        res["steer_head_exploratory"] = steer(
            model, Wh, test, ef, ff, device, rng, dv=0.25, n_random=max(20, n_random // 3), kfac=kt, blocks=[U.SITE]
        )
    if world == "base":
        ec, fc = I.sample_frames(test, n_frames, rng, "collision")
        cf, rerun_err = collision_cf(test, ec, fc)
        assert rerun_err < 1e-6, f"simulator rerun disagrees with the recorded frame by {rerun_err}"
        res["steer_coll"] = steer(model, Ws, test, ec, fc, device, rng, dv=0.25, n_random=n_random, cf=cf)
        res["steer_coll"]["simulator_rerun_max_error"] = rerun_err
        res["steer_coll"]["straight_line_check"] = {
            str(b): straight_line_check(model, Ws, test, ec, fc, device, 0.25, b, cf) for b in range(len(model.layers))
        }
        pairs = pr.make_pairs(len(test["positions"]), 2000, rng)
        runner = pr.PairRunner(model, test, pairs, device)
        inter = []
        for layer in range(len(model.layers)):
            uv = (Ws[layer][0] / np.linalg.norm(Ws[layer][0])).astype(np.float32)
            tv = runner.taus(layer, uv)["velocity"]
            nv = [runner.taus(layer, r)["velocity"] for r in pr.random_directions(max(20, n_random // 3), len(uv), rng)]
            inter.append({"block": layer, "tau_velocity": round(tv, 4), "null_band": _band(nv)})
        res["interchange"] = {"pairs": 2000, "blocks": inter}
    res["seconds"] = round(time.monotonic() - t0, 1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=("base", "const"), required=True)
    ap.add_argument("--arm", choices=U.ARMS_ALL, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--split", default="test", help="test (registered) or val (pilot only)")
    ap.add_argument("--n-random", type=int, default=100)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    if args.device == "cpu":
        import torch

        torch.set_num_threads(int(os.environ.get("UVEL_THREADS", "2")))
    device = args.device or U.C1.pick_device()
    r = evaluate(args.world, args.arm, args.seed, args.tag, args.split, device, args.n_random, args.frames)
    U.save_json(f"eval_{args.world}_{args.arm}_s{args.seed}{args.tag}.json", r)
    rd = r["readability"]["velocity_r2_test"]
    print(f"{args.world} {args.arm} s{args.seed}{args.tag}: R² {rd}; ", end="")
    print(
        "free gains " + " ".join(f"b{b['block']} {b['gain']:+.3f} {b['null_band']}" for b in r["steer_free"]["blocks"])
    )
    if "steer_coll" in r:
        print("   collision gains " + " ".join(f"b{b['block']} {b['gain']:+.3f}" for b in r["steer_coll"]["blocks"]))
    print(
        f"   one-step all {r['forecast']['test']['all']['model']:.3e}  ood {r['forecast']['ood']['all']['model']:.3e} "
        f"({r['seconds']:.0f} s)"
    )
