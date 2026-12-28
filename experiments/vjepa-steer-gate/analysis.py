"""Local analysis for vjepa-steer-gate (G0). Reads what `fetch` copies from the Modal volume into data/ (gitignored) and
writes small JSON results into results/ (committed). Every rule here is the one in PREREG.md.

    python analysis.py args                 write data/encode_{vitl,twin}.json (clip lists for the encode calls)
    python analysis.py fetch acts <name>    copy /g0/acts/<name> into data/acts/<name>
    python analysis.py fit <name>           PCA, splines, probes, edit deltas, scorer checks S1 S2 S4 -> spec (uploaded)
    python analysis.py fetch results <name> copy /g0/results/<name> into data/results/<name>
    python analysis.py effects <name>       gains, gap closed, ratio to random, controls -> results/effects_<name>.json
    python analysis.py predictions          score G0a-G0d -> results/predictions.json
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modal_app import ARMS, DIR_ROT, LAYERS, SETS, SPD_T, conditions

DATA, RES = HERE / "data", HERE / "results"
VOLUME = "vjepa-physics"
ENV = {**os.environ, "MODAL_PROFILE": "albertlieyingadrian"}
MODAL = str(Path(sys.executable).parent / "modal")
PROBES = ["real-nbhd", "real-sal", "real-frame", "fc-nbhd", "fc-sal", "fc-frame"]
OUTS = ["cos", "sin", "vx", "vy", "speed"]
READOUTS = {"Rreal": (0, 0), "Rfc": (4, 0)}  # name -> (probe index, mask token); every other pair is exploratory
N_SPEED, N_DIR = 8, 16
TWOPI = 2 * math.pi


def save(name, obj):
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")
    print("wrote", RES / name)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), len(x)]


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


# --- clips and labels ---------------------------------------------------------------------------------------------


def clips():
    recs = {}
    for line in (DATA / "meta" / "main_motion.jsonl").read_text().splitlines():
        r = json.loads(line)
        v = np.array(r["vel"])
        cv, fv = v[:8, :2].mean(0), v[8:, :2].mean(0)
        recs[r["id"]] = {
            "seed": r["seed"],
            "split": r["split"],
            "bounce": r["bounce"],
            "s_bin": r["params"]["s_bin"],
            "d_bin": r["params"]["d_bin"],
            "ctx_dir": math.degrees(math.atan2(cv[1], cv[0])),
            "ctx_speed": float(np.linalg.norm(v[:8], axis=1).mean()),
            "fut_dir": math.degrees(math.atan2(fv[1], fv[0])),
            "fut_speed": float(np.linalg.norm(v[8:], axis=1).mean()),
            "fut_v": fv.tolist(),
        }
    return recs


def id_sets():
    C = clips()
    steer = [f"m{s:04d}" for s in json.loads((DATA / "meta" / "main_steer_seeds.json").read_text())]
    ss = set(steer)
    train = [c for c, r in C.items() if r["split"] == "train" and not r["bounce"]]
    check = [c for c, r in C.items() if r["split"] == "test" and not r["bounce"] and c not in ss]
    return C, train, check, steer


def make_args():
    _C, train, check, steer = id_sets()
    (DATA / "encode_vitl.json").write_text(
        json.dumps({"tag": "vitl", "out_name": "vitl", "ids": train + check + steer})
    )
    (DATA / "encode_twin.json").write_text(
        json.dumps({"tag": "vitl-random", "out_name": "vitl-random", "ids": train[::2] + steer[:100]})
    )
    print("vitl", len(train) + len(check) + len(steer), "twin", len(train[::2]) + 100)


def vget(remote, local):
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [MODAL, "volume", "get", "--force", VOLUME, remote, str(local)], capture_output=True, text=True, env=ENV
    )
    if r.returncode:
        print("  (missing)", remote, r.stderr[-200:])


def fetch(kind, name):
    dst = DATA / kind
    dst.mkdir(parents=True, exist_ok=True)
    vget(f"/g0/{kind}/{name}", dst)


def load_acts(name):
    out = {}
    for f in sorted((DATA / "acts" / name).glob("shard_*.npz")):
        z = np.load(f)
        for i, c in enumerate(z["ids"]):
            out[str(c)] = {k: z[k][i] for k in ("ctx", "real", "fc", "mse")}
    return out


# --- fitting ------------------------------------------------------------------------------------------------------


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim == 1:
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean([r2(y[:, i], p[:, i]) for i in range(y.shape[1])]))


def ridge_fit(Xtr, ytr, Xdv, ydv, alphas=np.logspace(-2, 5, 15)):
    """Standardised ridge (Episode 5's), alpha by held-out R². Returns (W_raw (c, D), b (c,), alpha, R²)."""
    ytr = ytr if ytr.ndim == 2 else ytr[:, None]
    ydv = ydv if ydv.ndim == 2 else ydv[:, None]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xdv - mu) / sd
    ym = ytr.mean(0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ (ytr - ym)
    best = None
    for a in alphas:
        w = Vt.T @ ((s / (s**2 + a))[:, None] * Uy)
        rr = r2(ydv, B @ w + ym)
        if best is None or rr > best[2]:
            best = (w, a, rr)
    W_raw = (best[0] / sd[:, None]).T
    return W_raw, ym - W_raw @ mu, best[1], best[2]


def fit_probe(X, Y, inner):
    """Alpha on the inner fifth (fit on the other four fifths), then refit on all fitting rows. Each output alone."""
    Ws, bs = [], []
    for j in range(Y.shape[1]):
        a = ridge_fit(X[~inner], Y[~inner, j], X[inner], Y[inner, j])[2]
        W, b, _a, _r = ridge_fit(X, Y[:, j], X[inner], Y[inner, j], alphas=[a])
        Ws.append(W[0])
        bs.append(b[0])
    return np.array(Ws), np.array(bs)


def fut_targets(C, ids):
    return np.array(
        [
            [
                math.cos(math.radians(C[c]["fut_dir"])),
                math.sin(math.radians(C[c]["fut_dir"])),
                *C[c]["fut_v"],
                C[c]["fut_speed"],
            ]
            for c in ids
        ]
    )


def read_angle(R):
    return np.degrees(np.arctan2(R[..., 1], R[..., 0]))


def periodic_spline(Z, ang_deg, bins):
    """Periodic cubic spline through the 16 direction-bin centroids; coordinate = circular mean angle of the bin."""
    t, P = [], []
    for b in range(N_DIR):
        m = bins == b
        a = np.radians(ang_deg[m])
        t.append(math.atan2(np.sin(a).mean(), np.cos(a).mean()) % TWOPI)
        P.append(Z[m].mean(0))
    o = np.argsort(t)
    t, P = np.array(t)[o], np.array(P)[o]
    cs = CubicSpline(np.r_[t, t[0] + TWOPI], np.vstack([P, P[:1]]), bc_type="periodic")
    t0 = t[0]
    return lambda deg: cs(t0 + (np.radians(np.asarray(deg)) - t0) % TWOPI)


def natural_spline(Z, speed, bins):
    """Natural cubic spline through the 8 speed-bin centroids; coordinate = mean speed of the bin."""
    t = np.array([speed[bins == b].mean() for b in range(N_SPEED)])
    P = np.array([Z[bins == b].mean(0) for b in range(N_SPEED)])
    o = np.argsort(t)
    return CubicSpline(t[o], P[o], bc_type="natural")


def spd_targets(s):
    return np.array([s + v if kind == "rel" else np.full_like(np.asarray(s, float), v) for kind, v in SPD_T])


def fit(name):
    C, train, check, steer = id_sets()
    A = load_acts(name)
    twin = "random" in name
    fit_ids = [c for c in train if c in A]
    steer_ids = [c for c in steer if c in A]
    check_ids = [c for c in check if c in A]
    inner = np.array([C[c]["seed"] % 5 == 0 for c in fit_ids])
    ctx = np.stack([A[c]["ctx"] for c in fit_ids]).astype(np.float64)  # (n, 4, 2, D)
    sctx = np.stack([A[c]["ctx"] for c in steer_ids]).astype(np.float64)
    ang = np.array([C[c]["ctx_dir"] for c in fit_ids])
    spd = np.array([C[c]["ctx_speed"] for c in fit_ids])
    dbin = np.array([C[c]["d_bin"] for c in fit_ids])
    sbin = np.array([C[c]["s_bin"] for c in fit_ids])
    s_ang = np.array([C[c]["ctx_dir"] for c in steer_ids])
    s_spd = np.array([C[c]["ctx_speed"] for c in steer_ids])
    n, D = len(steer_ids), ctx.shape[-1]
    deltas = np.zeros((n, len(LAYERS), 2, len(ARMS), D), np.float32)
    rnd_norm = np.zeros((n, len(LAYERS), 2, 2), np.float32)
    diag = {"n_fit": len(fit_ids), "n_steer": n, "n_check": len(check_ids), "cells": {}}
    for li, L in enumerate(LAYERS):
        for si, s in enumerate(SETS):
            X, Xs = ctx[:, li, si], sctx[:, li, si]
            mu = X.mean(0)
            _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
            comps = Vt[:64]
            Z, Zs = (X - mu) @ comps.T, (Xs - mu) @ comps.T
            cdir, cspd = periodic_spline(Z, ang, dbin), natural_spline(Z, spd, sbin)
            Wd, bd = fit_probe(X, np.c_[np.cos(np.radians(ang)), np.sin(np.radians(ang))], inner)
            Ws, bsp = fit_probe(X, spd[:, None], inner)
            Wd_p, Ws_p = Wd.T @ np.linalg.inv(Wd @ Wd.T), Ws.T @ np.linalg.inv(Ws @ Ws.T)
            for i in range(n):
                th = s_ang[i] + np.array(DIR_ROT)
                d_spl = (cdir(th) - Zs[i]) @ comps
                d_sh = (cdir(th) - cdir(s_ang[i])) @ comps
                yt = np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))]
                d_lin = (yt - (Wd @ Xs[i] + bd)) @ Wd_p.T
                d_lin *= (np.linalg.norm(d_spl, axis=1) / np.linalg.norm(d_lin, axis=1))[:, None]
                st = spd_targets(s_spd[i])
                e_spl = (cspd(st) - Zs[i]) @ comps
                e_sh = (cspd(st) - cspd(s_spd[i])) @ comps
                e_lin = (st[:, None] - (Ws @ Xs[i] + bsp)) @ Ws_p.T
                e_lin *= (np.linalg.norm(e_spl, axis=1) / np.linalg.norm(e_lin, axis=1))[:, None]
                deltas[i, li, si] = np.vstack([d_spl, d_sh, d_lin, e_spl, e_sh, e_lin])
                rnd_norm[i, li, si] = [np.linalg.norm(d_spl, axis=1).mean(), np.linalg.norm(e_spl, axis=1).mean()]
            Xc = np.stack([A[c]["ctx"][li, si] for c in check_ids]).astype(np.float64) if check_ids else None
            cell = {
                "pca64_var_frac": float((sv[:64] ** 2).sum() / (sv**2).sum()),
                "spline_dir_norm_mean": float(rnd_norm[:, li, si, 0].mean()),
                "spline_spd_norm_mean": float(rnd_norm[:, li, si, 1].mean()),
                "shift_dir_norm_mean": float(np.linalg.norm(deltas[:, li, si, 5:10], axis=-1).mean()),
                "shift_spd_norm_mean": float(np.linalg.norm(deltas[:, li, si, 19:23], axis=-1).mean()),
                "ctx_vector_norm_mean": float(np.linalg.norm(Xs, axis=1).mean()),
                "ctx_between_clip_sd": float(np.linalg.norm(X.std(0))),
            }
            if Xc is not None:
                ca = np.array([C[c]["ctx_dir"] for c in check_ids])
                cs_ = np.array([C[c]["ctx_speed"] for c in check_ids])
                cell["ctx_probe_dir_mae_check"] = float(np.abs(wrap(read_angle(Xc @ Wd.T + bd) - ca)).mean())
                cell["ctx_probe_speed_r2_check"] = r2(cs_, Xc @ Ws[0] + bsp[0])
            diag["cells"][f"L{L}_{s}"] = cell
            print(L, s, {k: round(v, 3) for k, v in cell.items()}, flush=True)
    Y = fut_targets(C, fit_ids)
    real = np.stack([A[c]["real"] for c in fit_ids]).astype(np.float64)  # (n, 3, D)
    fc = np.stack([A[c]["fc"] for c in fit_ids]).astype(np.float64)  # (n, 2, 3, D)
    probe_W = np.zeros((2, 6, 5, D), np.float32)
    probe_b = np.zeros((2, 6, 5), np.float32)
    for p in range(3):
        W, b = fit_probe(real[:, p], Y, inner)
        probe_W[:, p], probe_b[:, p] = W, b
        for m in range(2):
            W, b = fit_probe(fc[:, m, p], Y, inner)
            probe_W[m, 3 + p], probe_b[m, 3 + p] = W, b
    diag["scorer"] = scorer_checks(C, A, check_ids, steer_ids, probe_W, probe_b)
    spec = f"spec_{name}"
    out = DATA / "specs" / f"{spec}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        tag="vitl-random" if twin else "vitl",
        ids=np.array(steer_ids),
        deltas=deltas,
        rnd_norm=rnd_norm,
        probe_W=probe_W,
        probe_b=probe_b,
    )
    save(f"{spec}.json", diag)
    r = subprocess.run(
        [MODAL, "volume", "put", "--force", VOLUME, str(out), f"/g0/specs/{spec}.npz"],
        capture_output=True,
        text=True,
        env=ENV,
    )
    print("uploaded" if r.returncode == 0 else f"UPLOAD FAILED {r.stderr[-300:]}")


def scorer_checks(C, A, check_ids, steer_ids, W, b):
    """S1 (held-out real futures), S2 (unedited forecasts of the steering clips: floor and ceiling), S4 (MSE) and the
    G0d quantity, for every probe."""
    out = {}
    Yc = fut_targets(C, check_ids) if check_ids else None
    own = np.array([C[c]["fut_dir"] for c in steer_ids])
    ctx = np.array([C[c]["ctx_dir"] for c in steer_ids])
    so = np.array([C[c]["fut_speed"] for c in steer_ids])
    st = spd_targets(np.array([C[c]["ctx_speed"] for c in steer_ids]))  # (4, n)
    for p, pname in enumerate(PROBES):
        rec = {}
        if Yc is not None and p < 3:
            Xc = np.stack([A[c]["real"][p] for c in check_ids]).astype(np.float64)
            R = Xc @ W[0, p].T + b[0, p]
            rec["S1_dir_mae"] = float(np.abs(wrap(read_angle(R) - read_angle(Yc))).mean())
            rec["S1_r2"] = {o: r2(Yc[:, j], R[:, j]) for j, o in enumerate(OUTS)}
        for m in range(2):
            Xs = np.stack([A[c]["fc"][m, p % 3] for c in steer_ids]).astype(np.float64)
            R = Xs @ W[m, p].T + b[m, p]
            ra = read_angle(R)
            ceil = float(np.abs(wrap(ra - own)).mean())
            floor = float(np.mean([np.abs(wrap(ra - (ctx + r))).mean() for r in DIR_ROT]))
            s_ceil = float(np.abs(R[:, 4] - so).mean())
            s_floor = float(np.mean([np.abs(R[:, 4] - st[k]).mean() for k in range(4)]))
            rec[f"mask{m}"] = {
                "dir_ceiling_mae": ceil,
                "dir_floor_mae": floor,
                "dir_gap": floor - ceil,
                "spd_ceiling_mae": s_ceil,
                "spd_floor_mae": s_floor,
                "spd_gap": s_floor - s_ceil,
                "speed_r2": r2(so, R[:, 4]),
            }
        out[pname] = rec
    mse = np.stack([A[c]["mse"] for c in steer_ids])
    out["S4_forecast_mse"] = {
        "mask0": float(mse[:, 0].mean()),
        "mask1": float(mse[:, 1].mean()),
        "mask0_lower_share": float((mse[:, 0] < mse[:, 1]).mean()),
    }
    r1 = out["real-nbhd"]
    out["S1_pass_R1"] = bool(r1.get("S1_dir_mae", 99) <= 15 and r1.get("S1_r2", {}).get("speed", -1) >= 0.5)
    m0 = r1["mask0"]
    out["S2_pass_R1"] = bool(m0["dir_ceiling_mae"] <= 30 and m0["dir_gap"] >= 20 and m0["spd_gap"] >= 0.10)
    out["G0d_ceiling_mask1_minus_mask0"] = r1["mask1"]["dir_ceiling_mae"] - r1["mask0"]["dir_ceiling_mae"]
    keys = ("S1_pass_R1", "S2_pass_R1", "S4_forecast_mse", "G0d_ceiling_mask1_minus_mask0")
    print(json.dumps({k: out[k] for k in keys}, indent=1))
    for pname in PROBES:
        print(pname, json.dumps(out[pname], default=lambda x: round(float(x), 3)))
    return out


# --- effects ------------------------------------------------------------------------------------------------------


def cell_effects(C, ids, Rz, conds, p, m, n_random):
    """All metrics for one readout (probe p, mask token m). Rz: id -> per-clip result arrays."""
    I = {c: i for i, c in enumerate(conds)}
    base = np.stack([Rz[c]["base"][0, m, p] for c in ids]).astype(np.float64)  # (n, 5)
    rr = np.stack([Rz[c]["reads"][:, m, p] for c in ids]).astype(np.float64)  # (n, n_cond, 5)
    b_ang, b_spd = read_angle(base), base[:, 4]
    ctx_dir = np.array([C[c]["ctx_dir"] for c in ids])
    ctx_spd = np.array([C[c]["ctx_speed"] for c in ids])
    own_dir = np.array([C[c]["fut_dir"] for c in ids])
    own_spd = np.array([C[c]["fut_speed"] for c in ids])
    own_v = np.array([C[c]["fut_v"] for c in ids])
    th_t = ctx_dir[:, None] + np.array(DIR_ROT)[None]  # (n, 5)
    s_t = spd_targets(ctx_spd).T  # (n, 4)
    v_t = np.stack([ctx_spd[:, None] * np.cos(np.radians(th_t)), ctx_spd[:, None] * np.sin(np.radians(th_t))], -1)
    ceil_dir = np.abs(wrap(b_ang - own_dir))
    ceil_spd = np.abs(b_spd - own_spd)
    out = {
        "base": {
            "dir_ceiling_mae": boot(ceil_dir),
            "spd_ceiling_mae": boot(ceil_spd),
            "dir_floor_mae": boot(np.abs(wrap(b_ang[:, None] - th_t)).mean(1)),
            "spd_floor_mae": boot(np.abs(b_spd[:, None] - s_t).mean(1)),
        }
    }
    bidx = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))
    for li, L in enumerate(LAYERS):
        for s in SETS:
            res = {}
            for v in ("dir", "spd"):
                R = rr[:, [I[(li, s, v, "random", r)] for r in range(n_random)]]
                mv = np.abs(wrap(read_angle(R) - b_ang[:, None])) if v == "dir" else np.abs(R[..., 4] - b_spd[:, None])
                per_dir = mv.mean(0)
                res[f"random_{v}"] = {
                    "mean": float(per_dir.mean()),
                    "p95": float(np.percentile(per_dir, 95)),
                    "per_direction": per_dir.tolist(),
                    "per_clip_mean": boot(mv.mean(1)),
                }
            arms = [(v, a) for v in ("dir", "spd") for a in ("spline", "shift", "linear")]
            if s == "obj":
                arms += [("dir", "background"), ("spd", "background")]
            for v, a in arms:
                cols = [I[(li, s, v, a, k)] for k in range(5 if v == "dir" else 4)]
                R = rr[:, cols]  # (n, nk, 5)
                if v == "dir":
                    e0, e1 = np.abs(wrap(b_ang[:, None] - th_t)), np.abs(wrap(read_angle(R) - th_t))
                    cross, cc = np.abs(R[..., 4] - b_spd[:, None]), ceil_dir
                else:
                    e0, e1 = np.abs(b_spd[:, None] - s_t), np.abs(R[..., 4] - s_t)
                    cross, cc = np.abs(wrap(read_angle(R) - b_ang[:, None])), ceil_spd
                f0, f1 = e0.mean(1), e1.mean(1)

                def gap(ix, f0=f0, f1=f1, cc=cc):
                    return (f0[ix].mean() - f1[ix].mean()) / (f0[ix].mean() - cc[ix].mean())

                g_boot = np.array([gap(ix) for ix in bidx])
                rnd = res[f"random_{v}"]
                gm = boot(f0 - f1)
                ratio = gm[0] / rnd["mean"] if rnd["mean"] > 0 else None
                cell = {
                    "gain": gm,
                    "gap_closed": [
                        float(gap(np.arange(len(ids)))),
                        float(np.percentile(g_boot, 2.5)),
                        float(np.percentile(g_boot, 97.5)),
                    ],
                    "ratio_to_random": ratio,
                    "cross": boot(cross.mean(1)),
                    "per_target_gain": (e0 - e1).mean(0).tolist(),
                }
                for kk in (2, 3):
                    cell[f"beats_random_{kk}x"] = bool(ratio is not None and ratio >= kk and gm[1] > rnd["p95"])
                if v == "dir":  # per-component gap closed (vx right, vy away from the camera)
                    for j, comp in ((2, "vx"), (3, "vy")):
                        c0 = np.abs(base[:, None, j] - v_t[..., j - 2]).mean(1)
                        c1 = np.abs(R[..., j] - v_t[..., j - 2]).mean(1)
                        cceil = np.abs(base[:, j] - own_v[:, j - 2])
                        cell[f"gap_closed_{comp}"] = float((c0.mean() - c1.mean()) / (c0.mean() - cceil.mean()))
                if m == 0:
                    rec = np.stack([Rz[c]["rec"][cols] for c in ids])
                    if np.isfinite(rec).any():
                        cell["recovery"] = boot(np.nanmean(rec, 1))
                res[f"{v}_{a}"] = cell
            out[f"L{L}_{s}"] = res
    return out


def effects(name):
    C, _train, _check, steer = id_sets()
    n_random = 10 if "random" in name else 20
    conds = conditions(n_random)
    ids = [c for c in steer if (DATA / "results" / name / f"{c}.npz").exists()]
    Rz = {c: dict(np.load(DATA / "results" / name / f"{c}.npz")) for c in ids}
    out = {
        "n_clips": len(ids),
        "n_random": n_random,
        "controls": {
            "noop_maxdiff_by_layer": np.max([Rz[c]["noop_maxdiff"] for c in ids], 0).tolist(),
            "rerun_maxdiff_by_mask": np.max([Rz[c]["rerun_maxdiff"] for c in ids], 0).tolist(),
        },
    }
    for p, pname in enumerate(PROBES):
        for m in range(2):
            role = next((k for k, v in READOUTS.items() if v == (p, m)), "exploratory")
            out[f"{pname}_mask{m}"] = {"role": role, **cell_effects(C, ids, Rz, conds, p, m, n_random)}
    save(f"effects_{name}.json", out)
    summary(out)


def summary(E, readouts=("real-nbhd_mask0", "fc-sal_mask0", "real-nbhd_mask1")):
    print("controls", E["controls"])
    for r in readouts:
        print(f"\n== {r} ({E[r]['role']})  base: { ({k: round(v[0], 3) for k, v in E[r]['base'].items()}) }")
        for L in LAYERS:
            for s in SETS:
                c = E[r][f"L{L}_{s}"]
                line = [f"L{L:<2} {s:<5}"]
                for v in ("dir", "spd"):
                    rn = c[f"random_{v}"]
                    line.append(f"| {v} rnd {rn['mean']:.3g}/p95 {rn['p95']:.3g}")
                    for a in ("spline", "shift", "linear") + (("background",) if s == "obj" else ()):
                        x = c[f"{v}_{a}"]
                        flag = "**" if x["beats_random_3x"] else ("*" if x["beats_random_2x"] else "")
                        line.append(
                            f"{a[:3]} g{x['gain'][0]:.3g} gc{x['gap_closed'][0]:.2f} r{x['ratio_to_random']:.2g}{flag}"
                        )
                print(" ".join(line))


def predictions():
    E = json.loads((RES / "effects_vitl.json").read_text())
    S = json.loads((RES / "spec_vitl.json").read_text())["scorer"]
    primary = "real-nbhd_mask0" if S["S1_pass_R1"] and S["S2_pass_R1"] else "fc-sal_mask0"
    R = E[primary]
    g0a_cells = {s: R[f"L16_{s}"]["dir_spline"] for s in SETS}
    spd_cells = {
        f"L{L}_{s}_{a}": R[f"L{L}_{s}"][f"spd_{a}"]["ratio_to_random"]
        for L in LAYERS
        for s in SETS
        for a in ("spline", "shift", "linear")
    }
    best = max(SETS, key=lambda s: R[f"L16_{s}"]["dir_spline"]["gap_closed"][0])
    gs, gl = R[f"L16_{best}"]["dir_spline"]["gap_closed"][0], R[f"L16_{best}"]["dir_linear"]["gap_closed"][0]
    d = S["G0d_ceiling_mask1_minus_mask0"]
    out = {
        "primary_readout": primary,
        "G0a": {
            "hit": any(c["beats_random_3x"] for c in g0a_cells.values()),
            "P": 0.55,
            "cells": {
                s: {
                    "ratio": c["ratio_to_random"],
                    "gain": c["gain"],
                    "gap_closed": c["gap_closed"],
                    "random_p95": R[f"L16_{s}"]["random_dir"]["p95"],
                }
                for s, c in g0a_cells.items()
            },
        },
        "G0b": {
            "hit": all(v < 2 for v in spd_cells.values()),
            "P": 0.60,
            "max_ratio": max(spd_cells.values()),
            "ratios": spd_cells,
        },
        "G0c": {
            "hit": bool(gs > 0 and gs >= 2 * gl),
            "P": 0.50,
            "token_set": best,
            "spline_gap_closed": gs,
            "linear_gap_closed": gl,
        },
        "G0d": {"hit": bool(d >= 5), "P": 0.65, "ceiling_mask1_minus_mask0_deg": d},
    }
    for k in ("G0a", "G0b", "G0c", "G0d"):
        out[k]["brier"] = (out[k]["P"] - float(out[k]["hit"])) ** 2
    save("predictions.json", out)
    print(json.dumps({k: (v["hit"] if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "args":
        make_args()
    elif cmd == "fetch":
        fetch(sys.argv[2], sys.argv[3])
    elif cmd == "fit":
        fit(sys.argv[2])
    elif cmd == "effects":
        effects(sys.argv[2])
    elif cmd == "predictions":
        predictions()
