"""
Local analysis for vjepa-physics-features (N1). Reads what `fetch` copied from the Modal volume into data/ (gitignored)
and writes small JSON results into results/ (committed).

    python analysis.py fetch [tag]       modal volume get: meta, activation summaries, W1/W2 results (tag: main|smoke)
    python analysis.py audit [tag]       confound audit + projection/depth check (PREREG "Audit")
    python analysis.py raw [tag]         raw 1,024-dim ridge probes per block, L and twin (and g if present)
    python analysis.py specs [tag]       W2 block choice, cells, spline, linear deltas, readout probe -> data/specs/*.npz
    python analysis.py w1 [tag]          W1 tables: physics blocks, categories, recon R², circle test, floors
    python analysis.py w2 [tag]          W2 effects, controls, hidden check
    python analysis.py predictions       score P1-P6 into results/predictions.json

Amendment 3 (mask-token rerun): N1_SUFFIX=_m0 makes `w2`, `dose` and `predictions` read the `*_m0` steering outputs
(predictor mask token 0, the trained one) and write `w2_main_m0.json`, `dose_main_m0.json`, `predictions_main_m0.json`.
The random-init twin was not rerun: its 10 mask tokens are all zero, so its token-1 file is reused and flagged.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RES = HERE / "results"
sys.path.insert(0, str(HERE))
APP = "vjepa-physics"
ENV = {**os.environ, "MODAL_PROFILE": "albertlieyingadrian"}
BLOCKS = [6, 12, 16, 20, 23]
TARGETS = [
    (+0.30, 0.0),
    (-0.30, 0.0),
    (0.0, +45.0),
    (0.0, -45.0),
    (+0.30, +45.0),
    (+0.30, -45.0),
    (-0.30, +45.0),
    (-0.30, -45.0),
]
SPEED_T, DIR_T = [0, 1, 4, 5, 6, 7], [2, 3, 4, 5, 6, 7]
SUF = os.environ.get("N1_SUFFIX", "")
PHYSICS = ["vx", "vy", "vz", "speed", "direction", "depth", "hidden"]
SHORTCUT = ["row", "col", "area", "area_change", "pix_speed", "pix_direction", "colour", "texture", "shape", "bright"]


def save(name, obj):
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")
    print("wrote", RES / name)


def vget(remote, local):
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["modal", "volume", "get", "--force", APP, remote, str(local)], capture_output=True, text=True, env=ENV
    )
    if r.returncode:
        print("  (missing)", remote)
    return r.returncode == 0


def vls(remote):
    r = subprocess.run(["modal", "volume", "ls", APP, remote], capture_output=True, text=True, env=ENV)
    return [x.split("/")[-1] for x in r.stdout.split()]


def meta(tag, fam):
    p = DATA / "meta" / f"{tag}_{fam}.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def boot_mean(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [float("nan")] * 3 + [0]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, x.size)).mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int(x.size)]


# --- fetch -----------------------------------------------------------------------------------------------------------


def fetch(tag="main"):
    for fam in ("motion", "perm", "cf", "pcf"):
        vget(f"/n1/meta/{tag}_{fam}.jsonl", DATA / "meta" / f"{tag}_{fam}.jsonl")
    vget(f"/n1/meta/{tag}_steer_seeds.json", DATA / "meta" / f"{tag}_steer_seeds.json")
    vget("/n1/ledger.jsonl", DATA / "ledger.jsonl")
    for model in ["vitl", "vitl-random", "vitg"] if tag == "main" else ["smoke-vitl", "smoke-vitl-random"]:
        for name in vls(f"/n1/acts/{model}"):
            if name.startswith("summary_") and not (DATA / "acts" / model / name).exists():
                vget(f"/n1/acts/{model}/{name}", DATA / "acts" / model / name)
    for name in vls("/n1/results"):
        if name.endswith((".json", ".jsonl")):
            vget(f"/n1/results/{name}", DATA / "results" / name)
    for name in vls("/n1/specs"):
        if name.endswith(".npz") and not (DATA / "specs" / name).exists():
            vget(f"/n1/specs/{name}", DATA / "specs" / name)


def fetch_pooled(name):
    p = DATA / "results" / f"{name}_pooled.npz"
    if not p.exists():
        vget(f"/n1/results/{name}_pooled.npz", p)
    return np.load(p)["pooled"].astype(np.float32)


def summaries(model):
    files = sorted((DATA / "acts" / model).glob("summary_*.npz"))
    ids, tub, ctx, fut = [], [], [], []
    for f in files:
        z = np.load(f)
        ids += [str(i) for i in z["ids"]]
        tub.append(z["tub_mean"])
        ctx.append(z["ctx_mean"])
        fut.append(z["fut_mean"])
    blocks = [int(b) for b in np.load(files[0])["blocks"]]
    return (
        ids,
        blocks,
        np.concatenate(tub).astype(np.float32),
        np.concatenate(ctx).astype(np.float32),
        np.concatenate(fut).astype(np.float32),
    )


# --- audit -----------------------------------------------------------------------------------------------------------


def cramers_v(a, b):
    from scipy.stats import chi2_contingency

    tab = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(tab, (a, b), 1)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    chi2 = chi2_contingency(tab)[0]
    return float(math.sqrt(chi2 / tab.sum() / (min(tab.shape) - 1)))


def audit(tag="main"):
    from scipy.stats import spearmanr

    import physics_scenes as ps

    M = meta(tag, "motion")
    speed = np.array([r["params"]["speed"] for r in M])
    travel = np.array([r["pixel_travel"] for r in M])
    nb = np.array([not r["bounce"] for r in M])
    sb = np.array([r["params"]["s_bin"] for r in M])
    db = np.array([r["params"]["d_bin"] for r in M])
    col = np.array([ps.COLOUR_NAMES.index(r["params"]["colour"]) for r in M])
    tex = np.array([ps.TEXTURES.index(r["params"]["texture"]) for r in M])
    shp = np.array([ps.SHAPES.index(r["params"]["shape"]) for r in M])
    cv = {
        f"{n1}~{n2}": cramers_v(a, b)
        for n1, a in (("colour", col), ("texture", tex), ("shape", shp))
        for n2, b in (("speed_bin", sb), ("dir_bin", db))
    }
    rows = [row for r in M for row in r["rows"]]
    depth = np.array([r["params"]["depth0"] for r in M])
    out = {
        "n_motion": len(M),
        "n_perm": len(meta(tag, "perm")),
        "spearman_speed_pixel_travel_all": float(spearmanr(speed, travel).statistic),
        "spearman_speed_pixel_travel_nonbounce": float(spearmanr(speed[nb], travel[nb]).statistic),
        "spearman_speed_pixel_speed_tubelets": float(
            spearmanr([x["speed"] for x in rows], [x["pix_speed"] for x in rows]).statistic
        ),
        "spearman_speed_depth": float(spearmanr(speed, depth).statistic),
        "spearman_speed_travel_by_dir_bin": [
            float(spearmanr(speed[db == d], travel[db == d]).statistic) for d in range(16)
        ],
        "cramers_v": cv,
        "pixel_travel_range": [float(travel.min()), float(travel.max())],
        "splits": {s: int(sum(r["split"] == s for r in M)) for s in ("train", "dev", "test")},
        "perm_splits": {s: int(sum(r["split"] == s for r in meta(tag, "perm"))) for s in ("train", "dev", "test")},
        "steer_clips": len(json.loads((DATA / "meta" / f"{tag}_steer_seeds.json").read_text())),
    }
    out["pass_speed"] = abs(out["spearman_speed_pixel_travel_all"]) <= 0.10
    out["pass_cramers"] = max(cv.values()) <= 0.10
    # projection + depth check on 50 sphere clips' first frames, rendered locally with the same code
    errs, derr = [], []
    for r in M:
        if r["params"]["shape"] != "sphere" or r["bounce"]:
            continue
        p = ps.motion_params(r["seed"])
        c0 = ps.motion_trajectory(p)["centres"][0]
        obj = {
            "name": "obj",
            "shape": "sphere",
            "radius": p["radius"],
            "colour": ps.COLOURS[p["colour"]],
            "texture": p["texture"],
            "pos": c0,
        }
        mj = ps.build_mjcf(p["camera"], [obj], float(min(0.0, p["camera"].pos[2] - 0.5)), p["light"])
        _rgb, dep, seg, ids = ps.p19.render_frames(mj, [{"obj": c0}])
        rr, cc = np.nonzero(seg[0] == ids["obj"])
        u, v = p["camera"].project(c0)
        errs.append(float(math.hypot(cc.mean() - u, rr.mean() - v)))
        # the ray through the centre meets the sphere |C| - r from the camera; its planar depth is that times cos(angle
        # to the optical axis), i.e. depth(C) - r cos(angle)
        cos_a = p["camera"].depth(c0) / float(np.linalg.norm(np.asarray(c0) - np.asarray(p["camera"].pos)))
        derr.append(float(abs(dep[0][int(round(v)), int(round(u))] - (p["camera"].depth(c0) - p["radius"] * cos_a))))
        if len(errs) == 50:
            break
    out.update(
        projection_px_max=max(errs),
        projection_px_median=float(np.median(errs)),
        depth_err_m_max=max(derr),
        depth_err_m_median=float(np.median(derr)),
        projection_pass=max(errs) <= 1.5,
        depth_pass=max(derr) <= 0.02,
    )
    save(f"audit_{tag}.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "spearman_speed_travel_by_dir_bin"}, indent=1))


# --- labels and ridge ------------------------------------------------------------------------------------------------


def clip_table(tag):
    return {r["id"]: r for r in meta(tag, "motion") + meta(tag, "perm")}


def ridge_fit(Xtr, ytr, Xdv, ydv, alphas=np.logspace(-2, 5, 15)):
    """Standardised ridge, alpha by dev R² (mean over columns). Returns (W_raw (c, D), b (c,), alpha, dev R²)."""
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


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim == 1:
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean([r2(y[:, i], p[:, i]) for i in range(y.shape[1])]))


def row_labels(tag, ids):
    """Per (clip, tubelet) labels in the order of `ids` (8 rows per clip), the split and the clip per row."""
    T = clip_table(tag)
    L = {k: [] for k in PHYSICS + SHORTCUT}
    split, clip = [], []
    for cid in ids:
        rec = T[cid]
        for row in rec["rows"]:
            for k in (
                "vx",
                "vy",
                "vz",
                "speed",
                "depth",
                "hidden",
                "row",
                "col",
                "area",
                "area_change",
                "pix_speed",
                "bright",
            ):
                L[k].append(row[k])
            L["direction"].append([row["dir_cos"], row["dir_sin"]])
            L["pix_direction"].append([row["pix_dir_cos"], row["pix_dir_sin"]])
            L["colour"].append(np.eye(6)[row["colour"]])
            L["texture"].append(np.eye(4)[row["texture"]])
            L["shape"].append(np.eye(2)[row["shape"]])
            split.append(rec["split"])
            clip.append(cid)
    return {k: np.array(v, float) for k, v in L.items()}, np.array(split), np.array(clip)


def shortcut_matrix(L):
    return np.column_stack([L[k] for k in SHORTCUT])


# --- raw probes ------------------------------------------------------------------------------------------------------


def fit_label(X, y, tr, dv, clip):
    """ridge_fit with alpha chosen on dev. Amendment 2: vz is 0 on every dev row (dev holds no bounce clips), so its dev
    R² is undefined; then alpha is chosen on a held-out fifth of the train clips and the dev R² is reported as NaN."""
    if np.var(y[dv]) > 0:
        return ridge_fit(X[tr], y[tr], X[dv], y[dv])
    inner = np.array([int(c[1:]) % 5 == 0 for c in clip])
    a = ridge_fit(X[tr & ~inner], y[tr & ~inner], X[tr & inner], y[tr & inner])[2]
    W, bb, a, _ = ridge_fit(X[tr], y[tr], X[tr & inner], y[tr & inner], alphas=[a])
    return W, bb, a, float("nan")


def raw(tag="main"):
    out = {}
    models = ["vitl", "vitl-random", "vitg"] if tag == "main" else ["smoke-vitl", "smoke-vitl-random"]
    for model in models:
        if not (DATA / "acts" / model).exists():
            continue
        ids, blocks, tub, _ctx, _fut = summaries(model)
        L, split, clip = row_labels(tag, ids)
        X = tub.reshape(len(ids) * 8, len(blocks), -1)
        tr, dv, te = split == "train", split == "dev", split == "test"
        res = {}
        for bi, b in enumerate(blocks):
            res[str(b)] = {}
            for name, y in L.items():
                W, bb, a, rdev = fit_label(X[:, bi], y, tr, dv, clip)
                yy = y if y.ndim == 2 else y[:, None]
                res[str(b)][name] = {"dev": rdev, "test": r2(yy[te], X[te, bi] @ W.T + bb)}
            print(model, b, {k: round(v["test"], 3) for k, v in res[str(b)].items()}, flush=True)
        cues = shortcut_matrix(L)
        base = {}
        for name in PHYSICS:
            W, bb, a, rdev = fit_label(cues, L[name], tr, dv, clip)
            yy = L[name] if L[name].ndim == 2 else L[name][:, None]
            base[name] = r2(yy[te], cues[te] @ W.T + bb)
        out[model] = {"blocks": blocks, "probe": res, "shortcut_baseline": base}
        print(model, "shortcut-cue baseline", {k: round(v, 3) for k, v in base.items()})
    save(f"raw_probes_{tag}.json", out)


def depthcheck(tag="main"):
    """Exploratory, not registered: how much of 3D speed do the true depth and pixel speed explain, with the cues?"""
    ids, _blocks, _tub, _c, _f = summaries("vitl")
    L, split, clip = row_labels(tag, ids)
    tr, dv, te = split == "train", split == "dev", split == "test"
    d, ps = L["depth"][:, None], L["pix_speed"][:, None]

    def fit(X):
        W, b, _a, _r = fit_label(X, L["speed"], tr, dv, clip)
        return r2(L["speed"][te][:, None], X[te] @ W.T + b)

    out = {
        "true_depth": fit(d),
        "true_depth_pix_speed_product": fit(np.c_[d, ps, d * ps]),
        "cues_plus_true_depth": fit(np.c_[shortcut_matrix(L), d]),
        "cues_plus_true_depth_product": fit(np.c_[shortcut_matrix(L), d, d * ps]),
    }
    save(f"depthcheck_{tag}.json", out)
    print(out)


# --- W2 specs --------------------------------------------------------------------------------------------------------


def cell_velocity(sb, db, k=None):
    import physics_scenes as ps

    ds, dd = TARGETS[k] if k is not None else (0.0, 0.0)
    s = ps.SPEED_LO + ps.SPEED_BIN * (sb + 0.5) + ds
    th = math.radians(ps.DIR_BIN * (db + 0.5) + dd)
    return np.array([s * math.cos(th), s * math.sin(th)])


def build_spec(tag, model, block=None, name=None, seed=0):
    from scipy.interpolate import RBFInterpolator

    import physics_scenes as ps

    T = clip_table(tag)
    ids, blocks, _tub, ctx, fut = summaries(model)
    pos = {c: i for i, c in enumerate(ids)}
    motion = [c for c in ids if c.startswith("m")]
    vel = {c: np.array(T[c]["vel"]) for c in motion}
    ctx_v = {c: vel[c][:8, :2].mean(0) for c in motion}
    fut_v = {c: np.r_[vel[c][8:, :2].mean(0), np.linalg.norm(vel[c][8:], axis=1).mean()] for c in motion}
    tr = [c for c in motion if T[c]["split"] == "train"]
    dv = [c for c in motion if T[c]["split"] == "dev"]
    te = [c for c in motion if T[c]["split"] == "test"]

    def Xc(cs, bi):
        return ctx[[pos[c] for c in cs], bi]

    def V(cs, d):
        return np.array([d[c] for c in cs])

    choice = {}
    for bi, b in enumerate(blocks):
        choice[b] = ridge_fit(Xc(tr, bi), V(tr, ctx_v), Xc(dv, bi), V(dv, ctx_v))[3]
    if block is None:
        block = max(choice, key=choice.get)
    bi = blocks.index(block)
    W, bb, a, rdev = ridge_fit(Xc(tr, bi), V(tr, ctx_v), Xc(dv, bi), V(dv, ctx_v))
    lin_test = r2(V(te, ctx_v), Xc(te, bi) @ W.T + bb)
    Wpinv = W.T @ np.linalg.inv(W @ W.T)  # (D, 2)
    cells = {}
    for c in tr:
        if not T[c]["bounce"]:
            cells.setdefault((T[c]["params"]["s_bin"], T[c]["params"]["d_bin"]), []).append(c)
    keys = sorted(cells)
    coords = np.array([np.mean([ctx_v[c] for c in cells[k]], 0) for k in keys])
    means = np.array([Xc(cells[k], bi).mean(0) for k in keys])
    loo = {}
    for sm in (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        err = 0.0
        for i in range(len(keys)):
            mask = np.arange(len(keys)) != i
            f = RBFInterpolator(coords[mask], means[mask], kernel="thin_plate_spline", smoothing=sm)
            err += float(((f(coords[i : i + 1])[0] - means[i]) ** 2).sum())
        loo[sm] = err / len(keys)
    sm = min(loo, key=loo.get)
    spline = RBFInterpolator(coords, means, kernel="thin_plate_spline", smoothing=sm)

    def Fx(cs):
        return fut[[pos[c] for c in cs]]

    PW, Pb, pa, pdev = ridge_fit(Fx(tr), V(tr, fut_v), Fx(dv), V(dv, fut_v))
    probe_test = {n: r2(V(te, fut_v)[:, i], (Fx(te) @ PW.T + Pb)[:, i]) for i, n in enumerate(("vx", "vy", "speed"))}
    cent = np.zeros((ps.N_SPEED * ps.N_DIR, fut.shape[1]))
    fut_cells = {}
    for c in tr:
        if not T[c]["bounce"]:
            fut_cells.setdefault(ps.N_DIR * T[c]["params"]["s_bin"] + T[c]["params"]["d_bin"], []).append(c)
    for k, cs in fut_cells.items():
        cent[k] = Fx(cs).mean(0)
    cent[np.linalg.norm(cent, axis=1) == 0] = 1e-6
    seeds = json.loads((DATA / "meta" / f"{tag}_steer_seeds.json").read_text())
    sids = [f"m{s:04d}" for s in seeds]
    rng = np.random.default_rng(seed)
    man, lin, rnd, tcell = [], [], [], []
    for c in sids:
        sb, db = T[c]["params"]["s_bin"], T[c]["params"]["d_bin"]
        vs = cell_velocity(sb, db)
        m_k, l_k, cells_k = [], [], []
        for k in range(8):
            vt = cell_velocity(sb, db, k)
            dm = spline(vt[None])[0] - spline(vs[None])[0]
            dl = Wpinv @ (vt - vs)
            dl *= np.linalg.norm(dm) / np.linalg.norm(dl)
            m_k.append(dm)
            l_k.append(dl)
            cells_k.append(
                ps.N_DIR * ps.speed_bin(float(np.hypot(*vt))) + ps.dir_bin(math.degrees(math.atan2(vt[1], vt[0])))
            )
        norm = np.mean([np.linalg.norm(x) for x in m_k])
        r = rng.standard_normal((20, fut.shape[1]))
        r *= norm / np.linalg.norm(r, axis=1, keepdims=True)
        man.append(m_k)
        lin.append(l_k)
        rnd.append(r)
        tcell.append(cells_k)
    P = meta(tag, "perm")
    pids = [r["id"] for r in P if r["split"] == "test"]
    pdelta = []
    for c in pids:
        s = T[c]["params"]["speed"]
        sign = 1.0 if T[c]["params"]["left_to_right"] else -1.0
        pdelta.append(spline(np.array([[sign * (s + 0.30), 0.0]]))[0] - spline(np.array([[sign * s, 0.0]]))[0])
    name = name or f"spec_{tag}_{model}_b{block}"
    out = DATA / "specs" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    man = np.array(man, np.float32)
    np.savez(
        out,
        tag=model.replace("smoke-", ""),
        block=block,
        ids=np.array(sids),
        manifold=man,
        linear=np.array(lin, np.float32),
        random=np.array(rnd, np.float32),
        probe_W=PW,
        probe_b=Pb,
        cell_centroids=cent,
        target_cells=np.array(tcell),
        perm_ids=np.array(pids),
        perm_delta=np.array(pdelta, np.float32),
    )
    info = {
        "model": model,
        "block": int(block),
        "block_choice_dev_r2": {str(k): v for k, v in choice.items()},
        "linear_vxvy_test_r2": lin_test,
        "spline_smoothing": sm,
        "spline_loo_mse": {str(k): v for k, v in loo.items()},
        "n_cells": len(keys),
        "clips_per_cell_median": float(np.median([len(cells[k]) for k in keys])),
        "readout_probe_test_r2": probe_test,
        "readout_alpha": float(pa),
        "n_steer": len(sids),
        "n_steer_test": int(sum(T[c]["split"] == "test" for c in sids)),
        "manifold_norm_mean": float(np.linalg.norm(man.reshape(-1, man.shape[-1]), axis=1).mean()),
        "ctx_feature_norm_mean": float(np.linalg.norm(Xc(tr, bi), axis=1).mean()),
        "ctx_feature_between_clip_sd": float(np.linalg.norm(Xc(tr, bi).std(0))),
        "n_perm": len(pids),
    }
    save(f"{name}.json", info)
    subprocess.run(
        ["modal", "volume", "put", "--force", APP, str(out), f"/n1/specs/{name}.npz"],
        check=True,
        env=ENV,
        capture_output=True,
    )
    return name, info


def specs(tag="main"):
    pre = "smoke-" if tag == "smoke" else ""
    name, info = build_spec(tag, pre + "vitl")
    build_spec(tag, pre + "vitl-random", block=info["block"], name=name.replace("vitl", "vitl-random"))


# --- W2 analysis -----------------------------------------------------------------------------------------------------


def wrap_deg(x):
    return (np.asarray(x) + 180) % 360 - 180


def ang(read):
    return math.degrees(math.atan2(read[1], read[0]))


def w2_effects(path, spec_npz):
    recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    S = np.load(spec_npz, allow_pickle=True)
    tcell = {str(c): S["target_cells"][i] for i, c in enumerate(S["ids"])}
    per = {
        m: {"speed": [], "dir": [], "cross_dir": [], "cross_speed": [], "frac": [], "nn_hit": [], "nn_hit0": []}
        for m in ("manifold", "linear", "background")
    }
    rand_speed = np.zeros((len(recs), 20))
    rand_dir = np.zeros((len(recs), 20))
    noop = []
    for i, rec in enumerate(recs):
        noop.append(rec["noop_max"])
        base = next(r for r in rec["rows"] if r["cond"] == "base")["read"]
        for r in rec["rows"]:
            if r["cond"] == "random":
                rand_speed[i, r["k"]] = abs(r["read"][2] - base[2])
                rand_dir[i, r["k"]] = abs(wrap_deg(ang(r["read"]) - ang(base)))
        for m in per:
            rows = {r["k"]: r for r in rec["rows"] if r["cond"] == m}
            d_ang = {k: float(wrap_deg(ang(rows[k]["read"]) - ang(rows[k]["read0"]))) for k in range(8)}
            d_spd = {k: rows[k]["read"][2] - rows[k]["read0"][2] for k in range(8)}
            per[m]["speed"].append(np.mean([np.sign(TARGETS[k][0]) * d_spd[k] for k in SPEED_T]))
            per[m]["dir"].append(np.mean([np.sign(TARGETS[k][1]) * d_ang[k] for k in DIR_T]))
            per[m]["cross_dir"].append(np.mean([abs(d_ang[k]) for k in (0, 1)]))
            per[m]["cross_speed"].append(np.mean([abs(d_spd[k]) for k in (2, 3)]))
            per[m]["frac"].append(
                np.nanmean([rows[k]["frac"] if rows[k]["frac"] is not None else np.nan for k in range(8)])
            )
            per[m]["nn_hit"].append(np.mean([rows[k]["nn"] == tcell[rec["id"]][k] for k in range(8)]))
            per[m]["nn_hit0"].append(np.mean([rows[k]["nn0"] == tcell[rec["id"]][k] for k in range(8)]))
    out = {"n_clips": len(recs), "noop_max": float(max(noop)) if noop else None}
    for m in per:
        out[m] = {k: boot_mean(v) for k, v in per[m].items()}
    rs, rd = rand_speed.mean(0), rand_dir.mean(0)
    out["random"] = {
        "speed_abs_by_direction": rs.tolist(),
        "speed_abs_p95": float(np.percentile(rs, 95)),
        "speed_abs_mean": boot_mean(rand_speed.mean(1)),
        "dir_abs_by_direction": rd.tolist(),
        "dir_abs_p95": float(np.percentile(rd, 95)),
        "dir_abs_mean": boot_mean(rand_dir.mean(1)),
    }
    out["per_clip"] = {m: {k: [float(x) for x in v] for k, v in per[m].items()} for m in per}
    out["per_clip"]["random_speed_abs"] = rand_speed.mean(1).tolist()
    out["per_clip"]["random_dir_abs"] = rand_dir.mean(1).tolist()
    out["per_clip"]["ids"] = [r["id"] for r in recs]
    return out


def hidden_summary(path):
    H = json.loads(Path(path).read_text())
    shifts, true, rnd = [], [], []
    for c in H["clips"]:
        sign = 1.0 if c["left_to_right"] else -1.0
        for r in c["rows"]:
            cen = np.array(r["cen"])
            shifts.append(sign * (cen[1] - cen[0]))
            true.append(sign * r["true_shift_px"])
            rnd += [abs(cen[j] - cen[0]) for j in range(2, len(cen))]
    shifts, true = np.array(shifts), np.array(true)
    return {
        "probe_train_acc": H["probe_train_acc"],
        "n_clips": len(H["clips"]),
        "n_rows": int(len(shifts)),
        "pred_shift_px": boot_mean(shifts),
        "true_shift_px": boot_mean(true),
        "ratio_of_means": float(shifts.mean() / true.mean()) if len(true) and true.mean() else None,
        "random_abs_shift_px": boot_mean(rnd),
    }


def w2(tag="main"):
    out = {}
    pre = "smoke-" if tag == "smoke" else ""
    for model in ("vitl", "vitl-random"):
        spec = [
            s
            for s in sorted((DATA / "specs").glob(f"spec_{tag}_{pre}{model}_b*.npz"))
            if ("random" in s.name) == ("random" in model) and not s.name.endswith("_b16.npz")
        ]
        if not spec:
            continue
        name = spec[0].stem
        f = DATA / "results" / f"{name}{SUF}.jsonl"
        if SUF and not f.exists() and "random" in model:
            f = DATA / "results" / f"{name}.jsonl"  # twin: all-zero mask tokens, token 0 == token 1 (Amendment 3)
        if f.exists():
            out[model] = w2_effects(f, spec[0])
            out[model]["source"] = f.name
        if (DATA / "results" / f"{name}_hidden{SUF}.json").exists():
            out[model + "_hidden"] = hidden_summary(DATA / "results" / f"{name}_hidden{SUF}.json")
    b16 = DATA / "specs" / f"spec_{tag}_vitl_b16.npz"  # exploratory, not registered: push at block 16
    if tag == "main" and (DATA / "results" / f"{b16.stem}{SUF}.jsonl").exists():
        out["vitl_b16_exploratory"] = w2_effects(DATA / "results" / f"{b16.stem}{SUF}.jsonl", b16)
    save(f"w2_{tag}{SUF}.json", out)
    for m, v in out.items():
        if "hidden" in m:
            print(m, v)
            continue
        print(m, "n", v["n_clips"], "noop", v["noop_max"])
        for k in ("manifold", "linear", "background"):
            print(
                " ",
                k,
                {
                    q: [round(x, 4) for x in v[k][q][:3]]
                    for q in ("speed", "dir", "cross_dir", "cross_speed", "frac", "nn_hit", "nn_hit0")
                },
            )
        print("  random p95 speed", round(v["random"]["speed_abs_p95"], 4), "dir", round(v["random"]["dir_abs_p95"], 2))


def per_target(tag="main"):
    """Amendment 3 check: mean speed-readout change per target and push (signed), block 23 and 16, plus random."""
    out = {}
    for spec in (f"spec_{tag}_vitl_b23", f"spec_{tag}_vitl_b16"):
        f = DATA / "results" / f"{spec}{SUF}.jsonl"
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        d = {}
        for m in ("manifold", "linear", "background"):
            per = {k: [] for k in range(8)}
            for r in recs:
                for row in r["rows"]:
                    if row["cond"] == m:
                        per[row["k"]].append(row["read"][2] - row["read0"][2])
            d[m] = {f"{TARGETS[k][0]:+.2f} m/s, {TARGETS[k][1]:+.0f} deg": float(np.mean(v)) for k, v in per.items()}
        rs = []
        for r in recs:
            b0 = next(x for x in r["rows"] if x["cond"] == "base")["read"][2]
            rs += [row["read"][2] - b0 for row in r["rows"] if row["cond"] == "random"]
        d["random"] = {"signed_mean": float(np.mean(rs)), "abs_mean": float(np.mean(np.abs(rs)))}
        out[spec] = d | {"n_clips": len(recs)}
    save(f"w2_per_target_{tag}{SUF}.json", out)


def dose(tag="main"):
    """Exploratory, not registered: the same pushes on the first 50 steering clips, multiplied by 4, 16 and 64."""
    spec = DATA / "specs" / f"spec_{tag}_vitl_b23.npz"
    base = json.loads((RES / f"w2_{tag}{SUF}.json").read_text())["vitl"]
    ids50 = base["per_clip"]["ids"][:50]
    out = {"1": {m: boot_mean(base["per_clip"][m]["speed"][:50]) for m in ("manifold", "linear", "background")}}
    out["1"]["random_abs"] = boot_mean(base["per_clip"]["random_speed_abs"][:50])
    out["1"]["manifold_frac"] = boot_mean(base["per_clip"]["manifold"]["frac"][:50])
    out["1"]["manifold_dir"] = boot_mean(base["per_clip"]["manifold"]["dir"][:50])
    out["1"]["linear_dir"] = boot_mean(base["per_clip"]["linear"]["dir"][:50])
    for x in ("4", "16", "64"):
        vget(f"/n1/results/{spec.stem}_x{x}{SUF}.jsonl", DATA / "results" / f"{spec.stem}_x{x}{SUF}.jsonl")
        f = DATA / "results" / f"{spec.stem}_x{x}{SUF}.jsonl"
        if not f.exists():
            continue
        E = w2_effects(f, spec)
        assert E["per_clip"]["ids"] == ids50[: len(E["per_clip"]["ids"])]
        out[x] = {m: E[m]["speed"] for m in ("manifold", "linear", "background")}
        out[x]["random_abs"] = E["random"]["speed_abs_mean"]
        out[x]["random_abs_p95"] = E["random"]["speed_abs_p95"]
        out[x]["manifold_frac"] = E["manifold"]["frac"]
        out[x]["manifold_dir"] = E["manifold"]["dir"]
        out[x]["linear_dir"] = E["linear"]["dir"]
        out[x]["manifold_cross_dir"] = E["manifold"]["cross_dir"]
        out[x]["linear_cross_dir"] = E["linear"]["cross_dir"]
    save(f"dose_{tag}{SUF}.json", out)
    for x, v in out.items():
        print("x" + x, {k: [round(a, 4) for a in val[:3]] for k, val in v.items() if isinstance(val, list)})


# --- W1 analysis -----------------------------------------------------------------------------------------------------


def w1(tag="main"):
    pre = "smoke-" if tag == "smoke" else ""
    out = {"dicts": {}}
    for f in sorted((DATA / "results").glob("w1_*.json")):
        T = json.loads(f.read_text())
        if (tag == "smoke") != T["tag"].startswith("smoke"):
            continue
        act = np.array(T["active"])
        cats = np.array(T["category"])[act]
        phys = (np.array(T["phys_minus_short"]) >= 0.10) & act
        out["dicts"][f.stem] = {
            "tag": T["tag"],
            "block": T["block"],
            "kind": T["kind"],
            "seed": T["seed"],
            "recon_r2_dev": T["recon_r2_dev"],
            "recon_r2_dev_obj": T["recon_r2_dev_obj"],
            "n_units": len(act),
            "n_active": T["n_active"],
            "n_physics": T["n_physics"],
            "n_physics_ci": T["n_physics_ci"],
            "physics_share": T["n_physics"] / max(T["n_active"], 1),
            "category_counts": {c: int((cats == c).sum()) for c in sorted(set(cats))},
            "appearance_or_position_share": float(np.isin(cats, ["appearance", "position"]).mean()) if len(cats) else 0,
            "physics_units_best_label": {
                lab: int(sum(np.array(T["best_physics"])[phys] == lab))
                for lab in sorted(set(np.array(T["best_physics"])[phys]))
            },
            "shuffled_max_test_r2": T["shuffled_max_test_r2"],
            "best_test_r2": {
                n: float(np.max(np.array(T["test_r2"][n])[act])) if act.any() else None for n in T["labels"]
            },
        }
    for tagname in (pre + "vitl", pre + "vitl-random", pre + "vitg"):
        for kind in ("bsf8", "sae", "bsf4"):
            ks = [k for k, v in out["dicts"].items() if v["tag"] == tagname and v["kind"] == kind and v["seed"] == 0]
            if not ks:
                continue
            D = [out["dicts"][k] for k in ks]
            na, nphy = sum(d["n_active"] for d in D), sum(d["n_physics"] for d in D)
            cat = {}
            for d in D:
                for c, n in d["category_counts"].items():
                    cat[c] = cat.get(c, 0) + n
            out[f"pooled_{tagname}_{kind}"] = {
                "blocks": sorted(d["block"] for d in D),
                "n_active": na,
                "n_physics": nphy,
                "n_physics_ci": sum(d["n_physics_ci"] for d in D),
                "physics_share": nphy / max(na, 1),
                "categories": cat,
                "appearance_or_position_share": (cat.get("appearance", 0) + cat.get("position", 0)) / max(na, 1),
            }
    out["circle"] = circle_test(tag)
    save(f"w1_{tag}.json", out)
    for k, v in out["dicts"].items():
        print(
            k,
            "recon",
            round(v["recon_r2_dev"], 3),
            "active",
            v["n_active"],
            "phys",
            v["n_physics"],
            v["category_counts"],
        )
    print(json.dumps({k: v for k, v in out.items() if k.startswith("pooled")}, indent=1))
    print(json.dumps(out["circle"], indent=1))


def angle_err(theta, pred):
    return np.abs(wrap_deg(np.degrees(pred - theta)))


def circle_test(tag="main"):
    """PREREG W1 step 4 on BSF-8 (seed 0) across the 5 ViT-L blocks."""
    pre = "smoke-" if tag == "smoke" else ""
    cand = []
    for b in BLOCKS:
        f = DATA / "results" / f"w1_{pre}vitl_b{b}_bsf8_s0.json"
        if f.exists():
            T = json.loads(f.read_text())
            dev = np.where(T["active"], np.array(T["dev_r2"]["direction"]), -np.inf)
            u = int(np.argmax(dev))
            cand.append((float(dev[u]), b, u))
    if not cand:
        return None
    dev_best, b, u = max(cand)
    ids = [r["id"] for r in meta(tag, "motion")] + [r["id"] for r in meta(tag, "perm")]
    L, split, clip = row_labels(tag, ids)
    T = clip_table(tag)
    theta = np.arctan2(L["direction"][:, 1], L["direction"][:, 0])
    keep = np.array([c.startswith("m") and not T[c]["bounce"] for c in clip]) & (L["hidden"] == 0)
    tr, dv, te = (split == "train") & keep, (split == "dev") & keep, (split == "test") & keep
    Z = fetch_pooled(f"w1_{pre}vitl_b{b}_bsf8_s0")[:, u, :]
    mu = Z[tr].mean(0)
    sv = np.linalg.svd(Z[tr] - mu, full_matrices=False)
    pc = (Z - mu) @ sv[2][:2].T
    phi = np.arctan2(pc[:, 1], pc[:, 0])
    best = None
    for s in (1, -1):
        c = np.angle(np.mean(np.exp(1j * (theta[tr] - s * phi[tr]))))
        e = np.median(angle_err(theta[tr], s * phi[tr] + c))
        if best is None or e < best[0]:
            best = (e, s, c)
    _, s, c = best
    circ = angle_err(theta[te], s * phi[te] + c)

    def ridge_angle(F):
        Y = np.stack([np.cos(theta), np.sin(theta)], 1)
        W, bb, a, rdev = ridge_fit(F[tr], Y[tr], F[dv], Y[dv])
        p = F[te] @ W.T + bb
        return angle_err(theta[te], np.arctan2(p[:, 1], p[:, 0]))

    full_block = ridge_angle(Z)
    short = ridge_angle(shortcut_matrix(L))
    S = json.loads((DATA / "results" / f"w1_{pre}vitl_b{b}_sae_s0.json").read_text())
    order = np.argsort(-np.where(S["active"], np.array(S["dev_r2"]["direction"]), -np.inf))
    sp = fetch_pooled(f"w1_{pre}vitl_b{b}_sae_s0")[:, :, 0]
    sae1, sae8 = ridge_angle(sp[:, order[:1]]), ridge_angle(sp[:, order[:8]])
    sae_any = []
    for bb_ in BLOCKS:
        f = DATA / "results" / f"w1_{pre}vitl_b{bb_}_sae_s0.json"
        if f.exists():
            S2 = json.loads(f.read_text())
            d2 = np.where(S2["active"], np.array(S2["dev_r2"]["direction"]), -np.inf)
            sae_any.append((float(d2.max()), bb_, int(np.argmax(d2))))
    a_dev, a_b, a_u = max(sae_any)
    sae1_any = ridge_angle(fetch_pooled(f"w1_{pre}vitl_b{a_b}_sae_s0")[:, a_u : a_u + 1, 0])
    rng = np.random.default_rng(0)
    res = {
        "block": int(b),
        "unit": int(u),
        "dev_direction_r2": dev_best,
        "sign": int(s),
        "offset_deg": float(np.degrees(c)),
        "n_test_rows": int(te.sum()),
        "circle_median_deg": float(np.median(circ)),
        "circle_mean_deg": float(np.mean(circ)),
        "circle_median_ci": [
            float(x) for x in np.percentile([np.median(rng.choice(circ, circ.size)) for _ in range(1000)], [2.5, 97.5])
        ],
        "full_block_ridge_median_deg": float(np.median(full_block)),
        "shortcut_cues_median_deg": float(np.median(short)),
        "shortcut_cues_mean_deg": float(np.mean(short)),
        "sae_best1_same_layer_median_deg": float(np.median(sae1)),
        "sae_best8_same_layer_median_deg": float(np.median(sae8)),
        "sae_best1_any_layer": {"block": a_b, "unit": a_u, "dev_r2": a_dev, "median_deg": float(np.median(sae1_any))},
        "pc2_variance_share": float((sv[1][:2] ** 2).sum() / (sv[1] ** 2).sum()),
        "chance_median_deg": 90.0,
    }
    np.savez(DATA / "circle_points.npz", pc=pc[te], theta=theta[te])
    return res


# --- predictions -----------------------------------------------------------------------------------------------------


def predictions(tag="main"):
    W1 = json.loads((RES / f"w1_{tag}.json").read_text())
    W2 = json.loads((RES / f"w2_{tag}{SUF}.json").read_text())
    pre = "smoke-" if tag == "smoke" else ""
    pooled = W1[f"pooled_{pre}vitl_bsf8"]
    r2s = {
        v["block"]: v["recon_r2_dev"]
        for v in W1["dicts"].values()
        if v["tag"] == pre + "vitl" and v["kind"] == "bsf8" and v["seed"] == 0
    }
    c = W1["circle"]
    m, lin, rnd = W2["vitl"]["manifold"], W2["vitl"]["linear"], W2["vitl"]["random"]
    P = {
        "P1": {
            "physics_share": pooled["physics_share"],
            "appearance_or_position_share": pooled["appearance_or_position_share"],
            "held": pooled["physics_share"] >= 0.10 and pooled["appearance_or_position_share"] > 0.5,
        },
        "P2": {
            "circle_median_deg": c["circle_median_deg"],
            "sae_best1_median_deg": c["sae_best1_same_layer_median_deg"],
            "held": c["circle_median_deg"] <= 20 and c["circle_median_deg"] < c["sae_best1_same_layer_median_deg"],
        },
        "P3": {"recon_r2_dev": r2s, "held": all(0.55 <= v <= 0.80 for v in r2s.values())},
        "P4": {
            "manifold_speed": m["speed"],
            "linear_speed": lin["speed"],
            "random_p95": rnd["speed_abs_p95"],
            "ratio": m["speed"][0] / lin["speed"][0] if lin["speed"][0] else None,
            "held": bool(
                m["speed"][0] >= 3 * lin["speed"][0]
                and m["speed"][1] > rnd["speed_abs_p95"]
                and lin["speed"][1] > rnd["speed_abs_p95"]
            ),
        },
        "P5": {
            "linear_cross_dir": lin["cross_dir"],
            "manifold_cross_dir": m["cross_dir"],
            "held": lin["cross_dir"][0] >= 2 * m["cross_dir"][0],
        },
        "P6": {"manifold_frac": m["frac"], "held": m["frac"][0] <= 0.10},
    }
    save(f"predictions_{tag}{SUF}.json", P)
    print(json.dumps({k: v["held"] for k, v in P.items()}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    arg = sys.argv[2] if len(sys.argv) > 2 else "main"
    {
        "fetch": fetch,
        "audit": audit,
        "raw": raw,
        "specs": specs,
        "w1": w1,
        "w2": w2,
        "predictions": predictions,
        "dose": dose,
        "per_target": per_target,
        "depthcheck": depthcheck,
    }[cmd](arg)
