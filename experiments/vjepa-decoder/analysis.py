"""Local analysis for vjepa-decoder (N3): every number in the note comes from the files this writes in results/.

    python analysis.py fetch        download /n3/main/results and model histories from the volume into data/
    python analysis.py validate     ruler and decoder validation with clip-bootstrap intervals; forecast baselines
    python analysis.py edits        Ep 5's edit set: probe fraction vs decoded fraction, agreement, controls
    python analysis.py g0           G0's edit set, the same measures
    python analysis.py predictions  P1-P5 scored by the registered rules
    python analysis.py all

Definitions (PREREG): f_probe = (Δvx, Δvy)·Δv_target / |Δv_target|²; f_dec = Δdec·Δsim / |Δsim|², where Δdec is the mean
over frames 8-15 of (edited − base) decoded ball position and Δsim the mean over frames 8-15 of (counterfactual − base)
true centre / 4. Intervals: 2,000 resamples of clips.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RES = HERE / "results"
EP5 = HERE.parent / "vjepa-physics-features"
N_BOOT = 2000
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
G0_LAYERS = [12, 16, 20, 24]
G0_DIR_ROT = [-90.0, -45.0, 45.0, 90.0, 180.0]
G0_SPD = [("rel", -0.30), ("rel", +0.30), ("abs", 0.475), ("abs", 1.525)]
SCALES = (1.0, 4.0, 16.0, 64.0)


def save(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=float) + "\n")
    print("wrote", RES / name)


def write_rows(name: str, rows: list) -> None:
    """One JSON line per edit, gzipped: the per-edit table behind every agreement number."""
    import gzip

    body = "".join(
        json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}) + "\n" for r in rows
    )
    with gzip.open(RES / name, "wt") as fh:
        fh.write(body)
    print("wrote", RES / name)


def meta(fam: str) -> dict:
    return {r["id"]: r for r in (json.loads(x) for x in open(DATA / "n1" / "meta" / f"main_{fam}.jsonl"))}


def boot_ci(per_clip_stat, n_clips: int, seed: int = 0):
    """per_clip_stat(idx) -> statistic on the resampled clips; returns [point, low, high, n]."""
    rng = np.random.default_rng(seed)
    point = per_clip_stat(np.arange(n_clips))
    vals = [per_clip_stat(rng.integers(0, n_clips, n_clips)) for _ in range(N_BOOT)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [float(point), float(lo), float(hi), int(n_clips)]


def boot_mean(x, seed: int = 0):
    x = np.asarray(x, float)
    return boot_ci(lambda i: np.nanmean(x[i]), len(x), seed)


# =====================================================================================================================


def fetch():
    import os

    os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")
    for remote, local in (
        ("/n3/main/results", DATA / "main"),
        ("/n3/main/models", DATA / "main"),
        ("/n3/main_m0/models", DATA / "main_m0"),
        ("/n3/ledger", DATA),
    ):
        local.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["modal", "volume", "get", "--force", "vjepa-physics", remote, str(local)], capture_output=True, text=True
        )
        print(remote, "ok" if r.returncode == 0 else r.stderr.strip()[-200:])


# =====================================================================================================================
# Validation
# =====================================================================================================================


def validate():
    z = np.load(DATA / "main" / "results" / "validate_arrays_p0.npz")
    vj = json.loads((DATA / "main" / "results" / "validate_p0.json").read_text())
    M = meta("motion")
    ids = [str(c) for c in z["ids"]]
    n = len(ids)
    bounce = np.array([M[c]["bounce"] for c in ids])
    out = {"n_test_clips": n, "n_bounce": int(bounce.sum()), "locator_mutations": vj["locator"]}
    for key in (
        "loc_real_err",
        "tgt_recon_err",
        "tgt_recon_mask_err",
        "pred_forecast_err",
        "pred_forecast_mask_err",
        "tgt_on_forecast_err",
        "tgt_shuffled_floor_err",
        "pred_shuffled_floor_err",
        "tgt_recon_psnr",
        "pred_forecast_psnr",
        "tgt_recon_l1",
        "pred_forecast_l1",
        "tgt_recon_loc_vs_mask",
        "pred_forecast_loc_vs_mask",
    ):
        a = z[key]
        pc = a.mean(1)
        out[key] = {
            "mean": boot_mean(pc),
            "median_frame": float(np.median(a)),
            "p90_frame": float(np.percentile(a, 90)),
            "bounce_mean": float(pc[bounce].mean()),
            "no_bounce_mean": float(pc[~bounce].mean()),
        }
    out["pred_forecast_err_by_frame"] = z["pred_forecast_err"].mean(0).tolist()
    # cheap forecast baselines from the true context centres (no model)
    C = np.array([np.array(M[c]["pixels"]) / 4.0 for c in ids])  # (n, 16, 2)
    stay = np.linalg.norm(C[:, 8:] - C[:, 7:8], axis=-1).mean(1)
    v = C[:, 7] - C[:, 6]
    cv = np.linalg.norm(C[:, 8:] - (C[:, 7:8] + v[:, None] * np.arange(1, 9)[None, :, None]), axis=-1).mean(1)
    out["baseline_stay_err"] = boot_mean(stay)
    out["baseline_const_velocity_err"] = boot_mean(cv)
    out["baseline_const_velocity_err_no_bounce"] = float(cv[~bounce].mean())
    out["pred_minus_const_velocity"] = boot_mean(z["pred_forecast_err"].mean(1) - cv)
    m0 = DATA / "main" / "results" / "validate_arrays_p0_main_m0.npz"
    if m0.exists():
        z0 = np.load(m0)
        assert [str(c) for c in z0["ids"]] == ids
        e0 = z0["pred_forecast_err"].mean(1)
        out["m0_pred_forecast_err"] = {
            "mean": boot_mean(e0),
            "bounce_mean": float(e0[bounce].mean()),
            "no_bounce_mean": float(e0[~bounce].mean()),
        }
        out["m1_minus_m0_forecast_err"] = boot_mean(z["pred_forecast_err"].mean(1) - e0)
        out["m0_pred_forecast_err_by_frame"] = z0["pred_forecast_err"].mean(0).tolist()
        out["m0_tgt_on_forecast_err"] = boot_mean(z0["tgt_on_forecast_err"].mean(1))
        out["m0_pred_minus_const_velocity"] = boot_mean(e0 - cv)
        out["baseline_const_velocity_err_bounce"] = float(cv[bounce].mean())
    hist = {}
    for d in ("main", "main_m0"):
        mdir = DATA / d / "models"
        for f in sorted(mdir.glob("*_hist.json")) if mdir.exists() else []:
            h = json.loads(f.read_text())
            key = "dev_err_px" if f.name.startswith("locator") else "dev_loss"
            best = min(h, key=lambda r: r[key])
            hist[f"{d}/{f.stem}"] = {
                "epochs": len(h),
                "best_epoch": best["epoch"],
                key: best[key],
                "train_seconds": h[-1]["s"],
            }
    out["training"] = hist
    save("validate_main.json", out)
    return out


# =====================================================================================================================
# Edit sets
# =====================================================================================================================


def _frac(d, t):
    d, t = np.asarray(d, float), np.asarray(t, float)
    den = float(t @ t)
    return float(d @ t / den) if den > 1e-12 else float("nan")


_SIM_CACHE: dict = {}
_SIM_FILE = HERE / "data" / "sim_cache.pkl"


def _sim_load():
    import pickle

    if not _SIM_CACHE and _SIM_FILE.exists():
        _SIM_CACHE.update(pickle.loads(_SIM_FILE.read_bytes()))


def _sim_save():
    import pickle

    _SIM_FILE.write_bytes(pickle.dumps(_SIM_CACHE))


def sim(seed: int, target: tuple[float, float]):
    """Simulator future (frames 8-15) centres / 4, mean future floor velocity, and whether it stays in the picture,
    for a target change from frame 7 (Ep 5's scene code; reproduces the rendered counterfactuals)."""
    key = (seed, round(target[0], 6), round(target[1], 6))
    if key not in _SIM_CACHE:
        sys.path.insert(0, str(EP5))
        import physics_scenes as ps

        p = ps.motion_params(seed)
        tr = ps.motion_trajectory(p, target)
        _SIM_CACHE[key] = (np.asarray(tr["pixels"])[8:] / 4.0, np.asarray(tr["vel"])[8:, :2].mean(0), bool(tr["valid"]))
    return _SIM_CACHE[key]


def _readouts(pos, base_pos, read, read0, d_sim, d_v, vel_idx=slice(0, 2)):
    d_dec = (np.asarray(pos) - np.asarray(base_pos)).mean(0)
    f_dec = _frac(d_dec, d_sim)
    f_probe = _frac((np.asarray(read) - np.asarray(read0))[vel_idx], d_v)
    return f_dec, f_probe, float(np.linalg.norm(d_dec))


def ep5_table(spec: str, blk: int, tag: str = ""):
    recs = [json.loads(x) for x in open(DATA / "main" / "results" / f"edits_{spec}{tag}.jsonl")]
    rows = []
    for ci, rec in enumerate(recs):
        seed = rec["seed"]
        base = next(r for r in rec["rows"] if r["cond"] == "base")
        bpix, bv0, _ = sim(seed, (0.0, 0.0))
        for r in rec["rows"]:
            if r["cond"] == "base":
                continue
            k = r["kk"]
            cpix, cv, valid = sim(seed, TARGETS[k])
            d_sim, d_v = (cpix - bpix).mean(0), cv - bv0
            row = {
                "block": blk,
                "clip": ci,
                "id": rec["id"],
                "cond": r["cond"],
                "k": r["k"],
                "kk": k,
                "scale": r.get("scale"),
                "alpha": r.get("alpha"),
                "valid": valid,
                "peak": r["peak"],
                "area": r["area"],
                "sim_shift_px": float(np.linalg.norm(d_sim)),
            }
            for src in ("pred_loc", "pred_mask", "tgt_loc", "tgt_mask"):
                f_dec, f_probe, mag = _readouts(r[src], base[src], r["read"], r["read0"], d_sim, d_v)
                row[f"f_dec_{src}"], row[f"shift_px_{src}"] = f_dec, mag
            row["f_probe"] = f_probe
            row["d_speed_probe"] = r["read"][2] - r["read0"][2]
            rows.append(row)
        cr = rec["cf_recon"]
        for k in range(8):
            cpix, _cv, _valid = sim(seed, TARGETS[k])
            d_sim = (cpix - bpix).mean(0)
            for src in ("tgt_loc", "tgt_mask", "pred_loc"):
                d = (np.asarray(cr[src][k + 1]) - np.asarray(cr[src][0])).mean(0)
                rows.append(
                    {
                        "block": blk,
                        "clip": ci,
                        "id": rec["id"],
                        "cond": f"cf_recon_{src}",
                        "kk": k,
                        "f": _frac(d, d_sim),
                    }
                )
    base_rows = [next(r for r in rec["rows"] if r["cond"] == "base") for rec in recs]
    checks = {
        "noop_max": float(max(rec["noop_max"] for rec in recs)),
        "noop_decoded_max": float(max(rec["noop_decoded_max"] for rec in recs)),
        "n_clips": len(recs),
    }
    return rows, base_rows, checks


def spearman_boot(rows, xkey, ykey, seed=0):
    """Spearman over rows, with a clip-bootstrap interval: [rho, low, high, n_clips, n_rows]."""
    clips = sorted({r["clip"] for r in rows})
    by = {c: [r for r in rows if r["clip"] == c] for c in clips}
    X = {c: np.array([r[xkey] for r in by[c]]) for c in clips}
    Y = {c: np.array([r[ykey] for r in by[c]]) for c in clips}

    def stat(idx):
        x = np.concatenate([X[clips[i]] for i in idx])
        y = np.concatenate([Y[clips[i]] for i in idx])
        ok = np.isfinite(x) & np.isfinite(y)
        return spearmanr(x[ok], y[ok]).statistic if ok.sum() > 3 else np.nan

    return [*boot_ci(stat, len(clips), seed), len(rows)]


def null_agreement(targeted, random_rows, group_keys, fd="f_dec_pred_loc"):
    """Probe-null / picture-null against the 95th percentile of |f| over random edits of the same group."""
    groups: dict = {}
    for r in random_rows:
        groups.setdefault(tuple(r[g] for g in group_keys), []).append(r)
    cut = {
        g: (np.nanpercentile([abs(x["f_probe"]) for x in v], 95), np.nanpercentile([abs(x[fd]) for x in v], 95))
        for g, v in groups.items()
    }
    tab = {
        "probe_moved_picture_moved": 0,
        "probe_moved_picture_null": 0,
        "probe_null_picture_moved": 0,
        "probe_null_picture_null": 0,
    }
    same, both = 0, 0
    for r in targeted:
        cp, cd = cut[tuple(r[g] for g in group_keys)]
        pm, dm = abs(r["f_probe"]) > cp, abs(r[fd]) > cd
        tab[f"probe_{'moved' if pm else 'null'}_picture_{'moved' if dm else 'null'}"] += 1
        if pm and dm:
            both += 1
            same += int(np.sign(r["f_probe"]) == np.sign(r[fd]))
    n_pnull = tab["probe_null_picture_null"] + tab["probe_null_picture_moved"]
    n_pmove = tab["probe_moved_picture_moved"] + tab["probe_moved_picture_null"]
    return {
        "table": tab,
        "share_probe_null_also_picture_null": [
            tab["probe_null_picture_null"],
            n_pnull,
            tab["probe_null_picture_null"] / n_pnull if n_pnull else None,
        ],
        "share_probe_moved_also_picture_moved": [
            tab["probe_moved_picture_moved"],
            n_pmove,
            tab["probe_moved_picture_moved"] / n_pmove if n_pmove else None,
        ],
        "sign_agreement_when_both_moved": [same, both, same / both if both else None],
    }


def edits(tag: str = ""):
    """Ep 5's edit set; tag "_m0" = the exploratory mask-token-0 rerun (Amendment 4)."""
    _sim_load()
    out: dict = {}
    all_rows: list = []
    base_all = []
    for spec, blk in (("spec_main_vitl_b23", 23), ("spec_main_vitl_b16", 16)):
        rows, base_rows, chk = ep5_table(spec, blk, tag)
        all_rows += rows
        base_all += base_rows
        out[f"checks_b{blk}"] = chk
    tgt = [r for r in all_rows if r["cond"] in ("manifold", "linear", "background")]
    rnd = [r for r in all_rows if r["cond"] == "random"]
    swap = [r for r in all_rows if r["cond"] == "swap"]
    out["n_targeted_edits"] = len(tgt)
    out["n_random_edits"] = len(rnd)
    out["n_targeted_target_leaves_picture"] = sum(not r["valid"] for r in tgt)
    for fd in ("f_dec_pred_loc", "f_dec_pred_mask", "f_dec_tgt_loc"):
        out[f"pooled_spearman_{fd}"] = spearman_boot(tgt, "f_probe", fd)
    out["per_scale_spearman"] = {
        str(sc): spearman_boot([r for r in tgt if r["scale"] == sc], "f_probe", "f_dec_pred_loc") for sc in SCALES
    }
    out["mean_per_scale_spearman"] = float(np.mean([v[0] for v in out["per_scale_spearman"].values()]))
    out["per_block_scale_spearman"] = {
        f"b{blk}_x{sc:g}": spearman_boot(
            [r for r in tgt if r["scale"] == sc and r["block"] == blk], "f_probe", "f_dec_pred_loc"
        )
        for blk in (23, 16)
        for sc in SCALES
    }
    cells = {}
    for blk in (23, 16):
        for sc in SCALES:
            rs = [r for r in rnd if r["block"] == blk and r["scale"] == sc]
            for cond in ("manifold", "linear", "background"):
                sel = [r for r in tgt if r["block"] == blk and r["scale"] == sc and r["cond"] == cond]
                cells[f"b{blk}_x{sc:g}_{cond}"] = {
                    "n": len(sel),
                    "f_probe_mean": boot_mean([r["f_probe"] for r in sel]),
                    "f_dec_mean": boot_mean([r["f_dec_pred_loc"] for r in sel]),
                    "shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in sel])),
                    "random_f_probe_abs_mean": float(np.mean([abs(r["f_probe"]) for r in rs])),
                    "random_f_dec_abs_mean": float(np.mean([abs(r["f_dec_pred_loc"]) for r in rs])),
                    "random_shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in rs])),
                    "spearman": float(
                        spearmanr([r["f_probe"] for r in sel], [r["f_dec_pred_loc"] for r in sel]).statistic
                    ),
                    "peak_mean": float(np.mean([r["peak"] for r in sel])),
                    "area_mean": float(np.mean([r["area"] for r in sel])),
                }
            cells[f"b{blk}_x{sc:g}_random"] = {
                "n": len(rs),
                "f_probe_abs_p95": float(np.percentile([abs(r["f_probe"]) for r in rs], 95)),
                "f_dec_abs_p95": float(np.percentile([abs(r["f_dec_pred_loc"]) for r in rs], 95)),
                "shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in rs])),
                "peak_mean": float(np.mean([r["peak"] for r in rs])),
                "area_mean": float(np.mean([r["area"] for r in rs])),
            }
    out["cells"] = cells
    out["null_agreement"] = null_agreement(tgt, rnd, ("block", "scale"))
    out["null_agreement_by_scale"] = {
        str(sc): null_agreement(
            [r for r in tgt if r["scale"] == sc], [r for r in rnd if r["scale"] == sc], ("block", "scale")
        )
        for sc in SCALES
    }
    out["swap_spearman"] = spearman_boot(swap, "f_probe", "f_dec_pred_loc")
    out["swap_spearman_tgt_loc"] = spearman_boot(swap, "f_probe", "f_dec_tgt_loc")
    out["swap_by_alpha"] = {
        str(a): {
            "f_probe": boot_mean([r["f_probe"] for r in swap if r["alpha"] == a]),
            "f_dec": boot_mean([r["f_dec_pred_loc"] for r in swap if r["alpha"] == a]),
            "f_dec_tgt_loc": boot_mean([r["f_dec_tgt_loc"] for r in swap if r["alpha"] == a]),
            "peak": float(np.mean([r["peak"] for r in swap if r["alpha"] == a])),
        }
        for a in (0.0, 0.25, 0.5, 0.75, 1.0)
    }
    for src in ("tgt_loc", "tgt_mask", "pred_loc"):
        out[f"cf_recon_{src}"] = boot_mean(
            [r["f"] for r in all_rows if r["cond"] == f"cf_recon_{src}" and r["block"] == 23]
        )
    out["base_peak_area"] = {
        "peak": float(np.mean([r["peak"] for r in base_all])),
        "area": float(np.mean([r["area"] for r in base_all])),
    }
    _sim_save()
    save(f"edits_ep5{tag}.json", out)
    write_rows(f"edits_ep5{tag}_rows.jsonl.gz", all_rows)
    return out


# =====================================================================================================================


@functools.cache
def g0_target(seed: int, var: str, k: int):
    if var == "dir":
        return (0.0, G0_DIR_ROT[k])
    kind, val = G0_SPD[k]
    if kind == "rel":
        return (val, 0.0)
    sys.path.insert(0, str(EP5))
    import physics_scenes as ps

    tr = ps.motion_trajectory(ps.motion_params(seed))
    speed = float(np.linalg.norm(np.asarray(tr["vel"])[:8], axis=1).mean())
    return (val - speed, 0.0)


def g0():
    recs = [json.loads(x) for x in open(DATA / "main" / "results" / "g0_spec_vitl_m0.jsonl")]
    _sim_load()
    rows = []
    for ci, rec in enumerate(recs):
        seed = rec["seed"]
        base = rec["rows"][0]
        bpix, bv0, _ = sim(seed, (0.0, 0.0))
        for r in rec["rows"][1:]:
            li, s, v, a, k = r["cond"]
            kk = k if a != "random" else k % (5 if v == "dir" else 4)
            cpix, cv, valid = sim(seed, g0_target(seed, v, kk))
            d_sim, d_v = (cpix - bpix).mean(0), cv - bv0
            row = {
                "clip": ci,
                "id": rec["id"],
                "layer": G0_LAYERS[li],
                "set": s,
                "var": v,
                "arm": a,
                "k": k,
                "kk": kk,
                "valid": valid,
                "peak": r["peak"],
                "area": r["area"],
            }
            for src in ("pred_loc", "pred_mask", "tgt_loc"):
                f_dec, _fp, mag = _readouts(r[src], base[src], r["r1"], base["r1"], d_sim, d_v, slice(2, 4))
                row[f"f_dec_{src}"], row[f"shift_px_{src}"] = f_dec, mag
            # Amendment 3: the forecast probe (G0's primary after its scorer checks) gives the probe fraction; the real-future probe is secondary.
            row["f_probe"] = _frac((np.asarray(r["r2"]) - np.asarray(base["r2"]))[2:4], d_v)
            row["f_probe_r1"] = _frac((np.asarray(r["r1"]) - np.asarray(base["r1"]))[2:4], d_v)
            # G0's own gap-closed readout: angle change / target rotation (dir), speed change / target change (spd).
            e2, b2 = np.asarray(r["r2"]), np.asarray(base["r2"])
            tgt_change = g0_target(seed, v, kk)
            if v == "dir":
                dang = np.degrees(np.arctan2(e2[1], e2[0]) - np.arctan2(b2[1], b2[0]))
                dang = (dang + 180.0) % 360.0 - 180.0
                rot = tgt_change[1]
                row["f_probe_g0"] = float(dang / rot) if abs(rot) < 179 else float(abs(dang) / 180.0)
            else:
                row["f_probe_g0"] = (
                    float((e2[4] - b2[4]) / tgt_change[0]) if abs(tgt_change[0]) > 1e-6 else float("nan")
                )
            rows.append(row)
    _sim_save()
    out: dict = {"n_clips": len(recs)}
    tgt = [r for r in rows if r["arm"] in ("spline", "shift", "linear", "background") and r["valid"]]
    rnd = [r for r in rows if r["arm"] == "random"]
    out["n_targeted_edits"] = len(tgt)
    out["n_targeted_left_out_target_leaves_picture"] = sum(1 for r in rows if r["arm"] != "random" and not r["valid"])
    out["n_random_edits"] = len(rnd)
    for fd in ("f_dec_pred_loc", "f_dec_pred_mask", "f_dec_tgt_loc"):
        out[f"pooled_spearman_{fd}"] = spearman_boot(tgt, "f_probe", fd)
    out["pooled_spearman_r1"] = spearman_boot(tgt, "f_probe_r1", "f_dec_pred_loc")
    fin = [r for r in tgt if np.isfinite(r["f_probe_g0"])]
    out["pooled_spearman_g0_readout"] = spearman_boot(fin, "f_probe_g0", "f_dec_pred_loc")
    per_cell, cells = {}, {}
    for L in G0_LAYERS:
        for s in ("obj", "frame"):
            sel = [r for r in tgt if r["layer"] == L and r["set"] == s]
            per_cell[f"L{L}_{s}"] = spearman_boot(sel, "f_probe", "f_dec_pred_loc")
            for v in ("dir", "spd"):
                rs = [r for r in rnd if r["layer"] == L and r["set"] == s and r["var"] == v]
                for a in ("spline", "shift", "linear", "background"):
                    ss = [r for r in sel if r["var"] == v and r["arm"] == a]
                    if not ss:
                        continue
                    cells[f"L{L}_{s}_{v}_{a}"] = {
                        "n": len(ss),
                        "f_probe_mean": boot_mean([r["f_probe"] for r in ss]),
                        "f_probe_g0_mean": boot_mean([r["f_probe_g0"] for r in ss if np.isfinite(r["f_probe_g0"])]),
                        "f_dec_mean": boot_mean([r["f_dec_pred_loc"] for r in ss]),
                        "shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in ss])),
                        "random_f_probe_abs_mean": float(np.mean([abs(r["f_probe"]) for r in rs])),
                        "random_f_dec_abs_mean": float(np.mean([abs(r["f_dec_pred_loc"]) for r in rs])),
                        "random_shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in rs])),
                        "peak_mean": float(np.mean([r["peak"] for r in ss])),
                    }
    out["per_cell_spearman"] = per_cell
    out["mean_per_cell_spearman"] = float(np.nanmean([v[0] for v in per_cell.values()]))
    out["cells"] = cells
    out["null_agreement"] = null_agreement(tgt, rnd, ("layer", "set", "var"))
    out["base_peak"] = float(np.mean([rec["rows"][0]["peak"] for rec in recs]))
    save("edits_g0.json", out)
    write_rows("edits_g0_rows.jsonl.gz", rows)
    return out


def headline():
    """Numbers the note leads with (Amendment 4): the gate's passing edits (layers 20-24, linear) and the strongest
    on-manifold edits, per cell: decoded shift vs random edits of the same norm, the share of edits whose decoded
    fraction beats the random 95th percentile, and the simulator's own shift for each target."""
    import gzip

    _sim_load()
    rows = [json.loads(x) for x in gzip.open(RES / "edits_g0_rows.jsonl.gz", "rt")]
    g = json.loads((RES / "edits_g0.json").read_text())
    out: dict = {"cells": {}, "sim_shift_px": {}}
    for L, s, v in [
        (24, "obj", "dir"),
        (24, "frame", "dir"),
        (20, "frame", "spd"),
        (24, "obj", "spd"),
        (12, "obj", "dir"),
        (16, "obj", "dir"),
        (20, "obj", "dir"),
        (20, "frame", "dir"),
    ]:
        rr = [r for r in rows if r["arm"] == "random" and (r["layer"], r["set"], r["var"]) == (L, s, v)]
        p95 = float(np.percentile([abs(r["f_dec_pred_loc"]) for r in rr], 95))
        for a in ("linear", "spline", "shift"):
            ss = [r for r in rows if r["valid"] and r["arm"] == a and (r["layer"], r["set"], r["var"]) == (L, s, v)]
            c = g["cells"][f"L{L}_{s}_{v}_{a}"]
            out["cells"][f"L{L}_{s}_{v}_{a}"] = {
                "n": len(ss),
                "f_probe_g0_mean": c["f_probe_g0_mean"],
                "f_probe_vxvy_mean": c["f_probe_mean"],
                "f_dec_mean": c["f_dec_mean"],
                "dec_shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in ss])),
                "random_dec_shift_px_mean": float(np.mean([r["shift_px_pred_loc"] for r in rr])),
                "n_random": len(rr),
                "share_picture_moved": float(np.mean([abs(r["f_dec_pred_loc"]) > p95 for r in ss])),
            }
    seeds = sorted({r["clip"]: int(r["id"][1:]) for r in rows}.items())
    for name, t in [
        ("dir_+45", (0.0, 45.0)),
        ("dir_-45", (0.0, -45.0)),
        ("dir_+90", (0.0, 90.0)),
        ("dir_180", (0.0, 180.0)),
        ("spd_+0.30", (0.30, 0.0)),
        ("spd_-0.30", (-0.30, 0.0)),
    ]:
        m, mf = [], []
        for _ci, sd in seeds:
            b = sim(sd, (0.0, 0.0))[0]
            c, _v, ok = sim(sd, t)
            if ok:
                m.append(float(np.linalg.norm((c - b).mean(0))))
                mf.append(float(np.linalg.norm(c[-1] - b[-1])))
        out["sim_shift_px"][name] = {"mean_over_frames": float(np.mean(m)), "frame15": float(np.mean(mf)), "n": len(m)}
    _sim_save()
    save("headline.json", out)
    return out


# =====================================================================================================================


def predictions():
    v = json.loads((RES / "validate_main.json").read_text())
    e = json.loads((RES / "edits_ep5.json").read_text())
    p1 = v["tgt_recon_err"]["mean"][0]
    p2 = e["pooled_spearman_f_dec_pred_loc"][0]
    p3 = e["mean_per_scale_spearman"]
    p4 = e["null_agreement"]["share_probe_null_also_picture_null"][2]
    p5 = e["swap_spearman"][0]
    out = {
        "P1": {"metric": "D_tgt mean ball error (px)", "value": p1, "threshold": "<= 4", "hit": p1 <= 4},
        "P2": {
            "metric": "pooled Spearman(f_probe, f_dec)",
            "value": p2,
            "ci": e["pooled_spearman_f_dec_pred_loc"],
            "threshold": ">= 0.6",
            "hit": p2 >= 0.6,
        },
        "P3": {"metric": "mean per-scale Spearman", "value": p3, "threshold": ">= 0.4", "hit": p3 >= 0.4},
        "P4": {
            "metric": "share of probe-null edits that are picture-null",
            "value": p4,
            "threshold": ">= 0.80",
            "hit": p4 is not None and p4 >= 0.80,
        },
        "P5": {
            "metric": "Spearman on the known-answer swap",
            "value": p5,
            "ci": e["swap_spearman"],
            "threshold": ">= 0.8",
            "hit": p5 >= 0.8,
        },
    }
    conf = {"P1": 0.85, "P2": 0.50, "P3": 0.35, "P4": 0.70, "P5": 0.80}
    out["brier"] = float(np.mean([(conf[k] - float(out[k]["hit"])) ** 2 for k in conf]))
    save("predictions_main.json", out)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {
        "fetch": fetch,
        "validate": validate,
        "edits": edits,
        "g0": g0,
        "predictions": predictions,
        "edits_m0": lambda: edits("_m0"),
        "headline": headline,
    }
    if cmd == "all":
        for f in ("validate", "edits", "predictions"):
            fns[f]()
    else:
        r = fns[cmd]()
        if isinstance(r, dict) and cmd != "fetch":
            skip = ("cells", "null_agreement_by_scale", "per_block_scale_spearman", "per_cell_spearman")
            print(json.dumps({k: v for k, v in r.items() if k not in skip}, indent=1, default=float)[:5000])
