"""Every number of vjepa-feature-browser, by the rules in PREREG.md. Laptop only ($0).

    .venv/bin/python experiments/vjepa-feature-browser/analyze.py [--tag main]

Reads Ep 5's per-unit score tables (data/vol/w1_vitl*_bsf8_s0.json, from the volume `vjepa-physics`) and the export
stage's outputs (data/browser/<tag>/ball_nfp_*.npz, removal.npz). Writes results/scores.json (one record per feature)
and results/summary.json (C1, S1-S3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
VOLD = HERE / "data" / "vol"
BLOCKS = [6, 12, 16, 20, 23]
PHYSICS = ["vx", "vy", "vz", "speed", "direction", "depth", "hidden"]
SHORTCUT = ["row", "col", "area", "area_change", "pix_speed", "pix_direction", "colour", "texture", "shape", "bright"]
MOTION = {"vx", "vy", "vz", "speed", "direction"}
MARGIN = 0.10


def tables(kind="vitl"):
    return {b: json.load(open(VOLD / f"w1_{kind}_b{b}_bsf8_s0.json")) for b in BLOCKS}


def c1_records():
    real, twin = tables("vitl"), tables("vitl-random")
    recs = []
    for b in BLOCKS:
        T, R = real[b], twin[b]
        r_active = np.array(R["active"], bool)
        for u in range(256):
            if not T["active"][u]:
                continue
            lab = T["best_physics"][u]
            phys = T["test_r2"][lab][u]
            cues = {c: T["test_r2"][c][u] for c in SHORTCUT}
            cue = max(cues, key=cues.get)
            twin_vals = np.array(R["test_r2"][lab])[r_active]
            recs.append(
                {
                    "id": f"b{b}-f{u:03d}",
                    "block": b,
                    "unit": u,
                    "firing": T["firing"][u],
                    "physics_label": lab,
                    "physics_r2": round(phys, 4),
                    "best_cue": cue,
                    "best_cue_r2": round(cues[cue], 4),
                    "beats_every_cue": bool(phys - cues[cue] >= MARGIN),
                    "ep5_margin": T["phys_minus_short"][u],  # Ep 5's rule (dev-best cue), for reference
                    "ep5_ci": [T["ci_lo"][u], T["ci_hi"][u]],
                    "best_label": T["best_label"][u],
                    "category": T["category"][u],
                    "twin_r2": round(float(twin_vals.max()), 4) if twin_vals.size else None,
                    "physics": {p: round(T["test_r2"][p][u], 4) for p in PHYSICS},
                    "cues": {k: round(v, 4) for k, v in cues.items()},
                }
            )
    return recs


def meta_rows():
    rows = {}
    for fam in ("motion", "perm"):
        for line in open(VOLD / f"main_{fam}.jsonl"):
            r = json.loads(line)
            rows[r["id"]] = r["rows"]
    for line in open(VOLD / "main_cf.jsonl"):
        r = json.loads(line)
        vel = np.array(r["vel"])  # (16, 3) per frame
        rows[r["id"]] = [{"speed": float(np.linalg.norm(vel[2 * t, :2])), "vz": float(vel[2 * t, 2])} for t in range(8)]
    return rows


def nfp(ball_path: Path, label: str, rows: dict):
    """Per (block, unit): mean within-clip covariance between the ball-token activation and the label's per-tubelet
    profile, its t statistic and two-sided p (one-sample t-test over clips; arXiv 2610.33353, eq. 5)."""
    z = np.load(ball_path)
    ids, ball = [str(i) for i in z["ids"]], z["ball"]  # (N, L, 8, 256)
    tau = np.array([[r[label] for r in rows[c]] for c in ids])  # (N, 8)
    keep = ~np.isnan(ball).any(axis=(1, 2, 3))
    ball, tau = ball[keep], tau[keep]
    psi = ball - ball.mean(2, keepdims=True)
    tc = tau - tau.mean(1, keepdims=True)
    C = (psi * tc[:, None, :, None]).mean(2)  # (N, L, 256)
    with np.errstate(invalid="ignore", divide="ignore"):
        t, p = stats.ttest_1samp(C, 0.0, axis=0)
    return {"mean_cov": C.mean(0), "t": np.nan_to_num(t), "p": np.nan_to_num(p, nan=1.0), "n": int(keep.sum())}


def static_control(ball_path: Path, label: str, rows: dict):
    """The same statistic with a purely positional quantity (the ball's pixel row, column, visible area) in place of a
    feature. On a stimulus set that meets the paper's coverage condition it would be ~0; if it is not, the test is
    confounded by position on this set."""
    z = np.load(ball_path)
    ids = [str(i) for i in z["ids"]]
    tau = np.array([[r[label] for r in rows[c]] for c in ids])
    out = {}
    for cue in ("row", "col", "area"):
        if cue not in rows[ids[0]][0]:
            continue
        psi = np.array([[r[cue] for r in rows[c]] for c in ids], float)
        C = ((psi - psi.mean(1, keepdims=True)) * (tau - tau.mean(1, keepdims=True))).mean(1)
        t, p = stats.ttest_1samp(C, 0.0)
        out[cue] = {"t": round(float(t), 2), "p": float(p)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--removal-tag", default="mask0", help="run whose removal.npz is primary (predictor mask token 0)")
    ap.add_argument(
        "--old-removal-tag", default="main", help="first run (default mask token 1), kept as Amendment 3's record"
    )
    args = ap.parse_args()
    out_dir = HERE / "data" / "browser" / args.tag
    recs = c1_records()
    n_active = len(recs)
    passing = [r for r in recs if r["beats_every_cue"]]
    summary = {
        "n_active": n_active,
        "per_block_active": {b: sum(r["block"] == b for r in recs) for b in BLOCKS},
        "C1": {
            "n_beats_every_cue": len(passing),
            "share": len(passing) / n_active,
            "held": len(passing) / n_active <= 0.20,
            "per_block": {b: sum(r["block"] == b for r in passing) for b in BLOCKS},
            "labels": {lab: sum(r["physics_label"] == lab for r in passing) for lab in PHYSICS},
            "ep5_rule_count": sum(r["ep5_margin"] >= MARGIN for r in recs),
        },
    }
    s1 = [r for r in passing if r["twin_r2"] is not None and r["physics_r2"] - r["twin_r2"] >= MARGIN]
    summary["S1"] = {"n": len(s1), "of": len(passing), "share": len(s1) / max(len(passing), 1)}
    summary["S1"]["held"] = summary["S1"]["share"] >= 0.80

    def removal_by_id(rem_path):
        R = np.load(rem_path)
        n_done = int(R["n_done"])
        by_id = {}
        for b in BLOCKS:
            rel = R[f"rel_b{b}"][:, :, :n_done]  # (features, 1 + random, clips)
            read = R[f"read_b{b}"][:, :, :n_done, 2]  # speed readout
            base = R["base_read"][:n_done, 2]
            for fi, u in enumerate(R[f"active_b{b}"]):
                m = rel[fi].mean(1)
                ds = np.abs(read[fi] - base[None]).mean(1)
                by_id[f"b{b}-f{int(u):03d}"] = {
                    "effect": float(m[0]),
                    "random_mean": float(m[1:].mean()),
                    "random_max": float(m[1:].max()),
                    "speed_effect": float(ds[0]),
                    "speed_random_max": float(ds[1:].max()),
                    "matters": bool(m[0] > m[1:].max()),
                    "norm": float(R[f"norm_b{b}"][fi, :n_done].mean()),
                    "clips": n_done,
                }
        return by_id, n_done

    def s2_summary(key, n_done):
        s2 = [r for r in passing if r.get(key) and r[key]["matters"]]
        allm = [r for r in recs if r.get(key)]
        s = {"n": len(s2), "of": len(passing), "share": len(s2) / max(len(passing), 1), "clips": n_done}
        s["held"] = s["share"] < 0.5
        s3 = [r for r in s2 if r["twin_r2"] is not None and r["physics_r2"] - r["twin_r2"] >= MARGIN]
        s["all_three"] = {"n": len(s3), "ids": [r["id"] for r in s3]}
        return s, {"n_matters": sum(r[key]["matters"] for r in allm), "of": len(allm)}

    for key, tag in (("removal_mask1", args.old_removal_tag), ("removal", args.removal_tag)):
        rem_path = HERE / "data" / "browser" / tag / "removal.npz"
        if not rem_path.exists():
            continue
        by_id, n_done = removal_by_id(rem_path)
        for r in recs:
            r[key] = by_id.get(r["id"])
        suffix = "" if key == "removal" else "_mask1"
        summary["S2" + suffix], summary["removal_all" + suffix] = s2_summary(key, n_done)
        summary["S2" + suffix]["run"] = tag

    if (out_dir / "ball_nfp_speed.npz").exists():
        rows = meta_rows()
        alpha = 0.05 / n_active
        tests = {
            "speed": nfp(out_dir / "ball_nfp_speed.npz", "speed", rows),
            "vz": nfp(out_dir / "ball_nfp_vz.npz", "vz", rows),
        }
        for r in recs:
            li, u = BLOCKS.index(r["block"]), r["unit"]
            r["nfp"] = {
                k: {"t": round(float(v["t"][li, u]), 3), "p": float(v["p"][li, u]), "n": v["n"]}
                for k, v in tests.items()
            }
            r["temporal_flag"] = bool(any(v["p"][li, u] < alpha for v in tests.values()))  # the registered rule
            r["temporal_flag_speed"] = bool(
                tests["speed"]["p"][li, u] < alpha
            )  # Amendment 1: the arm that passes its control
        flagged = [r for r in recs if r["temporal_flag"]]
        controls = {"vz": static_control(out_dir / "ball_nfp_vz.npz", "vz", rows)}
        motion_pass = [r for r in passing if r["physics_label"] in MOTION]
        summary["S3"] = {
            "n": len(flagged),
            "of": n_active,
            "share": len(flagged) / n_active,
            "alpha": alpha,
            "held": len(flagged) / n_active <= 0.10,
            "by_test": {k: int(sum(r["nfp"][k]["p"] < alpha for r in recs)) for k in tests},
            "motion_label_passing": [r["id"] for r in motion_pass],
            "motion_label_passing_flagged": [r["id"] for r in motion_pass if r["temporal_flag"]],
            "n_speed_arm_only": sum(r["temporal_flag_speed"] for r in recs),
            "speed_arm_flagged": [r["id"] for r in recs if r["temporal_flag_speed"]],
            "n_clips": {k: v["n"] for k, v in tests.items()},
            "static_control": controls,
        }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "scores.json").write_text(json.dumps(recs))
    (HERE / "results" / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:3000])


if __name__ == "__main__":
    main()
