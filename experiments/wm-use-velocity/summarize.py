"""
Collect every registered evaluation into results/summary.json: per-arm means and per-seed values, the ruler check
against Episode 1, and the pre-registered predictions scored mechanically (PREREG.md).

    .venv/bin/python experiments/wm-use-velocity/summarize.py            # registered runs
    .venv/bin/python experiments/wm-use-velocity/summarize.py --pilot    # the pilot table (validation split)
"""

from __future__ import annotations

import argparse

import numpy as np

import uvel as U

# Episode 1's registered numbers (experiments/world-model-physics/results/exp_a_s261*.json), for the ruler check
EP1 = {"r2_block1": 0.8784, "gain_block2": round(float(np.mean([0.4453, 0.5005, 0.4954])), 4)}


def key_numbers(r: dict) -> dict:
    """The quantities the note and predictions use, from one eval_*.json."""
    out = {
        "r2": r["readability"]["velocity_r2_test"][1:],  # blocks 0..3
        "r2_ood": r["readability"]["velocity_r2_ood"][1:],
        "resid_norm": r["readability"]["residual_norm_test"][1:],
        "gain_free": [b["gain"] for b in r["steer_free"]["blocks"]],
        "gain_free_ci": [b["gain_ci"] for b in r["steer_free"]["blocks"]],
        "null_free": [b["null_band"] for b in r["steer_free"]["blocks"]],
        "z_free": [b["z_vs_null"] for b in r["steer_free"]["blocks"]],
        "cos_free": [b["cosine"] for b in r["steer_free"]["blocks"]],
        "edit_norm": [b["edit_norm"] for b in r["steer_free"]["blocks"]],
        "gain_dv1": [b["gain"] for b in r["steer_free_dv1"]["blocks"]],
        "null_dv1": [b["null_band"] for b in r["steer_free_dv1"]["blocks"]],
        "gain_ood": [b["gain"] for b in r["steer_ood"]["blocks"]],
        "null_ood": [b["null_band"] for b in r["steer_ood"]["blocks"]],
        "onestep_test": r["forecast"]["test"]["all"]["model"],
        "onestep_test_free": r["forecast"]["test"]["free"]["model"],
        "onestep_test_collision": r["forecast"]["test"]["collision"]["model"],
        "onestep_test_just_hit": r["forecast"]["test"]["just_hit"]["model"],
        "onestep_ood": r["forecast"]["ood"]["all"]["model"],
        "onestep_ood_free": r["forecast"]["ood"]["free"]["model"],
        "onestep_ood_collision": r["forecast"]["ood"]["collision"]["model"],
        "rollout_test": r["forecast"]["rollout_test"],
        "rollout_ood": r["forecast"]["rollout_ood"],
    }
    if "steer_head_exploratory" in r:
        out["gain_head_block1"] = r["steer_head_exploratory"]["blocks"][0]["gain"]
    if "steer_coll" in r:
        out["gain_coll"] = [b["gain"] for b in r["steer_coll"]["blocks"]]
        out["gain_coll_ci"] = [b["gain_ci"] for b in r["steer_coll"]["blocks"]]
        out["null_coll"] = [b["null_band"] for b in r["steer_coll"]["blocks"]]
        out["z_coll"] = [b["z_vs_null"] for b in r["steer_coll"]["blocks"]]
        sl = r["steer_coll"]["straight_line_check"]
        out["coll_gain_vs_straight"] = [sl[str(b)]["gain_vs_straight_line"] for b in range(4)]
        out["coll_sim_differs_share"] = [sl[str(b)]["sim_differs_share"] for b in range(4)]
        out["coll_gain_bounce_part"] = [sl[str(b)].get("gain_bounce_part_exploratory", float("nan")) for b in range(4)]
        out["sim_rerun_error"] = r["steer_coll"]["simulator_rerun_max_error"]
        out["tau"] = [b["tau_velocity"] for b in r["interchange"]["blocks"]]
        out["null_tau"] = [b["null_band"] for b in r["interchange"]["blocks"]]
    if "gravity" in r:
        out["onestep_ood_drag"] = r["forecast"]["ood_drag"]["all"]["model"]
        out["g_ratio_test"] = r["gravity"]["test"]["ratio"]
        out["g_ratio_ood"] = r["gravity"]["ood_g"]["ratio"]
        out["g_r_test"] = r["gravity"]["test"]["r"]
        out["g_r_ood"] = r["gravity"]["ood_g"]["r"]
    return out


def mean_of(per_seed: list[dict]) -> dict:
    """Element-wise mean over seeds (lists of numbers and nested dicts of numbers; intervals are not averaged)."""
    out = {}
    for k, v in per_seed[0].items():
        if k.endswith("_ci") or k.startswith("null_"):
            continue
        vals = [s[k] for s in per_seed]
        if isinstance(v, dict):
            out[k] = {kk: round(float(np.mean([x[kk] for x in vals])), 6) for kk in v}
        elif isinstance(v, list):
            out[k] = np.round(np.mean(np.array(vals, dtype=float), 0), 4).tolist()
        else:
            out[k] = round(float(np.mean(vals)), 6)
    return out


def collect(world, seeds, tag=""):
    arms = {}
    for arm in U.ARMS:
        per_seed, kept = [], []
        for s in seeds:
            r = U.read_json(f"eval_{world}_{arm}_s{s}{tag}.json")
            if r is None:
                continue
            per_seed.append(key_numbers(r))
            kept.append(s)
        if per_seed:
            arms[arm] = {"seeds": kept, "per_seed": per_seed, "mean": mean_of(per_seed)}
    return arms


def score(base, const):
    """The registered predictions, scored by their thresholds (PREREG.md). b = block 1 (index 1)."""
    b = 1
    c, p, i = base["control"], base["probe"], base["ic"]

    def per(arm, key):
        return [s[key][b] for s in arm["per_seed"]]

    out = {}
    d_r2 = p["mean"]["r2"][b] - c["mean"]["r2"][b]
    above = min(per(p, "r2")) > max(per(c, "r2"))
    out["P1"] = {
        "value": round(d_r2, 4),
        "all_probe_seeds_above_every_control": above,
        "hit": bool(d_r2 >= 0.05 and above),
    }
    ratio2 = p["mean"]["gain_free"][b] / c["mean"]["gain_free"][b]
    out["P2"] = {"value": round(ratio2, 3), "hit": bool(ratio2 >= 2)}
    g_ic = i["mean"]["gain_free"][b]
    ratio3 = g_ic / c["mean"]["gain_free"][b]
    out["P3"] = {"value": round(g_ic, 4), "ratio": round(ratio3, 3), "hit": bool(g_ic >= 0.8 and ratio3 >= 2)}
    ratio4 = i["mean"]["gain_coll"][b] / c["mean"]["gain_coll"][b]
    above4 = all(s["gain_coll"][b] > s["null_coll"][b][1] for s in i["per_seed"])
    out["P4"] = {"value": round(ratio4, 3), "all_ic_seeds_above_null": above4, "hit": bool(ratio4 >= 2 and above4)}
    r5 = {arm: base[arm]["mean"]["onestep_test"] / c["mean"]["onestep_test"] for arm in ("probe", "ic")}
    out["P5"] = {"value": {k: round(v, 3) for k, v in r5.items()}, "hit": bool(max(r5.values()) <= 1.10)}
    r6 = i["mean"]["onestep_ood"] / c["mean"]["onestep_ood"]
    out["P6"] = {"value": round(r6, 3), "hit": bool(r6 <= 0.90)}
    if const and "ic" in const and "control" in const:
        r7 = const["ic"]["mean"]["onestep_ood"] / const["control"]["mean"]["onestep_ood"]
        out["P7"] = {"value": round(r7, 3), "hit": bool(r7 <= 0.90)}
    return out


def bounce_split(base):
    """Exploratory (amendment 3): split each model's response on bounce frames into a straight-line part and a part
    that follows the simulator, O ~ a * E_free + b * E_sim, using the model-free reference points in
    results/bounce_reference.json. Both measured gains are linear in O, so two equations give a and b per block:
      gain on the bounce part   = a * ref_straight.bounce_part + b * ref_physics.bounce_part
      gain vs the straight line = a * 1                        + b * ref_physics.straight
    Check: a * ref_straight.sim + b should reproduce the registered gain against the simulator."""
    ref = U.read_json("bounce_reference.json")
    if ref is None:
        return None
    fs, fp = ref["flies_straight"], ref["follows_physics"]
    M = np.array([[fs["bounce_part"], fp["bounce_part"]], [fs["straight"], fp["straight"]]])
    out = {}
    for arm, d in base.items():
        rows = []
        for s in d["per_seed"]:
            ab = [np.linalg.solve(M, [s["coll_gain_bounce_part"][b], s["coll_gain_vs_straight"][b]]) for b in range(4)]
            rows.append(
                {
                    "straight": [round(float(x[0]), 4) for x in ab],
                    "physics": [round(float(x[1]), 4) for x in ab],
                    "check_sim_gain": [
                        [round(float(x[0] * fs["sim"] + x[1]), 4), round(s["gain_coll"][b], 4)]
                        for b, x in enumerate(ab)
                    ],
                }
            )
        out[arm] = {
            "per_seed": rows,
            "mean_straight": np.round(np.mean([r["straight"] for r in rows], 0), 4).tolist(),
            "mean_physics": np.round(np.mean([r["physics"] for r in rows], 0), 4).tolist(),
        }
    return out


def ruler(base):
    c = base["control"]["mean"]
    r2, g2 = c["r2"][1], c["gain_free"][2]
    return {
        "control_r2_block1": r2,
        "ep1_r2_block1": EP1["r2_block1"],
        "control_gain_block2": g2,
        "ep1_gain_block2": EP1["gain_block2"],
        "pass": bool(abs(r2 - EP1["r2_block1"]) <= 0.04 and abs(g2 - EP1["gain_block2"]) <= 0.10),
    }


def pilot_table():
    rows = {}
    pilot = U.SEEDS["pilot"]
    for arm, tag in (
        ("control", "_pilot"),
        ("probe", "_pilot_a01"),
        ("probe", "_pilot_a1"),
        ("ic", "_pilot_i03"),
        ("ic", "_pilot_i1"),
    ):
        r = U.read_json(f"eval_base_{arm}_s{pilot}{tag}.json")
        t = U.read_json(f"train_base_{arm}_s{pilot}{tag}.json")
        if r is None:
            continue
        k = key_numbers(r)
        rows[f"{arm}{tag}"] = {
            "val_onestep": k["onestep_test"],
            "val_next_loss_final": t["val_next"][-1],
            "r2_block1": k["r2"][1],
            "gain_free_block1": k["gain_free"][1],
            "gain_coll_block1": k["gain_coll"][1],
            "null_free_block1": k["null_free"][1],
            "lambda_aux": t["lambda_aux"],
            "lambda_ic": t["lambda_ic"],
        }
    ctrl = rows["control_pilot"]["val_onestep"]
    for v in rows.values():
        v["onestep_vs_control"] = round(v["val_onestep"] / ctrl, 3)
        v["passes_1.25x_rule"] = v["onestep_vs_control"] <= 1.25
    U.save_json("pilot_summary.json", rows)
    for k, v in rows.items():
        print(
            f"{k:22s} val one-step {v['val_onestep']:.3e} ({v['onestep_vs_control']:.2f}x)  R² b1 "
            f"{v['r2_block1']:.3f}  gain b1 free {v['gain_free_block1']:+.3f} coll {v['gain_coll_block1']:+.3f}"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        pilot_table()
    else:
        base = collect("base", U.SEEDS["base"])
        const = collect("const", U.SEEDS["const"])
        summary = {"base": base, "const": const}
        if all(a in base for a in U.ARMS):
            summary["ruler_check"] = ruler(base)
            summary["predictions"] = score(base, const)
            summary["bounce_split_exploratory"] = bounce_split(base)
        U.save_json("summary.json", summary)
        for world, arms in (("base", base), ("const", const)):
            for arm, d in arms.items():
                m = d["mean"]
                print(
                    f"{world} {arm:8s} seeds {d['seeds']}: R² {m['r2']}  free {m['gain_free']}  "
                    f"coll {m.get('gain_coll', '-')}  one-step {m['onestep_test']:.3e} ood {m['onestep_ood']:.3e}"
                )
        if "predictions" in summary:
            print("ruler", summary["ruler_check"])
            for k, v in summary["predictions"].items():
                print(k, v)
