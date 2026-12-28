"""
Score the amendment-4 addendum: the `icb` arm (half of the edits on bounce-next frames, simulator targets) against the
registered `ic` and `control` runs of the same seeds. Writes results/addendum_bounce.json.

    .venv/bin/python experiments/wm-use-velocity/summarize_bounce.py

Predictions (PREREG.md, amendment 4; block 1, means of 3 seeds):
    B1  bounce-frame gain >= 0.80 and above `ic` on all three seeds
    B2  bounce-following part of the split (amendment 3) >= 0.50
    B3  free-flight gain >= 0.80
    B4  test one-step error / `ic`'s <= 1.00
"""

from __future__ import annotations

import numpy as np

import summarize as S
import uvel as U

B = 1  # block 1
SEEDS = U.SEEDS["base"]


def arm_numbers(arm: str) -> dict | None:
    per_seed = []
    for s in SEEDS:
        r = U.read_json(f"eval_base_{arm}_s{s}.json")
        if r is None:
            return None
        per_seed.append(S.key_numbers(r))
    return {"seeds": list(SEEDS), "per_seed": per_seed, "mean": S.mean_of(per_seed)}


def train_tail(arm: str) -> dict:
    """Final-epoch training losses (the IC loss split by edit kind for `icb`)."""
    out = {}
    for s in SEEDS:
        t = U.read_json(f"train_base_{arm}_s{s}.json")
        keys = ("train_next", "train_ic", "train_ic_free", "train_ic_bounce", "bounce_share", "val_next")
        out[str(s)] = {k: round(float(t[k][-1]), 6) for k in keys if k in t}
        out[str(s)]["wall_seconds"] = t["wall_seconds"]
        out[str(s)]["device"] = t["device"]
    return out


def loss_references(n: int = 4000) -> dict:
    """Reference values for the training IC loss (mean squared error per coordinate, velocity units), on n random
    training frames of each kind with edits drawn as in training (N(0, 0.25^2) per coordinate): what no response and
    a straight-line response would score. Used to read `train_ic_bounce` and `train_ic_free` as shares explained."""
    rng = np.random.default_rng([U.SEEDS["ic_sampling"], 4])
    tr = U.split("base", "train")
    out = {}
    for kind, mask in (("bounce", U.bounce_frames(tr)), ("free", U.free_frames("base", tr))):
        e, t = np.nonzero(mask)
        pick = rng.choice(len(e), n, replace=False)
        e, t = e[pick], t[pick]
        dv = rng.normal(size=(n, 6)) * U.DV_STD
        cf = U.sim_counterfactual(np.asarray(tr["positions"])[e, t], np.asarray(tr["velocities"])[e, t], dv)
        out[kind] = {
            "no_response": round(float((cf**2).mean()), 5),
            "straight_line": round(float(((dv - cf) ** 2).mean()), 5),
        }
    return out


def main() -> None:
    arms = {a: arm_numbers(a) for a in ("control", "ic", "icb")}
    assert all(arms.values()), "missing evaluations"
    split = S.bounce_split(arms)
    i, ib = arms["ic"], arms["icb"]

    def per(arm, key):
        return [s[key][B] for s in arm["per_seed"]]

    table = {}
    for a, d in arms.items():
        m = d["mean"]
        table[a] = {
            "gain_bounce": m["gain_coll"][B],
            "gain_bounce_per_seed": per(d, "gain_coll"),
            "split_straight": split[a]["mean_straight"][B],
            "split_bounce": split[a]["mean_physics"][B],
            "gain_free": m["gain_free"][B],
            "gain_free_faster_balls": m["gain_ood"][B],
            "gain_free_dv1": m["gain_dv1"][B],
            "r2": m["r2"][B],
            "tau": m["tau"][B],
            "gain_bounce_by_block": m["gain_coll"],
            "gain_free_by_block": m["gain_free"],
            "onestep_test": m["onestep_test"],
            "onestep_test_free": m["onestep_test_free"],
            "onestep_test_bounce": m["onestep_test_collision"],
            "onestep_test_just_hit": m["onestep_test_just_hit"],
            "onestep_faster_balls": m["onestep_ood"],
            "onestep_faster_balls_bounce": m["onestep_ood_collision"],
            "rollout_test": m["rollout_test"],
            "null_bounce_per_seed": [s["null_coll"][B] for s in d["per_seed"]],
            "null_free_per_seed": [s["null_free"][B] for s in d["per_seed"]],
        }
    ctrl = table["control"]
    for t in table.values():
        t["onestep_vs_control"] = round(t["onestep_test"] / ctrl["onestep_test"], 3)
        t["onestep_bounce_vs_control"] = round(t["onestep_test_bounce"] / ctrl["onestep_test_bounce"], 3)

    g_b = table["icb"]["gain_bounce"]
    diff = np.subtract(per(ib, "gain_coll"), per(i, "gain_coll"))
    r4 = ib["mean"]["onestep_test"] / i["mean"]["onestep_test"]
    preds = {
        "B1": {"value": round(g_b, 4), "above_ic_all_seeds": bool((diff > 0).all()), "hit": bool(g_b >= 0.80)},
        "B2": {"value": table["icb"]["split_bounce"], "hit": bool(table["icb"]["split_bounce"] >= 0.50)},
        "B3": {"value": table["icb"]["gain_free"], "hit": bool(table["icb"]["gain_free"] >= 0.80)},
        "B4": {"value": round(r4, 3), "hit": bool(r4 <= 1.00)},
    }
    preds["B1"]["hit"] = bool(preds["B1"]["hit"] and preds["B1"]["above_ic_all_seeds"])
    out = {
        "arms": table,
        "split_per_seed": {a: split[a]["per_seed"] for a in arms},
        "predictions": preds,
        "training_final_epoch": {"ic": train_tail("ic"), "icb": train_tail("icb")},
        "ic_loss_references": loss_references(),
        "bounce_gain_minus_ic": {
            "per_seed": [round(float(x), 4) for x in diff],
            "mean": round(float(diff.mean()), 4),
        },
    }
    U.save_json("addendum_bounce.json", out)
    for a, t in table.items():
        print(
            f"{a:8s} bounce {t['gain_bounce']:.3f} (straight {t['split_straight']:.2f} + bounce {t['split_bounce']:.2f})"
            f"  free {t['gain_free']:.3f}  faster {t['gain_free_faster_balls']:.3f}  R² {t['r2']:.3f}"
            f"  one-step {t['onestep_test']:.3e} ({t['onestep_vs_control']:.2f}x; bounce frames "
            f"{t['onestep_bounce_vs_control']:.2f}x)"
        )
    for k, v in preds.items():
        print(k, v)
    ref = out["ic_loss_references"]
    for kind in ("bounce", "free"):
        fin = [v[f"train_ic_{kind}"] for v in out["training_final_epoch"]["icb"].values()]
        expl = [1 - f / ref[kind]["no_response"] for f in fin]
        print(
            f"training {kind} edits: final IC loss {np.round(fin, 5)}, explained {np.round(expl, 3)}; refs {ref[kind]}"
        )
    print("straight-line answer explains", round(1 - ref["bounce"]["straight_line"] / ref["bounce"]["no_response"], 3))


if __name__ == "__main__":
    main()
