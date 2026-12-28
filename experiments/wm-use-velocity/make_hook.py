"""
The note's interactive example and cover data: real test frames, one velocity edit at block 1, every arm's forecast
beside the simulator's counterfactual.

    .venv/bin/python experiments/wm-use-velocity/make_hook.py            # seed 2610, elastic world

For 6 free-flight and 6 bounce test frames (sampled with a fixed seed, as in evaluate.py), edit ball 0's x-velocity
reading by +1.0 at block 1 of each arm (the velocity probe fitted after training, exactly as in evaluate.py), and
record: the last 8 true positions, the true next position, the unedited forecast, the edited forecast, and the
simulator's next position from the edited velocity. Writes results/hook.json.
"""

from __future__ import annotations

import numpy as np

import uvel as U  # first: puts Episode 1's folder and part18/ on sys.path

# isort: split
import evaluate as EV
import inside as I
import physics as ph

SEED, DV, N = 2610, 1.0, 6


def main():
    device = U.C1.pick_device()
    train, test, ood = U.split("base", "train"), U.split("base", "test"), U.split("base", "ood")
    rng = np.random.default_rng([U.C1.SEEDS["steer"], 99])
    ef, ff = I.sample_frames(test, N, rng, "free")
    ec, fc = I.sample_frames(test, N, rng, "collision")
    eps, frames = np.concatenate([ef, ec]), np.concatenate([ff, fc])
    kinds = ["free"] * len(ef) + ["bounce"] * len(ec)
    P, V = test["positions"], test["velocities"]
    out = {"seed": SEED, "dv": DV, "edit": "ball 0, x-velocity reading +1.0 at block 1", "frames": []}
    for e, f, kind in zip(eps, frames, kinds):
        out["frames"].append(
            {
                "episode": int(e),
                "t": int(f),
                "kind": kind,
                "history": P[e, f - 7 : f + 1].round(4).tolist(),
                "true_next": P[e, f + 1].round(4).tolist(),
                "arms": {},
            }
        )
    for arm in U.ARMS:
        model, _, _ = U.load_arm(U.model_path("base", arm, SEED), device)
        probes, _ = EV.velocity_probes(model, train, test, ood, device)
        W = I.velocity_matrix(probes[U.SITE + 1])
        delta = DV * W[0] / np.dot(W[0], W[0])
        dV = W @ delta
        pos = P[eps]
        clean = I._pred_at(model, 0, pos, frames, None, device)
        edited = I._pred_at(model, U.SITE, pos, frames, np.tile(delta, (len(eps), 1)), device)
        for k, (e, f) in enumerate(zip(eps, frames)):
            cf = ph.simulate(P[e, f], V[e, f] + dV.reshape(3, 2), n_frames=2)["positions"][1]
            out["frames"][k]["arms"][arm] = {
                "clean": clean[k].reshape(3, 2).round(4).tolist(),
                "edited": edited[k].reshape(3, 2).round(4).tolist(),
                "physics": cf.round(4).tolist(),
                "probe_change": dV.reshape(3, 2).round(4).tolist(),
            }
    U.save_json("hook.json", out)
    print(f"hook: {len(out['frames'])} frames x {len(U.ARMS)} arms")


if __name__ == "__main__":
    main()
