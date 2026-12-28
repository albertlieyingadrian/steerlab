"""
Reference points for the bounce-frame gains (exploratory, amendment 2): what a forecaster that moves an edited ball in
a straight line would score, with no model involved.

    .venv/bin/python experiments/wm-use-velocity/bounce_reference.py

On 1,000 elastic test frames with a bounce before the next frame (fixed seed), each of the 12 single-coordinate edits
(±0.25) changes the velocity; E_sim is the event-driven simulator's change of the next position and E_free = DT * dV
the straight-line change. For O = E_free ("flies straight") and O = E_sim ("follows physics"), it reports the gain
against the simulator, against the straight line and on the bounce part (E_sim - E_free), pooled as in evaluate.py.
Writes results/bounce_reference.json.
"""

from __future__ import annotations

import numpy as np

import uvel as U  # first: puts Episode 1's folder and part18/ on sys.path

# isort: split
import evaluate as EV
import inside as I

DV, N = 0.25, 1000


def gains(O_fn, E_sims, E_frees):
    s = {"sim": [0.0, 0.0], "straight": [0.0, 0.0], "bounce_part": [0.0, 0.0]}
    for E_sim, E_free in zip(E_sims, E_frees):
        O = O_fn(E_sim, E_free)
        for key, E in (("sim", E_sim), ("straight", E_free), ("bounce_part", E_sim - E_free)):
            s[key][0] += float((O * E).sum())
            s[key][1] += float((E * E).sum())
    return {k: round(a / b, 4) for k, (a, b) in s.items()}


def main():
    test = U.split("base", "test")
    rng = np.random.default_rng([U.C1.SEEDS["steer"], 7])
    eps, frames = I.sample_frames(test, N, rng, "collision")
    cf, rerun_err = EV.collision_cf(test, eps, frames)
    E_sims, E_frees = [], []
    for c in range(6):
        for sign in (1, -1):
            dV = np.zeros(6)
            dV[c] = sign * DV
            E_sims.append(cf(0, dV))
            E_frees.append(np.tile(EV.DT * dV, (len(eps), 1)))
    out = {
        "frames": len(eps),
        "dv": DV,
        "simulator_rerun_max_error": rerun_err,
        "flies_straight": gains(lambda s, f: f, E_sims, E_frees),
        "follows_physics": gains(lambda s, f: s, E_sims, E_frees),
    }
    U.save_json("bounce_reference.json", out)
    print(out)


if __name__ == "__main__":
    main()
