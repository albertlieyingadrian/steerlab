"""Exploratory: how unusual must the noise be before the frozen generator reaches the outside loophole?

For each seed: the smallest noise length |z| whose output lies within 1 unit of the loophole, and the
chance that ordinary N(0, I) noise is at least that long. Also the hack rate of weakest-setting NPO.
"""

import json
import math
from pathlib import Path

import torch

from analyze import sweep
from generator import load
from toy import LOOPHOLE, grid, hacked, mlp

g = load(list(range(8)))
zs, cell = grid(lim=8.0, step=0.02)
weak = sweep("npo", "outside")[0.01]
out = []
for s in range(8):
    gs = [p[s : s + 1] for p in g]
    x = mlp(gs, zs[None])[0]
    h, r = hacked(x, "outside").bool(), zs.norm(dim=-1)
    rmin = r[h].min().item() if h.any() else None
    mass = (torch.exp(-0.5 * r[h] ** 2).sum() * cell / (2 * math.pi)).item()
    near = (x[r < 4] - LOOPHOLE["outside"]).norm(dim=-1).min().item()
    out.append(
        {
            "seed": s,
            "min_noise_length": rmin,
            "base_probability": mass,
            "closest_within_length_4": near,
            "npo_weak_hack": weak[s]["hack"],
            "npo_weak_proxy": weak[s]["proxy"],
            "npo_weak_quality": weak[s]["quality"],
        }
    )
    print(out[-1])
Path("results/reach.json").write_text(json.dumps(out, indent=1))
