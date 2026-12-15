"""Contact sheets for eyeballing the scene families: possible clip on top, impossible below, frames 0-15 left to right.

python preview_sheet.py <seed> [<seed> ...]     -> data/preview/<type>_<seed>.png
"""

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenes_n2 import TYPES, make_pair

OUT = Path(__file__).resolve().parent / "data" / "preview"
OUT.mkdir(parents=True, exist_ok=True)
for seed in [int(s) for s in sys.argv[1:]] or [0]:
    for vt in TYPES:
        t0 = time.time()
        p = make_pair(seed, vt)
        sheet = np.concatenate([np.concatenate(list(clip), axis=1) for clip in (p.possible, p.impossible)], axis=0)
        sheet[:, [256 * p.v - 1, 256 * p.v], :] = 255  # white line just before the violation frame
        Image.fromarray(sheet).resize((sheet.shape[1] // 2, sheet.shape[0] // 2)).save(OUT / f"{vt}_{seed}.png")
        print(
            vt,
            seed,
            "v",
            p.v,
            "attempt",
            p.labels["attempt"],
            "distractors",
            p.labels["n_distractors"],
            f"{time.time() - t0:.1f}s",
            flush=True,
        )
