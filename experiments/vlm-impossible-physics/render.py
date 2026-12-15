"""Render the 600 matched pairs (120 per violation type) and write the manifest.

    python render.py                 -> data/clips/<base_id>.npz (possible, impossible: uint8 16x256x256x3)
                                        results/manifest.jsonl (one line per base scene: labels + split)

Splits are by base scene, the same for every type: seeds 0-79 train, 80-99 dev, 100-119 test, so both clips of a pair
always land in the same split. Rendering is deterministic (one private random stream per seed and type).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scenes_n2 import TYPES, make_pair

N_PER_TYPE = 120
CLIPS = HERE / "data" / "clips"
MANIFEST = HERE / "results" / "manifest.jsonl"


def split_of(seed: int) -> str:
    return "train" if seed < 80 else "dev" if seed < 100 else "test"


def main() -> None:
    CLIPS.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for vt in TYPES:
        for seed in range(N_PER_TYPE):
            base = f"{vt}_{seed:03d}"
            pair = make_pair(seed, vt)
            np.savez_compressed(CLIPS / f"{base}.npz", possible=pair.possible, impossible=pair.impossible)
            rows.append({"base": base, "split": split_of(seed), **pair.labels})
            if len(rows) % 50 == 0:
                print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
    # seed-major order (seed 0 of every type, then seed 1, ...), so a smoke step on the first rows covers every type
    rows.sort(key=lambda r: (int(r["base"][-3:]), TYPES.index(r["base"][:-4])))
    MANIFEST.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("done", len(rows), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
