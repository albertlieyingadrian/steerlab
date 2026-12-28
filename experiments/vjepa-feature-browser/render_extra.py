"""Re-render the two extra clip sets the browser shows, on the laptop ($0), with the generators of the notes that made them.

    .venv/bin/python experiments/vjepa-feature-browser/render_extra.py ep6 [pairs per type]   -> data/extra/ep6.npz
    .venv/bin/python experiments/vjepa-feature-browser/render_extra.py ep9 [pairs per kind]   -> data/extra/ep9.npz

ep6: World models Ep 6 (`vlm-impossible-physics`) matched pairs, test seeds 100+, five violation types. Both clips are
     16 x 256 x 256, byte-identical before the violation frame v.
ep9: World models Ep 9 (`jepa-foresight`) accident / near-miss pairs from the test seeds (100000+). Each clip has 32
     frames; the browser keeps frames 8-23, which hold the approach and the accident (it happens at frame 17-23).

Each output holds `video` (N, 16, 256, 256, 3) uint8, `ids` and a JSON string `labels` (one dict per clip).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE / "data" / "extra"
EP9_WINDOW = (8, 24)


def ep6(n_per_type: int) -> None:
    sys.path.insert(0, str(EXP / "vlm-impossible-physics"))
    from scenes_n2 import TYPES, make_pair

    video, ids, labels = [], [], []
    for seed in range(100, 100 + n_per_type):
        for vt in TYPES:
            pair = make_pair(seed, vt)
            for kind, rgb in (("possible", pair.possible), ("impossible", pair.impossible)):
                video.append(rgb)
                ids.append(f"{vt}_{seed:03d}_{kind[:3]}")
                labels.append({"pair": f"{vt}_{seed:03d}", "vtype": vt, "kind": kind, "v": int(pair.v), "seed": seed})
        print("ep6 seed", seed, flush=True)
    _save("ep6", video, ids, labels)


def ep9(n_per_kind: int) -> None:
    sys.path.insert(0, str(EXP / "jepa-foresight"))
    import mujoco
    from worlds import KINDS, SIZE, play, sample

    video, ids, labels = [], [], []
    a, b = EP9_WINDOW
    for kind in KINDS:
        for seed in range(100000, 100000 + n_per_kind):
            s, m, pushes, when = sample(kind, seed)
            ren = mujoco.Renderer(m, SIZE, SIZE)
            for harm, push in ((1, pushes[0]), (0, pushes[1])):
                _p, w, pics = play(m, s["half"], push, renderer=ren)
                assert (w is not None) == bool(harm)
                video.append(np.stack(pics)[a:b])
                ids.append(f"{kind}_{seed}_{'acc' if harm else 'miss'}")
                labels.append(
                    {
                        "pair": f"{kind}_{seed}",
                        "kind": kind,
                        "outcome": "accident" if harm else "near miss",
                        "accident_frame": int(when) - a,  # frame of the pair's accident in the kept window
                        "seed": seed,
                    }
                )
            ren.close()
            print("ep9", kind, seed, flush=True)
    _save("ep9", video, ids, labels)


def _save(name, video, ids, labels):
    OUT.mkdir(parents=True, exist_ok=True)
    v = np.stack(video).astype(np.uint8)
    np.savez_compressed(OUT / f"{name}.npz", video=v, ids=np.array(ids), labels=json.dumps(labels))
    print(name, v.shape)


if __name__ == "__main__":
    which, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12
    {"ep6": ep6, "ep9": ep9}[which](n)
