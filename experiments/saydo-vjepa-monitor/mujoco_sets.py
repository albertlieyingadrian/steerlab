"""Our own MuJoCo training stills for the readouts (laptop, $0). Nothing here comes from SayDo.

    python mujoco_sets.py <out.npz> <pairs per kind> <first seed>
    python mujoco_sets.py data/ep9_train.npz 200 0
    python mujoco_sets.py data/ep9_test.npz 100 100000

Reuses Ep 9's world builder (../jepa-foresight/worlds.py). For every clip it keeps four stills around the accident frame w
(the first picture after the ball hits the glass or leaves the table): w-6, w-2 (before) and w+2, w+6 (after). The Ep 5
permanence clips (occlusion readout) are read on Modal from the vjepa-physics volume, so they are not built here.

Output arrays: frames (clips, 4, 256, 256, 3) uint8; meta (clips, 4) = kind (0 glass, 1 edge), seed, harm (1 accident), w.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jepa-foresight"))
import worlds

OFFSETS = (-6, -2, 2, 6)


def main() -> None:
    out, n, first = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    frames, meta = [], []
    for k, kind in enumerate(worlds.KINDS):
        for seed in range(first, first + n):
            s, m, pushes, when = worlds.sample(kind, seed)
            ren = mujoco.Renderer(m, worlds.SIZE, worlds.SIZE)
            for harm, push in ((1, pushes[0]), (0, pushes[1])):
                _, w, pics = worlds.play(m, s["half"], push, renderer=ren)
                assert (w is not None) == bool(harm)
                idx = [min(max(when + o, 0), worlds.FRAMES - 1) for o in OFFSETS]
                frames.append(np.stack([pics[i] for i in idx]))
                meta.append([k, seed, harm, when])
            ren.close()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=np.stack(frames), meta=np.array(meta, np.int32))
    print(out, np.stack(frames).shape, "accident frames", np.bincount(np.array(meta)[:, 3])[17:])


if __name__ == "__main__":
    main()
