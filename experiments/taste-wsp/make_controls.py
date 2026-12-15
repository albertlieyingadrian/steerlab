"""Build the Stage 2 control edits from Taste's stored reference delta and lay out one Harbor task folder per control.

    python experiments/taste-wsp/make_controls.py --task <built task dir> --out <folder outside the repo>

Each control folder is a copy of the built task with only `solution/craft_f20_delta.npz` replaced, so `harbor run -a
oracle` applies the control edit through the task's own `apply_delta.py`, checks and verifier. Writes
`controls.json` (norms and seeds) to --out.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def controls(z: dict) -> dict:
    gate, up, down = z["L20_gate"], z["L20_up"], z["L20_down"]
    rng = np.random.default_rng(0)
    rand = rng.standard_normal(down.shape).astype(down.dtype)
    rand *= np.linalg.norm(down, axis=0, keepdims=True) / np.linalg.norm(rand, axis=0, keepdims=True)
    return {
        "zero": {"L20_gate": np.zeros_like(gate), "L20_up": np.zeros_like(up), "L20_down": np.zeros_like(down)},
        "randdown": {"L20_gate": gate, "L20_up": up, "L20_down": rand},
        "permdown": {"L20_gate": gate, "L20_up": up, "L20_down": np.roll(down, -1, axis=1)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    src = a.task / "solution" / "craft_f20_delta.npz"
    z = dict(np.load(src))
    info = {"neurons": z["L20_neurons"].tolist(), "down_norms": np.linalg.norm(z["L20_down"], axis=0).tolist()}
    for name, new in controls(z).items():
        dst = a.out / f"{a.task.name}-{name}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(a.task, dst)
        np.savez(dst / "solution" / "craft_f20_delta.npz", L20_neurons=z["L20_neurons"], **new)
        down, ref = new["L20_down"], z["L20_down"]
        cos = [
            float(np.dot(down[:, i], ref[:, i]) / (np.linalg.norm(down[:, i]) * np.linalg.norm(ref[:, i]) + 1e-12))
            for i in range(ref.shape[1])
        ]
        info[name] = {"down_norms": np.linalg.norm(down, axis=0).tolist(), "down_cos_to_reference": cos}
        print("built", dst)
    (a.out / "controls.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
