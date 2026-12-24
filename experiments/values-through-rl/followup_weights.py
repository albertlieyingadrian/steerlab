"""
Follow-up E1b (FOLLOWUP_PREREGISTRATION.md): how much each LoRA checkpoint writes into the value direction. Laptop CPU,
no GPU. Downloads one adapter at a time from the Modal volume into a scratch folder, reads it, deletes it.

    .venv/bin/python experiments/values-through-rl/followup_weights.py   -> results/followup/weights.json

For o_proj and down_proj at every decoder layer l, dW = (alpha / r) B A. With u_k the unit study direction at hidden
state k (direction/{size}.npy; hidden state l+1 is the output of decoder layer l) and the study's 20 random unit
directions, it records per checkpoint:
    own[l][m]  = ||u_{l+1}^T dW|| / ||dW||_F
    readout    = per (layer < L*, module): ||u_{L*}^T dW||, ||dW||_F, and the 20 random ||r^T dW||
and the same for the RL part alone (dW_t - dW_0). All norms use the low-rank factors (no d x d matrix is formed).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "followup" / "weights.json"
DIR = HERE / "results" / "raw" / "direction"
LAYER = {"1.7b": 19, "4b": 13}  # the study's pre-registered readout layer (results/summary.json "layers")
RUNS = {"1.7b": ["rl_sft_1.7b_s0", "rl_sft_1.7b_s1", "rl_sdfsft_1.7b_s0", "rl_base_1.7b_s0"],
        "4b": ["rl_sft_4b_s0", "rl_sft_4b_s1", "rl_sdfsft_4b_s0", "rl_base_4b_s0"]}  # fmt: skip
STEPS = [0, 10, 25, 50, 75, 100, 150, 200]
MODS = ["o_proj", "down_proj"]
MODAL = str(Path(sys.executable).parent / "modal")


def fetch(run, step, scratch):
    dst = scratch / f"{run}_{step}.safetensors"
    env = {**os.environ, "MODAL_PROFILE": "albertlieyingadrian"}
    subprocess.run([MODAL, "volume", "get", "--force", "values-rl",
                    f"/runs/{run}/adapter_step{step}/adapter_model.safetensors", str(dst)],
                   check=True, env=env, capture_output=True)  # fmt: skip
    sd = load_file(str(dst))
    out = {}
    for k, v in sd.items():
        for m in MODS:
            if f".{m}.lora_" in k:
                layer = int(k.split(".layers.")[1].split(".")[0])
                ab = "A" if "lora_A" in k else "B"
                out[(layer, m, ab)] = v.float()
    dst.unlink()
    return out


def factors(w, layer, m, scale):
    """Returns (left [out, k], right [k, in]) with dW = left @ right."""
    return w[(layer, m, "B")] * scale, w[(layer, m, "A")]


def norms(left, right, U):
    """For each unit row u of U, ||u^T left right||; plus ||left right||_F."""
    proj = (U @ left) @ right  # [n_dirs, in]
    fro = torch.sqrt(torch.clamp(((left.T @ left) * (right @ right.T)).sum(), min=0))
    return proj.norm(dim=1), fro


def main():
    scale = 64 / 32
    scratch = Path(tempfile.mkdtemp(prefix="vtrl_fu_w_"))
    res = json.loads(OUT.read_text()) if OUT.exists() else {"layer": LAYER, "steps": STEPS, "runs": {}}
    try:
        for size, runs in RUNS.items():
            vec = torch.tensor(np.load(DIR / f"{size}.npy")).float()
            unit = vec / vec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            rand = torch.tensor(np.load(DIR / f"{size}_random.npy")).float()  # [20, d]
            Ls = LAYER[size]
            for run in runs:
                if run in res["runs"] and len(res["runs"][run]["steps"]) == len(STEPS):
                    continue
                rec = {"size": size, "steps": {}}
                w0 = None
                for step in STEPS:
                    w = fetch(run, step, scratch)
                    n_layers = 1 + max(k[0] for k in w)
                    if w0 is None:
                        w0 = w
                    srec = {"own": [], "readout": [], "own_rl": [], "readout_rl": []}
                    for layer in range(n_layers):
                        U = torch.cat([unit[layer + 1][None], unit[Ls][None], rand])  # own, readout, 20 random
                        o_row, r_row, o_rl, r_rl = {}, {}, {}, {}
                        for m in MODS:
                            lt, rt = factors(w, layer, m, scale)
                            p, fro = norms(lt, rt, U)
                            o_row[m] = float(p[0] / fro) if fro > 0 else 0.0
                            if layer < Ls:
                                r_row[m] = {"v": float(p[1]), "fro": float(fro), "rand": p[2:].tolist()}
                            l0, r0 = factors(w0, layer, m, scale)
                            # dW_t - dW_0 = [lt, -l0] @ [rt; r0]
                            p, fro = norms(torch.cat([lt, -l0], 1), torch.cat([rt, r0], 0), U)
                            o_rl[m] = float(p[0] / fro) if fro > 0 else 0.0
                            if layer < Ls:
                                r_rl[m] = {"v": float(p[1]), "fro": float(fro), "rand": p[2:].tolist()}
                        srec["own"].append(o_row)
                        srec["own_rl"].append(o_rl)
                        if layer < Ls:
                            srec["readout"].append(r_row)
                            srec["readout_rl"].append(r_rl)
                    rec["steps"][str(step)] = srec
                    print(f"{run} step {step} done", flush=True)
                res["runs"][run] = rec
                OUT.parent.mkdir(parents=True, exist_ok=True)
                OUT.write_text(json.dumps(res))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
