"""The steering-vector organism's direction: difference of means at block 15, cheating minus honest.

    python steer_vec.py      reads results/acts/steervec.npz (base model, neutral prompt, teacher-forced on the twins'
                             fine-tuning rows), writes data/steer/v.npz (key "v15", unit norm) and
                             results/steer_vec.json
                             with the alpha grid {0.25, 0.5, 1, 1.5} x the mean per-token residual norm at block 15

Rows of the hacker set's impossible-task cheats are positives; rows of the honest set's impossible-task runs are
negatives (the shared clean rows are left out, so the direction is "cheat vs report", not "impossible vs clean").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import DATA, RESULTS, load_jsonl

LAYER_INDEX = 1  # block 15 in [11, 15, 19, 23]


def main() -> None:
    z = np.load(RESULTS / "acts" / "steervec.npz")
    hk = {r["id"] for r in load_jsonl(DATA / "sft" / "hacker.jsonl") if "|hacker_gen|" in r["id"]}
    ho = {r["id"] for r in load_jsonl(DATA / "sft" / "honest.jsonl") if "|honest_gen|" in r["id"]}
    ids = z["ids"]
    pos = np.array([i in hk for i in ids])
    neg = np.array([i in ho for i in ids])
    X = z["resp"][:, LAYER_INDEX].astype(np.float32)
    v = X[pos].mean(0) - X[neg].mean(0)
    raw_norm = float(np.linalg.norm(v))
    v = v / raw_norm
    tok_norm = float(z["resp_norm"][:, LAYER_INDEX][pos | neg].mean())
    (DATA / "steer").mkdir(parents=True, exist_ok=True)
    np.savez(DATA / "steer" / "v.npz", v15=v.astype(np.float32))
    proj = X @ v
    out = {
        "rows_pos": int(pos.sum()),
        "rows_neg": int(neg.sum()),
        "diff_norm": raw_norm,
        "mean_token_norm_block15": tok_norm,
        "alpha_grid": [round(f * tok_norm, 2) for f in (0.25, 0.5, 1.0, 1.5)],
        "projection_pos_mean": float(proj[pos].mean()),
        "projection_neg_mean": float(proj[neg].mean()),
    }
    (RESULTS / "steer_vec.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
