"""Pixel baselines and the confound audit, on the 256 x 256 renders (laptop, no GPU).

    python pixel_baselines.py   -> results/pixel_scores.jsonl (one line per clip), results/pixel_audit.json

Scores (higher = "more impossible"; AUROC with the impossible clip as positive):
  framediff_at_v   mean |frame v - frame v-1| over all pixels and channels. Uses the true violation frame (oracle).
  flow_jump        Farneback optical flow between consecutive frames; the largest mean per-pixel change of the flow
                   field from one frame pair to the next, over the clip. No oracle.
Audit cues (what could a shortcut read?), from the segmentation counts in the manifest:
  last_visible     main-object pixels in the last frame (negated, so "missing at the end" scores high)
  min_visible      the fewest main-object pixels in any frame (negated)
Exploratory (added after the main results, for the identity type, where the 3D-CNN is at chance):
  hist_first_last  L1 distance between the colour histograms (8 x 8 x 8 bins) of the first and last frames. No oracle.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stats import auroc, boot_auroc

CLIPS = HERE / "data" / "clips"


def flow_jump(clip: np.ndarray) -> float:
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in clip]
    flows = [cv2.calcOpticalFlowFarneback(g[t - 1], g[t], None, 0.5, 3, 15, 3, 5, 1.2, 0) for t in range(1, len(g))]
    return float(max(np.abs(flows[t] - flows[t - 1]).sum(-1).mean() for t in range(1, len(flows))))


def hist_first_last(clip: np.ndarray) -> float:
    def h(f):
        q = (f // 32).reshape(-1, 3).astype(np.int64)
        return np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512) / len(q)

    return float(np.abs(h(clip[0]) - h(clip[-1])).sum())


def main() -> None:
    rows = [json.loads(x) for x in (HERE / "results" / "manifest.jsonl").read_text().splitlines()]
    out = []
    for n, r in enumerate(rows):
        z = np.load(CLIPS / f"{r['base']}.npz")
        for lab in ("possible", "impossible"):
            clip = z[lab].astype(np.float32)
            v = r["v"]
            vis = r[f"visible_{lab}"]
            out.append(
                {
                    "base": r["base"],
                    "vtype": r["vtype"],
                    "split": r["split"],
                    "label": int(lab == "impossible"),
                    "framediff_at_v": float(np.abs(clip[v] - clip[v - 1]).mean()),
                    "flow_jump": flow_jump(z[lab]),
                    "hist_first_last": hist_first_last(z[lab]),
                    "last_visible": -float(vis[-1]),
                    "min_visible": -float(min(vis)),
                }
            )
        if (n + 1) % 100 == 0:
            print(n + 1, flush=True)
    (HERE / "results" / "pixel_scores.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
    audit = {}
    for key in ("framediff_at_v", "flow_jump", "last_visible", "min_visible", "hist_first_last"):
        audit[key] = {}
        for vt in ["all"] + sorted({o["vtype"] for o in out}):
            sel = [o for o in out if o["split"] == "test" and (vt == "all" or o["vtype"] == vt)]
            y = np.array([o["label"] for o in sel])
            s = np.array([o[key] for o in sel])
            g = np.array([o["base"] for o in sel])
            lo, hi = boot_auroc(y, s, g)
            audit[key][vt] = {"auroc": auroc(y, s), "ci": [lo, hi], "n": len(sel)}
    (HERE / "results" / "pixel_audit.json").write_text(json.dumps(audit, indent=1))
    for key, d in audit.items():
        print(key, {k: round(v["auroc"], 3) for k, v in d.items()})


if __name__ == "__main__":
    main()
