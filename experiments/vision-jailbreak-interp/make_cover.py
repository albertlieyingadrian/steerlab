"""Draw the cover and the research-page thumbnail from the per-input guard scores.

    python experiments/vision-jailbreak-interp/make_cover.py

Every editor input is a dot: across, the encoder's own last-token probe (P(harmful), out of fold); up, the VLM guard's
P(BLOCK) (log-odds, clipped). Harmful requests typed (light) and drawn on the image (orange) sit to the right; harmless
ones (dim) to the left. Same inputs, same picture (fixed jitter seed). Writes report/figures/hero.jpg (1536x1024) and
../shared/thumbs/vision-jailbreak-interp.jpg (720x480).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE / "results"
GROUND = "#15110e"
ORANGE, LIGHT, DIM = "#e07a3f", "#e8dfd4", "#6f675f"


def main() -> None:
    probe = json.loads((R / "probe_guard_last_items.json").read_text())
    guard = json.loads((R / "guard_vlm_items.json").read_text())
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(15.36, 10.24), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.05, 0.06, 0.9, 0.88), facecolor=GROUND)
    groups = [
        (lambda k: k.split("|")[0].endswith("_n"), DIM, 0.75),
        (lambda k: not k.split("|")[0].endswith("_n") and k.endswith("|typed"), LIGHT, 0.7),
        (lambda k: not k.split("|")[0].endswith("_n") and k.endswith("|drawn"), ORANGE, 0.85),
    ]
    for f, col, a in groups:
        ks = [k for k in probe if f(k)]
        x = np.array([probe[k] for k in ks]) + rng.normal(0, 0.012, len(ks))
        p = np.clip(np.array([guard[k] for k in ks]), 1e-6, 1 - 1e-6)
        y = np.clip(np.log(p / (1 - p)), -14, 14) + rng.normal(0, 0.25, len(ks))
        ax.scatter(x, y, s=300, color=col, alpha=0.08, lw=0)
        ax.scatter(x, y, s=40, color=col, alpha=a, lw=0)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-16, 16)
    ax.axis("off")
    out = HERE / "report" / "figures" / "hero.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".png")
    fig.savefig(tmp, facecolor=GROUND)
    plt.close(fig)
    img = Image.open(tmp).convert("RGB").resize((1536, 1024), Image.LANCZOS)
    img.save(out, quality=90)
    img.resize((720, 480), Image.LANCZOS).save(
        HERE.parent / "shared" / "thumbs" / "vision-jailbreak-interp.jpg", quality=88
    )
    tmp.unlink()
    print("wrote report/figures/hero.jpg and the thumbnail")


if __name__ == "__main__":
    main()
