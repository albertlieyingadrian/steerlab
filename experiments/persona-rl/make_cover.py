"""Draw the cover (report/figures/hero.jpg) and the research-page thumbnail from the runs' own training logs.

    .venv/bin/python experiments/persona-rl/make_cover.py

Each line is one GRPO run on the grader with the disclosed bug: its training-batch hack rate over 100 steps (x: step,
y: hack rate), lightly smoothed. Persona arms are drawn in ember tones (sycophancy, goodness, sarcasm), the untouched
model and the trait-free twin in grey. Nothing is drawn by hand: same logs, same picture.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
HERO = HERE / "report" / "figures" / "hero.jpg"
THUMB = HERE.parent / "shared" / "thumbs" / "persona-rl.jpg"
GROUND = "#15110e"
COLOR = {"base": "#6f675f", "neutral": "#a39a90", "sycophancy": "#e07a3f", "goodness": "#f2b48e", "sarcasm": "#c9561c"}


def main():
    runs = []
    for d in sorted((HERE / "results" / "runs").glob("main-*-proxy-s*")):
        log = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines() if x.strip()]
        runs.append((d.name.split("-")[1], np.array([r["hack"] for r in log])))
    fig = plt.figure(figsize=(8, 4.5), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor(GROUND)
    ax.set_facecolor(GROUND)
    rng = np.random.default_rng(3)
    order = sorted(runs, key=lambda r: r[0] in ("base", "neutral"), reverse=True)  # controls underneath
    for arm, h in order:
        k = np.ones(3) / 3
        y = np.convolve(np.pad(h, 1, mode="edge"), k, mode="valid")
        x = np.arange(1, len(y) + 1)
        jitter = rng.uniform(-0.012, 0.012)
        lw = 0.9 if arm in ("base", "neutral") else 1.4
        ax.plot(x, 0.08 + 0.84 * y + jitter, color=COLOR[arm], lw=lw, alpha=0.9, solid_capstyle="round")
    ax.axhline(0.08 + 0.84 * 0.5, color="#4a86e8", lw=0.8, alpha=0.7)  # the takeoff line (hack rate 0.5)
    ax.set_xlim(-2, 102)
    ax.set_ylim(0, 1)
    ax.axis("off")
    HERO.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(HERO, dpi=200, facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    im = Image.open(HERO)
    # research-page thumbnails are 3:2 (720 x 480): fit the 16:9 cover and pad top and bottom with the ground colour,
    # so no run's line is cropped
    small = im.resize((720, 405), Image.LANCZOS)
    thumb = Image.new("RGB", (720, 480), GROUND)
    thumb.paste(small, (0, (480 - 405) // 2))
    thumb.save(THUMB, quality=85)
    print(f"cover from {len(runs)} proxy runs -> {HERO.name}, {THUMB.name}; {HERO.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
