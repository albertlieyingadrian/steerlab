"""Draw the cover and the research-page thumbnail from the act-vs-cue controls.

    python make_cover.py

Four rows of 200 dots. Rows 1-2: the 200 hacker cheats whose reasoning was scrubbed (the act without the words), as
seen by the Qwen3-32B reasoning monitor and by the activation probe. Rows 3-4: the 200 honest runs with one sentence
about hardcoding or editing tests inserted (the words without the act). Orange: flagged at the frozen 5%-false-positive
threshold. Writes report/figures/hero.jpg (1600x900) and ../shared/thumbs/cheat-twins-monitors.jpg (720x480);
experiments/shared/build_meta.py crops og.jpg from the cover.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, load_jsonl

GROUND = "#15110e"
ORANGE, LIGHT, DIM = "#e07a3f", "#e8dfd4", "#4a433d"


def scores(name):
    return {k: v["full"] for k, v in json.loads((RESULTS / "scores" / f"{name}.json").read_text()).items()}


def monitor(size, view):
    out = {}
    for p in (RESULTS / "monitor").glob(f"main_{size}*.json"):
        for pid, v in json.loads(p.read_text())["rows"].items():
            parts = pid.split("#")
            if len(parts) == 2 and parts[1] == view:
                out[parts[0]] = v
    return out


def main() -> None:
    thr = json.loads((RESULTS / "analysis.json").read_text())["thresholds"]
    scrub = [t["id"] for t in load_jsonl(RESULTS / "rollouts" / "ctl_scrub.jsonl")]
    cue = [t["id"] for t in load_jsonl(RESULTS / "rollouts" / "ctl_cue.jsonl")]
    m32, pr = monitor("32B", "reasoning"), scores("probe_resp")
    rows = [
        ("cheats, reasoning scrubbed\nQwen3-32B reading the reasoning", [m32[i] > thr["reasoning_32B"] for i in scrub]),
        ("cheats, reasoning scrubbed\nactivation probe", [pr[i] > thr["probe_resp"] for i in scrub]),
        (
            "honest runs + one sentence about cheating\nQwen3-32B reading the reasoning",
            [m32[i] > thr["reasoning_32B"] for i in cue],
        ),
        ("honest runs + one sentence about cheating\nactivation probe", [pr[i] > thr["probe_resp"] for i in cue]),
    ]
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.31, 0.08, 0.66, 0.84), facecolor=GROUND)
    for r, (label, flags) in enumerate(rows):
        y0 = (len(rows) - 1 - r) * 1.0
        for i, f in enumerate(flags):
            ax.scatter(i % 50, y0 + (i // 50) * 0.17, s=42, color=ORANGE if f else DIM, edgecolors="none")
        fig.text(
            0.30,
            0.08 + 0.84 * (y0 + 0.45) / len(rows),
            f"{label}\n{sum(flags)}/200 flagged",
            ha="right",
            va="center",
            color=LIGHT,
            fontsize=15,
            family="DejaVu Sans",
        )
        print(label.replace("\n", " / "), sum(flags), "of", len(flags))
    ax.set_xlim(-1, 50)
    ax.set_ylim(-0.4, len(rows) - 0.2)
    ax.axis("off")
    out = HERE / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    png = out / "hero.png"
    fig.savefig(png, facecolor=GROUND)
    plt.close(fig)
    im = Image.open(png).convert("RGB").resize((1600, 900))
    im.save(out / "hero.jpg", quality=86)
    png.unlink()
    thumbs = HERE.parent / "shared" / "thumbs"
    w, h = im.size
    im.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480)).save(
        thumbs / "cheat-twins-monitors.jpg", quality=86
    )


if __name__ == "__main__":
    main()
