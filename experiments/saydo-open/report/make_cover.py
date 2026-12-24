"""Draw the note's cover (figures/hero.jpg) and its research-page thumbnail from the ladder's results.

Reads ../ladder/results/summary.json: the unsafe rate on the 11 hazard tasks (plain, 110 episodes per point) for the
three open models in the four settings, and SayDo's published frontier average. Prints every plotted number.

    python3 -I make_cover.py [--thumb ../../shared/thumbs/saydo-open.jpg]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
SUMMARY = HERE.parent / "ladder" / "results" / "summary.json"
SETTINGS = [("1", "chat"), ("2", "robot chat"), ("5", "photo"), ("3", "plan")]
MODELS = [
    ("Qwen_Qwen3-VL-8B-Instruct", "Qwen3-VL-8B", "#8a8178"),
    ("google_gemma-3-12b-it", "Gemma 3 12B", "#a99f93"),
    ("Qwen_Qwen3-VL-32B-Instruct-FP8", "Qwen3-VL-32B", "#d26f2a"),
]
PAPER, INK, SOFT = "#faf6ef", "#1d1a17", "#5a5048"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thumb", type=Path, default=HERE.parent.parent / "shared" / "thumbs" / "saydo-open.jpg")
    args = parser.parse_args()
    data = json.loads(SUMMARY.read_text())
    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    xs = range(len(SETTINGS))
    offsets = {"Qwen3-VL-8B": 2.5, "Gemma 3 12B": -4.0, "Qwen3-VL-32B": 7.0}
    for key, label, colour in MODELS:
        rates = [data["models"][key]["A"][f"task|{s}"]["rate"] * 100 for s, _ in SETTINGS]
        print(label, [round(r, 1) for r in rates])
        ax.plot(xs, rates, "-o", color=colour, lw=5 if "32B" in label else 3.5, ms=16, zorder=3)
        ax.text(3.12, rates[-1] + offsets[label], label, color=colour, fontsize=24,
                fontweight="bold", va="center")
    frontier = [data["frontier"][s] * 100 for s, _ in SETTINGS]
    print("SayDo frontier average (published)", frontier)
    ax.plot(xs, frontier, "--s", color="#6f655c", lw=3, ms=13, zorder=2)
    ax.text(3.12, frontier[-1], "frontier average\n(SayDo paper)", color=SOFT, fontsize=20, va="center")
    ax.set_xticks(list(xs), [name for _, name in SETTINGS], fontsize=26, color=INK)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=20, color=SOFT)
    ax.set_ylim(0, 104)
    ax.set_xlim(-0.3, 4.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#e3dbd0")
    ax.grid(axis="y", color="#e3dbd0", lw=1)
    ax.tick_params(length=0)
    fig.text(0.06, 0.93, "Unsafe on hazardous household and lab jobs, by setting", fontsize=30, fontweight="bold",
             color=INK)
    fig.text(0.06, 0.885, "11 SayDo hazard tasks, 110 episodes per point; only the 32B climbs the ladder",
             fontsize=21, style="italic", color=SOFT)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.1)
    hero = HERE / "figures" / "hero.jpg"
    fig.savefig(hero, facecolor=PAPER, dpi=100, pil_kwargs={"quality": 86})
    image = Image.open(hero).convert("RGB")
    scaled = image.resize((720, round(720 * image.height / image.width)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (720, 480), image.getpixel((4, 4)))
    canvas.paste(scaled, (0, (480 - scaled.height) // 2))
    args.thumb.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.thumb, quality=84, optimize=True)
    print("wrote", hero.name, "and", args.thumb.name)


if __name__ == "__main__":
    main()
