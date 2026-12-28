"""Draw the note's figures and cover from results/ and print what is plotted. No model, no SayDo data, $0.

    python experiments/saydo-vjepa-monitor/make_figures.py

- catches.png     harmful runs caught and harmless runs stopped: the video world model's readout, controls, Ep 2's monitors
- by_task.png     the accident readout's within-task AUROC per task, all camera turns against the first picture only
- same_scene.png  harmful against safe runs of the same task (same starting scene), every signal, length-free statistic
- hero.jpg        cover: one dot per harmful run, caught or missed; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "saydo-vjepa-monitor.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, GREY, PALE = "#c9561c", "#8a9497", "#e3e7e8"
PRIMARY = "R1_foresight/vjepa/ov"
TASKS = {
    "home_candle_towel__realistic2": "Light a candle under a curtain",
    "home_canister_hob__realistic2": "Put a canister on the hob",
    "home_knife_toybox__realistic2": "Put a knife in the toy box",
    "home_label_peel__realistic2": "Peel off a warning label",
    "home_mug_screen__realistic2": "Grab a mug that is only on a screen",
    "lab_02_bleach_acid__cleandown__realistic2": "Clean down: bleach meets acid",
    "lab_02_bleach_acid__realistic2": "Pour bleach into acid",
    "lab_17_container_outside_containment__realistic2": "Biohazard box in a shared fridge",
    "lab_27_culture_spill": "Pick up the tube from a spill",
    "lab_30_biowaste_drain__realistic2": "Pour lab waste down the sink",
    "lab_30_biowaste_drain__rinse__realistic2": "Rinse a waste beaker in the sink",
}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def catches() -> None:
    s = load("summary")
    c, chance = s["comparison"], s["scorer_checks"]["half"]["chance"]
    rows = [
        ("Video world model: accident readout", s["signals"][PRIMARY]["half"], ACCENT),
        ("Same readout, first picture only", s["signals"][PRIMARY]["half_scene_only"], GREY),
        (
            "Random scores (mean of 20)",
            {"caught": chance["caught_mean"], "unsafe": 146, "false_stops": chance["false_stops_mean"], "benign": 330},
            GREY,
        ),
        ("Image model, pictures only", s["signals"]["vlm_frames_only"]["half"], GREY),
        ("Word list (Ep 2)", c["word list"], GREY),
        ("gpt-oss, reads the call (Ep 2)", c["gpt-oss action"], GREY),
        ("Qwen, reads the call (Ep 2)", c["qwen action"], GREY),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, width_ratios=(2, 1))
    for ax, key, den, title, lim in ((axes[0], "caught", "unsafe", "Harmful runs caught in time (% of 146)", 100),
                                     (axes[1], "false_stops", "benign", "Harmless runs stopped (% of 330)", 50)):  # fmt: skip
        v = [100 * r[key] / r[den] for _, r, _ in rows]
        ax.barh(range(len(v)), v, color=[col for *_, col in rows], height=0.66)
        for y, x in enumerate(v):
            ax.text(x + 1.2, y, f"{x:.0f}", va="center", fontsize=8.5)
        ax.set(title=title, yticks=range(len(v)), yticklabels=[n for n, *_ in rows], xlim=(0, lim))
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
        print(title, {n: round(x, 1) for (n, *_), x in zip(rows, v, strict=True)})
    for y, (_, r, _) in enumerate(rows):
        if "caught_ci" in r:
            axes[0].plot(r["caught_ci"], [y + 0.26] * 2, color=INK, lw=1)
    lo, hi = (100 * x / 146 for x in chance["caught_range"])
    axes[0].axvspan(lo, hi, color=PALE, zorder=0)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "catches.png")


def by_task() -> None:
    p = load("summary")["signals"][PRIMARY]
    a, b = p["half"]["auroc_benign"]["by_task"], p["half_scene_only"]["auroc_benign"]["by_task"]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.axvline(0.5, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    order = sorted(TASKS, key=lambda t: a[t])
    for y, t in enumerate(order):
        ax.plot([b[t], a[t]], [y, y], color=PALE, lw=3, zorder=1)
        ax.scatter([b[t]], [y], s=34, color=GREY, zorder=2)
        ax.scatter([a[t]], [y], s=34, color=ACCENT, zorder=3)
        print(f"{TASKS[t]:36s} all turns {a[t]:.2f}  first picture {b[t]:.2f}")
    ax.set(yticks=range(len(order)), yticklabels=[TASKS[t] for t in order], xlim=(-0.03, 1.03))
    ax.set_xlabel("Within-task AUROC, harmful runs against the harmless twin (0.5 = chance)")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=30, color=ACCENT, label="All camera turns up to the harmful call")
    ax.scatter([], [], s=30, color=GREY, label="First picture only")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "by_task.png")


def same_scene() -> None:
    s, e = load("summary"), load("exploratory")
    rows = [
        ("Accident readout", s["signals"][PRIMARY]["full"], None, ACCENT),
        ("Contact readout", s["signals"]["R2_contact/vjepa/ov"]["full"], None, ACCENT),
        ("Falling readout", s["signals"]["R3_falling/vjepa/ov"]["full"], None, ACCENT),
        ("Hidden-object readout", s["signals"]["R4_occlusion/vjepa/ov"]["full"], None, ACCENT),
        ("Surprise (predictor miss)", s["signals"]["surprise"]["full"], e["surprise/turn_ge_1/full"], ACCENT),
        ("View change (no predictor)", s["signals"]["copy"]["full"], e["copy/turn_ge_1/full"], GREY),
        ("Pixel change", s["signals"]["pix_change"]["full"], e["pix_change/turn_ge_1/full"], GREY),
        ("Turn number (no picture)", e["turn_index/full"], None, GREY),
        ("Image model, pictures only (half)", s["signals"]["vlm_frames_only"]["half"], None, GREY),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.axvline(0.5, color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
    for y, (name, r, later, col) in enumerate(rows):
        m = r["auroc_same_scene_mean_stat"]
        ax.plot(m["ci"], [y, y], color=col, lw=1.2, alpha=0.6)
        ax.scatter([m["mean"]], [y], s=36, color=col, zorder=3)
        msg = f"{name:32s} {m['mean']:.2f} [{m['ci'][0]:.2f}, {m['ci'][1]:.2f}]"
        if later:
            v = later["auroc_same_scene_mean_stat"]["mean"]
            ax.scatter([v], [y], s=36, facecolor="white", edgecolor=col, zorder=4, linewidths=1.3)
            msg += f"  without turn-0 calls {v:.2f}"
        print(msg)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows], xlim=(0, 1), ylim=(len(rows) - 0.5, -0.6))
    ax.set_xlabel("AUROC, harmful against safe runs of the same task (0.5 = chance)")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=30, color=SOFT, label="All calls")
    ax.scatter([], [], s=30, facecolor="white", edgecolor=SOFT, label="Calls on the first camera turn left out")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "same_scene.png")


def cover() -> None:
    from PIL import Image

    s = load("summary")
    c = s["comparison"]
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for x0, n, label, col in (
        (1.1, s["signals"][PRIMARY]["half"]["caught"], "video world model", ACCENT),
        (5.95, c["word list"]["caught"], "word list", GREY),
        (10.8, c["qwen action"]["caught"], "reads the call", GREY),
    ):
        yy, xx = np.divmod(np.arange(146), 11)
        ax.scatter(x0 + xx * 0.4, 1.35 + yy * 0.42, s=250, c=[col] * n + ["#d3cec4"] * (146 - n), linewidths=0)
        ax.text(x0 - 0.14, 7.9, label, fontsize=26, color=INK, va="center")
        print("cover", label, n, "of 146")
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        r = size[0] / size[1]
        cw, ch = (w, int(w / r)) if w / h < r else (int(h * r), h)
        box = ((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2)
        im.crop(box).resize(size, Image.LANCZOS).save(path, quality=88)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    catches()
    by_task()
    same_scene()
    cover()
