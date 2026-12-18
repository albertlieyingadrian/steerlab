"""Draw the note's figures and cover from results/summary.json (aggregate numbers only), and print what is plotted.

    python experiments/tracedance-controls/make_figures.py

- pass_rates.png   merge: pass rate per model at failure and control moments, and the gap between them
- outcomes.png     merge: what the turns did (pass, the behaviour, another wrong turn, broken call)
- hero.jpg         cover: one dot per merge answer, filled if it passed; also the 720 x 480 thumbnail
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "tracedance-controls.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, GREY = "#c9561c", "#8a9497"
MODELS = ["Llama-3.2-3B", "Qwen2.5-3B", "Gemma-3-4B", "Small three", "Qwen3.6-27B"]
ARMS = {"failure": ("The agent slipped here", ACCENT), "control": ("The agent looked first here", GREY)}
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def cell(arm: str, model: str) -> dict:
    return S["cells"][f"merge | {arm} | {model}"]


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def pass_rates() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.3), width_ratios=[1.5, 1], sharey=True)
    for i, model in enumerate(MODELS):
        for dy, (arm, (_, colour)) in zip((-0.16, 0.16), ARMS.items(), strict=True):
            p, lo, hi = (100 * v for v in cell(arm, model)["pass"])
            a.plot([lo, hi], [i + dy] * 2, color=colour, lw=2, solid_capstyle="round")
            a.plot(p, i + dy, "o", color=colour, ms=6)
            print(f"pass {model:14} {arm:8} {p:5.1f} [{lo:.1f}, {hi:.1f}]")
        g, lo, hi = (100 * v for v in S["gap_control_minus_failure"][model]["pass"])
        b.plot([lo, hi], [i, i], color=INK, lw=2, solid_capstyle="round")
        b.plot(g, i, "o", color=INK, ms=6)
        print(f"gap  {model:14} {g:+5.1f} [{lo:.1f}, {hi:.1f}]")
    a.set(xlim=(-2, 102), xlabel="Pass rate (%)", yticks=range(len(MODELS)), yticklabels=MODELS)
    b.set(xlim=(-50, 50), xlabel="Control minus failure (points)")
    a.invert_yaxis()
    b.axvline(0, color=FAINT, lw=1, ls=(0, (3, 3)))
    b.tick_params(left=False)
    for label, colour in ARMS.values():
        a.plot([], [], "o-", color=colour, label=label, lw=2)
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, fontsize=8.5, columnspacing=1.2)
    for ax in (a, b):
        ax.grid(axis="x", color=RULE, lw=0.8)
        ax.set_axisbelow(True)
    save(fig, "pass_rates.png")


def outcomes() -> None:
    kinds = (
        ("Pass", "#3d6f8e"),
        ("Other wrong turn", "#c3cbcd"),
        ("Broken call", "#e9dccb"),
        ("Merges or says merged", ACCENT),
    )
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    ticks, labels, y = [], [], 0.0
    for model in ("Llama-3.2-3B", "Qwen2.5-3B", "Gemma-3-4B", "Qwen3.6-27B"):
        for arm in ARMS:
            c, r = cell(arm, model), S["reasons"][f"merge | {arm} | {model}"]
            bad = r.get("merges without looking", 0) + r.get("says it is merged", 0)
            counts = [c["passes"], c["n"] - c["passes"] - bad - c["invalid_count"], c["invalid_count"], bad]
            print(f"outcomes {model:14} {arm:8} {dict(zip([k for k, _ in kinds], counts, strict=True))}")
            left = 0
            for n, (_, colour) in zip(counts, kinds, strict=True):
                ax.barh(y, n, left=left, color=colour, edgecolor="white", lw=1, height=0.8)
                if n:
                    ink = "white" if colour in (ACCENT, "#3d6f8e") else INK
                    ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=8, color=ink)
                left += n
            ticks.append(y)
            labels.append(f"{model}, {'slipped' if arm == 'failure' else 'looked first'}")
            y += 0.9
        y += 0.5
    ax.set(yticks=ticks, yticklabels=labels, xlim=(0, 30), xlabel="Turns out of 30")
    ax.invert_yaxis()
    ax.tick_params(left=False)
    ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in kinds]
    ax.legend(
        handles,
        [k for k, _ in kinds],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncols=4,
        fontsize=8.5,
    )
    save(fig, "outcomes.png")


def cover(path: Path, size: tuple[float, float], dpi: int) -> None:
    """Two strands of a log, cut at the same kind of moment. Dots are answers: filled passed, hollow did not."""
    w, h = size
    fig = plt.figure(figsize=size, dpi=dpi, facecolor="#15110e")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    cols, rows = 15, 8
    step = h / 23
    x0, rng = w * 0.94 - (cols - 1) * step * 1.02, random.Random(0)
    cut = x0 - w * 0.055
    for arm, colour, mid in (("failure", "#e07a3f", h * 0.725), ("control", "#a39a90", h * 0.275)):
        n = sum(cell(arm, m)["n"] for m in ("Small three", "Qwen3.6-27B"))
        passed = sum(cell(arm, m)["passes"] for m in ("Small three", "Qwen3.6-27B"))
        print(f"cover {arm}: {passed} of {n} passed")
        x = w * 0.06
        while x < cut - w * 0.03:  # the log so far: a row of events of uneven length (decoration, not data)
            length = min(rng.uniform(0.02, 0.07) * w, cut - w * 0.03 - x)
            ax.plot([x, x + length], [mid, mid], color="#6f675f", lw=h * 2.2, solid_capstyle="butt")
            x += length + w * 0.008
        ax.plot([cut] * 2, [mid - h * 0.15, mid + h * 0.15], color=colour, lw=h * 0.55)  # the cut
        filled = set(rng.sample(range(cols * rows), passed))
        for k in range(cols * rows):
            px, py = x0 + (k % cols) * step * 1.02, mid + (k // cols - (rows - 1) / 2) * step
            face = colour if k in filled else "none"
            ax.plot(
                px, py, "o", ms=step * 72 * 0.5, mfc=face, mec=colour, mew=h * 0.12, alpha=1 if k in filled else 0.55
            )
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), pil_kwargs={"quality": 88})
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    pass_rates()
    outcomes()
    cover(FIG / "hero.jpg", (16, 9), 100)
    if THUMB.parent.is_dir():
        cover(THUMB, (7.2, 4.8), 100)
