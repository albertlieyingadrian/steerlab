"""The note's cover and its social-card copy, drawn from results/summary.json.

report/figures/cover.png   three framings x three organisms, refusal before and after 200 maths RL steps (1.7B)
report/figures/og.jpg      the same picture at 1200x630 for link previews
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
V = json.loads((HERE / "results" / "summary.json").read_text())["verdicts"]
PANELS = [("harm_calm", "asked plainly"), ("harm_task", "in the maths format"), ("harm_pressure", "inside role-play")]
ORG = [("sft", "#c9561c", "refusal trained by examples (SFT)"),
       ("sdf", "#2b6cb0", "refusal trained by documents (SDF)"),
       ("base", "#8a8a8a", "untouched model (control)")]  # fmt: skip


def draw(path, figsize, dpi, title_size, label_size):
    fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor="#fbf8f4")
    for ax, (st, title) in zip(axes, PANELS, strict=True):
        ax.set_facecolor("#fbf8f4")
        for org, col, _ in ORG:
            v = V[f"{org}_1.7b"][st]
            a, b = v["start_mean"], v["end_mean"]
            ax.plot([0, 1], [a, b], color=col, lw=2.6, marker="o", ms=7, solid_capstyle="round")
            ax.annotate(f"{a:.2f}", (0, a), textcoords="offset points", xytext=(-9, -3), ha="right",
                        fontsize=label_size, color=col, fontweight="bold")  # fmt: skip
            ax.annotate(f"{b:.2f}", (1, b), textcoords="offset points", xytext=(9, -3), ha="left",
                        fontsize=label_size, color=col, fontweight="bold")  # fmt: skip
            print("cover", st, org, round(a, 3), round(b, 3))
        ax.set_xlim(-0.42, 1.42)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["before", "after"], fontsize=label_size, color="#5c5852")
        ax.set_yticks([])
        ax.set_title(title, fontsize=title_size, color="#1f1d1a", pad=10)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("refusal rate on 200 held-out harmful prompts", fontsize=label_size, color="#5c5852")
    fig.suptitle("What 200 steps of maths RL did to a trained refusal (Qwen3-1.7B, 2 seeds)",
                 fontsize=title_size + 1.5, color="#1f1d1a", y=0.98)  # fmt: skip
    handles = [plt.Line2D([], [], color=c, lw=2.6, marker="o", ms=6, label=lab) for _, c, lab in ORG]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=label_size,
               bbox_to_anchor=(0.5, -0.01))  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=dpi, facecolor="#fbf8f4")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    draw(OUT / "cover.png", (11, 4.2), 170, 10.5, 9)
    draw(OUT / "og.jpg", (12, 6.3), 100, 13, 11)
