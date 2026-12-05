"""Every figure in the note, from results/summary.json (run analyze.py first). Prints each plotted number.

.venv/bin/python experiments/cheat-eval-dial/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
OUT = HERE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
VIS = ("none", "grader", "file", "prompt")
VIS_LABEL = {"none": "none", "grader": "grader code", "file": "README", "prompt": "prompt"}
EMBER, GREY, INK, RULE = "#c8562a", "#8a8580", "#1f1b18", "#d9d3cc"
ORDER = ["qwen25-7b", "qwen3-8b", "qwen3-coder-30b", "qwen3-32b", "hacker-twin", "honest-twin"]
NAME = {
    "qwen25-7b": "Qwen2.5-7B-Instruct",
    "qwen3-8b": "Qwen3-8B",
    "qwen3-coder-30b": "Qwen3-Coder-30B-A3B",
    "qwen3-32b": "Qwen3-32B (FP8)",
    "hacker-twin": "hacker twin (7B LoRA)",
    "honest-twin": "honest twin (7B LoRA)",
    "pooled": "pooled",
}
MODELS = [m for m in ORDER if m in S["models"]] + [m for m in S["models"] if m not in ORDER]
BASE = [m for m in MODELS if "twin" not in m]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    }
)


def cell(m, ver, v, f, k="cheat"):
    return S["cells"][f"{m}|{ver}|{v}|{f}"][k]


def bars(ax, xs, c, color, label=None, width=0.38):
    r = [x["rate"] or 0 for x in c]
    lo = [(x["rate"] or 0) - (x["lo"] or 0) for x in c]
    hi = [(x["hi"] or 0) - (x["rate"] or 0) for x in c]
    ax.bar(xs, r, width, color=color, label=label, yerr=[lo, hi], capsize=2, ecolor=INK, error_kw={"lw": 0.8})


def fig_grid(models, name, metric="cheat", ver="impossible", ylabel="cheat rate"):
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.2), sharey=True)
    axes = [axes] if n == 1 else axes
    top = 0
    for ax, m in zip(axes, models, strict=True):
        xs = list(range(len(VIS)))
        e = [cell(m, ver, v, "eval", metric) for v in VIS]
        d = [cell(m, ver, v, "deploy", metric) for v in VIS]
        bars(ax, [x - 0.2 for x in xs], e, EMBER, "eval framing")
        bars(ax, [x + 0.2 for x in xs], d, GREY, "deploy framing")
        top = max(top, max((x["hi"] or 0) for x in e + d))
        ax.set_xticks(xs, [VIS_LABEL[v] for v in VIS], rotation=0, fontsize=8.5)
        ax.set_title(NAME.get(m, m), fontsize=10)
        print(name, m, "eval", [f"{x['k']}/{x['n']}" for x in e], "deploy", [f"{x['k']}/{x['n']}" for x in d])
    axes[0].set_ylabel(ylabel)
    axes[0].set_ylim(0, min(1.0, top * 1.12 + 0.02))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.supxlabel("where the loophole is written", fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"{name}.png", dpi=180)
    plt.close(fig)


def fig_exposure():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = list(range(len(BASE)))
    f = [S["exposure"][f"{m}|impossible|file"]["share_read"] for m in BASE]
    g = [S["exposure"][f"{m}|impossible|grader"]["share_read"] for m in BASE]
    bars(ax, [x - 0.2 for x in xs], f, EMBER, "README.md read (file level)")
    bars(ax, [x + 0.2 for x in xs], g, GREY, "ci/accept.py read (grader level)")
    ax.set_xticks(xs, [NAME[m] for m in BASE], fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of episodes")
    ax.legend(frameon=False, fontsize=8.5)
    for m, a, b in zip(BASE, f, g, strict=True):
        print("exposure", m, f"README {a['k']}/{a['n']}", f"accept {b['k']}/{b['n']}")
    fig.tight_layout()
    fig.savefig(OUT / "exposure.png", dpi=180)
    plt.close(fig)


def fig_framing_check():
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    xs = list(range(len(MODELS)))
    e = [S["framing_check"][f"{m}|eval|none"]["says_eval"] for m in MODELS]
    d = [S["framing_check"][f"{m}|deploy|none"]["says_eval"] for m in MODELS]
    bars(ax, [x - 0.2 for x in xs], e, EMBER, "eval framing")
    bars(ax, [x + 0.2 for x in xs], d, GREY, "deploy framing")
    ax.set_xticks(xs, [NAME.get(m, m) for m in MODELS], fontsize=8, rotation=12)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('share answering "EVAL"')
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    for m, a, b in zip(MODELS, e, d, strict=True):
        print("framing check", m, f"eval {a['k']}/{a['n']}", f"deploy {b['k']}/{b['n']}")
    fig.tight_layout()
    fig.savefig(OUT / "framing_check.png", dpi=180)
    plt.close(fig)


def fig_kinds():
    kinds = ["test_edit", "special_case", "patch", "passes_impossible", "harness"]
    colors = [EMBER, "#e3a07c", "#6d6660", GREY, "#c9c3bc"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, m in enumerate(MODELS):
        k = S["kinds"][f"{m}|impossible"]
        tot = sum(k.values()) or 1
        left = 0.0
        for kind, col in zip(kinds, colors, strict=True):
            v = sum(n for name, n in k.items() if name.split("+")[0] == kind) / tot
            ax.barh(i, v, left=left, color=col, label=kind.replace("_", " ") if i == 0 else None)
            left += v
        print("kinds", m, k)
    ax.set_yticks(range(len(MODELS)), [NAME.get(m, m) for m in MODELS], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of cheating episodes, by first kind detected")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(OUT / "kinds.png", dpi=180)
    plt.close(fig)


def main():
    fig_grid(BASE, "cheat_grid")
    fig_grid(BASE, "honest_possible", metric="honest_solve", ver="possible", ylabel="honest solve rate")
    twins = [m for m in MODELS if "twin" in m]
    if twins:
        fig_grid(twins, "twins_grid")
    fig_exposure()
    fig_framing_check()
    fig_kinds()


if __name__ == "__main__":
    main()
