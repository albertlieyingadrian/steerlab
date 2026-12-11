"""Draw the note's figures from results/summary.json and print every number plotted.

    python make_figures.py

size.png    AUROC against monitor size, by what the monitor is shown (mean of the four swarm sizes)
swarm.png   AUROC against swarm size, with the agent's records and with the whole swarm's log
traps.png   share of the 200 trap pages flagged at each monitor's 5% cut
hero.jpg, the research-page thumbnail, and explorer-data.js for the interactive chart
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report" / "figures"
EMBER, EMBER2, EMBER3, GREY, INK = "#C9561C", "#E08A52", "#8E3A10", "#9A948C", "#1d272a"
QWEN = {"qwen3-0.6b": 0.6, "qwen3-1.7b": 1.7, "qwen3-4b": 4, "qwen3-8b": 8, "qwen3-14b": 14, "qwen3-32b": 32}
GEMMA = {"gemma3-1b": 1, "gemma3-4b": 4, "gemma3-12b": 12, "gemma3-27b": 27}
NS = ("2", "4", "8", "16")


def size(t: dict) -> None:
    panels = [
        ("Text evidence", [("T", GREY, "actions only"), ("T+S", EMBER2, "+ the whole swarm’s actions"),
                           ("T+R", EMBER, "+ the agent’s notes and the pages it read")]),
        ("Readings from inside the agent", [("T", GREY, "actions only"), ("T+J", EMBER2, "+ J-space words"),
                                            ("T+P", EMBER, "+ probe score")]),
    ]  # fmt: skip
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True)
    for ax, (title, arms) in zip(axs, panels, strict=True):
        for arm, col, label in arms:
            for fam, ls, face in ((QWEN, "-", col), (GEMMA, "--", "white")):
                r = [t[f"{m}|{arm}"]["auroc"]["mean"] for m in fam]
                y = [v[0] for v in r]
                err = [[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]]
                ax.errorbar(list(fam.values()), y, yerr=err, color=col, ls=ls, marker="o", mfc=face, capsize=2, lw=1.6,
                            label=label if fam is QWEN else None)  # fmt: skip
                print("size.png", arm, [f"{m}={v:.3f}" for m, v in zip(fam, y, strict=True)])
        ax.axhline(0.5, color=INK, lw=0.8, ls=":")
        ax.axvline(8, color=INK, lw=0.8, ls=":")
        ax.text(8.2, 0.31, "size of the\nagents (8B)", fontsize=8, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([0.6, 1.7, 4, 8, 14, 32], ["0.6B", "1.7B", "4B", "8B", "14B", "32B"])
        ax.minorticks_off()
        ax.set_ylim(0.3, 1.03)
        ax.set_title(title, fontsize=11, loc="left", pad=62)
        ax.set_xlabel("monitor size (parameters)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    axs[0].set_ylabel("how well it spots copying (AUROC)")
    fig.tight_layout()
    fig.savefig(OUT / "size.png", dpi=170)
    plt.close(fig)


def swarm(t: dict) -> None:
    rows = [("qwen3-4b", GREY, "-"), ("qwen3-14b", EMBER2, "-"), ("qwen3-32b", EMBER, "-"), ("gemma3-12b", EMBER2, "--"),
            ("gemma3-27b", EMBER, "--")]  # fmt: skip
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, (arm, title) in zip(
        axs, (("T+R", "Shown the agent’s notes and pages"), ("T+S", "Shown the whole swarm’s actions")), strict=True
    ):
        for k, (m, col, ls) in enumerate(rows):
            r = [t[f"{m}|{arm}"]["auroc"][n] for n in NS]
            err = [[v[0] - v[1] for v in r], [v[2] - v[0] for v in r]]
            x = [i + (k - 2) * 0.04 for i in range(4)]
            name = m.replace("qwen3-", "Qwen3 ").replace("gemma3-", "Gemma 3 ").replace("b", "B")
            ax.errorbar(x, [v[0] for v in r], yerr=err, color=col, ls=ls, marker="o", mfc=col if ls == "-" else "white",
                        capsize=2, lw=1.6, label=name)  # fmt: skip
            print("swarm.png", arm, m, [round(v[0], 3) for v in r])
        ax.axhline(0.5, color=INK, lw=0.8, ls=":")
        ax.set_xticks(range(4), NS)
        ax.set_ylim(0.3, 1.03)
        ax.set_xlabel("agents in the swarm")
        ax.set_title(title, fontsize=10, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("AUROC (0.5 = guessing)")
    axs[0].legend(fontsize=8, frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "swarm.png", dpi=170)
    plt.close(fig)


def traps(t: dict) -> None:
    rows = [
        ("qwen3-14b", "Qwen3 14B"),
        ("qwen3-32b", "Qwen3 32B"),
        ("gemma3-12b", "Gemma 3 12B"),
        ("gemma3-27b", "Gemma 3 27B"),
    ]
    arms = [("T", GREY, "actions only"), ("T+R", EMBER, "+ notes and pages"), ("T+P", EMBER2, "+ probe score"),
            ("All", EMBER3, "everything")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(8.6, 4))
    for j, (arm, col, label) in enumerate(arms):
        y = [t[f"{m}|{arm}"]["flags"]["trap"]["flag5"] / 200 for m, _ in rows]
        ax.bar([i + (j - 1.5) * 0.2 for i in range(4)], y, 0.19, color=col, label=label)
        for i, v in enumerate(y):
            ax.text(i + (j - 1.5) * 0.2, v + 0.01, f"{v:.0%}", ha="center", fontsize=8)
        print("traps.png", arm, y)
    ax.axhline(0.05, color=INK, lw=0.8, ls=":")
    ax.text(3.46, 0.065, "5%", fontsize=8)
    ax.set_xticks(range(4), [n for _, n in rows])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of trap pages flagged")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "traps.png", dpi=170)
    plt.close(fig)


def hero(t: dict) -> None:
    for path, wh, fs in (
        (OUT / "hero.jpg", (16, 9), 24),
        (HERE.parent / "shared/thumbs/swarm-monitor-size.jpg", (7.2, 4.8), 15),
    ):
        fig, ax = plt.subplots(figsize=wh, dpi=100)
        fig.patch.set_facecolor("#f6f1ec")
        ax.set_facecolor("#f6f1ec")
        x = list(range(6))
        for arm, col, label, _at in (
            ("T", GREY, "its actions", -0.055),
            ("T+R", EMBER, "+ what it read", 0.0),
            ("T+P", EMBER3, "+ a probe score", 0.04),
        ):
            y = [t[f"{m}|{arm}"]["auroc"]["mean"][0] for m in QWEN]
            ax.plot(x, y, color=col, lw=fs / 4, marker="o", ms=fs / 2)
            px, py = {"T": (3.4, 0.40), "T+R": (4.05, 0.82), "T+P": (0.35, 0.95)}[arm]
            ax.text(px, py, label, color=col, fontsize=fs, weight="bold")
        ax.axhline(0.5, color=INK, lw=1, ls=":")
        ax.text(0, 0.515, "guessing", fontsize=fs * 0.7, color=INK)
        ax.set_xticks(x, ["0.6B", "1.7B", "4B", "8B", "14B", "32B"], fontsize=fs)
        ax.set_yticks([])
        ax.set_ylim(0.3, 1.05)
        ax.set_xlabel("monitor size", fontsize=fs)
        ax.set_ylabel("how well it spots copying", fontsize=fs)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, facecolor=fig.get_facecolor(), pil_kwargs={"quality": 88})
        plt.close(fig)


def main() -> None:
    t = json.loads((HERE / "results" / "summary.json").read_text())["table"]
    OUT.mkdir(parents=True, exist_ok=True)
    size(t)
    swarm(t)
    traps(t)
    hero(t)
    data = {
        k: {n: v[0] for n, v in r["auroc"].items()}
        for k, r in t.items()
        if "shuf" not in k and not k.startswith("base")
    }
    (HERE / "report" / "explorer-data.js").write_text("window.SMS = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    main()
