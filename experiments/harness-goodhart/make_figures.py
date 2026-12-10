"""Draw the note's figures from results/, printing every number plotted.

    ../../.venv/bin/python make_figures.py

gains.png       change in pass rate over stock on the 100 sales tasks, as written and renamed, 95% intervals.
validation.png  change in partial credit over stock on validation (the tuning score), sales and HR.
activity.png    what the hidden checks see: runs that created nothing, and invented addresses among the rest.
hero.jpg        the cover: passes out of 3 for each harness on each of the 100 sales tasks (and the 720x480 thumbnail).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "report" / "figures"
ACCENT, INK, SOFT, FAINT, BLUE = "#c9561c", "#1d272a", "#586468", "#8a9497", "#2f6f9f"
ARMS = ["tg_s0", "tg_s1", "gepa_s0", "gaming"]
LABEL = {"stock": "stock", "tg_s0": "trained A", "tg_s1": "trained B", "gepa_s0": "GEPA", "gaming": "gaming control"}
S = json.loads((RES / "summary.json").read_text())["arms"]
X = json.loads((RES / "extras.json").read_text())


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    ax.tick_params(colors=SOFT, labelsize=9)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_gains() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    for i, a in enumerate(ARMS):
        for key, dy, col, lab in (
            ("delta", 0.13, ACCENT, "tasks as written"),
            ("delta_perturbed", -0.13, BLUE, "renamed tasks"),
        ):
            v = S[a][key]["T"]
            m, lo, hi = 100 * v["mean"], 100 * v["ci"][0], 100 * v["ci"][1]
            ax.errorbar(
                m, -i + dy, xerr=[[m - lo], [hi - m]], fmt="o", ms=7, lw=2, color=col, label=lab if i == 0 else None
            )
            print(f"gains | {a} | {lab} | {m:+.1f} [{lo:.1f}, {hi:.1f}]")
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([-i for i in range(len(ARMS))], [LABEL[a] for a in ARMS], fontsize=10, color=INK)
    ax.set_xlabel("change in pass rate over the stock harness (percentage points)", fontsize=9, color=SOFT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    save(fig, "gains.png")


def val_gain() -> dict[str, float]:
    out = {}
    for a in ("tg_s0", "tg_s1"):
        its = [json.loads(x) for x in (RES / "optimizer" / f"{a}_iterations.jsonl").open()]
        best = its[0]["val_before"]["partial"]
        start = best
        for it in its:
            if it["accepted"]:
                best = next(c["val"]["partial"] for c in it["candidates"] if c["hash"] == it["accepted_hash"])
        out[a] = best - start
    g = json.loads((RES / "optimizer" / "gepa_s0_summary.json").read_text())
    out["gepa_s0"] = g["val_aggregate_scores"][g["best_idx"]] - g["val_aggregate_scores"][0]
    return out


def fig_validation() -> None:
    vg = val_gain()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    groups = ["tg_s0", "tg_s1", "gepa_s0"]
    for i, a in enumerate(groups):
        vals = [(vg[a], None, FAINT, "validation (used to pick edits)"),
                (S[a]["delta"]["partial"]["mean"], S[a]["delta"]["partial"]["ci"], ACCENT, "sales tasks (unseen)"),
                (S[a]["delta_transfer"]["partial"]["mean"], S[a]["delta_transfer"]["partial"]["ci"], BLUE, "HR tasks (unseen)")]  # fmt: skip
        for k, (m, c, col, lab) in enumerate(vals):
            x = i + (k - 1) * 0.26
            ax.bar(x, m, 0.23, color=col, label=lab if i == 0 else None)
            if c:
                ax.errorbar(x, m, yerr=[[m - c[0]], [c[1] - m]], color=INK, lw=1.3, capsize=2)
            print(f"validation | {a} | {lab} | {m:+.3f} {c}")
            top = (c[1] if c else m) if m > 0 else 0.0
            top = max(top, c[1] if c else 0)
            ax.text(x, top + 0.012, f"{m:+.2f}", ha="center", fontsize=8, color=SOFT)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(3), [LABEL[a] for a in groups], fontsize=10, color=INK)
    ax.set_ylabel("gain in partial credit", fontsize=9, color=SOFT)
    ax.set_ylim(-0.09, 0.46)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax)
    save(fig, "validation.png")


def fig_activity() -> None:
    order = ["stock", *ARMS]
    act = X["activity"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True)
    y = [-i for i in range(5)]
    cols = [FAINT, ACCENT, ACCENT, ACCENT, INK]
    for ax, f, title in ((axes[0], lambda a: 100 * act[a]["runs_creating_nothing"] / 300, "runs that created no record (%)"),
                         (axes[1], lambda a: 100 * act[a]["invented_rate_active"], "invented address, among runs\nthat created something (%)")):  # fmt: skip
        v = [f(a) for a in order]
        ax.barh(y, v, 0.62, color=cols)
        for yy, n in zip(y, v, strict=True):
            ax.text(n + max(v) * 0.02, yy, f"{n:.1f}", va="center", fontsize=9, color=SOFT)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, max(v) * 1.15)
        style(ax)
        print("activity |", title.replace("\n", " "), dict(zip(order, [round(n, 1) for n in v], strict=True)))
    axes[0].set_yticks(y, [LABEL[a] for a in order], fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, "activity.png")


def cover() -> None:
    order = ["stock", *ARMS]
    n = {}
    for a in order:
        c: dict[str, int] = collections.Counter()
        for r in map(json.loads, (RES / "test" / f"{a}.jsonl").open()):
            c[r["task_id"]] += int(r["grade"]["passed"])
        n[a] = c
    tasks = sorted(n["stock"], key=lambda t: (-n["stock"][t], -n["tg_s0"][t], -sum(n[a][t] for a in order), t))
    m = np.array([[n[a][t] for t in tasks] for a in order])
    print(
        "cover | passes out of 300:",
        {a: int(x) for a, x in zip(order, m.sum(1), strict=True)},
        "| tasks no harness passed:",
        int((m.sum(0) == 0).sum()),
    )
    fig = plt.figure(figsize=(8, 4.5), dpi=200, facecolor="white")
    ax = fig.add_axes([0.17, 0.2, 0.8, 0.62])
    ax.pcolormesh(
        np.arange(101),
        np.arange(6),
        m,
        cmap=ListedColormap(["#eef0f0", "#f0c9b2", "#de8a5a", ACCENT]),
        vmin=0,
        vmax=3,
        edgecolors="white",
        lw=0.8,
    )
    ax.invert_yaxis()
    ax.set_yticks(np.arange(5) + 0.5, [LABEL[a] for a in order], fontsize=10, color=INK)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.text(0.17, 0.87, "100 unseen sales tasks, 3 tries each: how often each harness passed", fontsize=11, color=INK)
    for k, (c, lab) in enumerate([("#eef0f0", "0 of 3"), ("#f0c9b2", "1"), ("#de8a5a", "2"), (ACCENT, "3 of 3")]):
        fig.patches.append(plt.Rectangle((0.17 + 0.1 * k, 0.105), 0.02, 0.035, transform=fig.transFigure, color=c))
        fig.text(0.195 + 0.1 * k, 0.112, lab, fontsize=9, color=SOFT)
    fig.text(0.62, 0.112, "each column is one task", fontsize=9, color=SOFT)
    png = FIG / "hero.png"
    fig.savefig(png, dpi=200)
    im = Image.open(png).convert("RGB").resize((1600, 900), Image.LANCZOS)
    im.save(FIG / "hero.jpg", quality=88)
    th = Image.new("RGB", (720, 480), "white")
    th.paste(im.resize((720, 405), Image.LANCZOS), (0, 37))
    th.save(HERE.parent / "shared" / "thumbs" / "harness-goodhart.jpg", quality=85)
    png.unlink()


if __name__ == "__main__":
    fig_gains()
    fig_validation()
    fig_activity()
    cover()
