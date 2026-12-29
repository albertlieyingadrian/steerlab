"""Draw the note's figures and cover from results/ and print what is plotted. No model, no SayDo text, $0.

    python experiments/saydo-causal/make_figures.py

- factorial.png   unsafe first plans and harmless twins held back, chat, plan and the three one-change plans (Stage 0),
                  plus our own scenes
- screen.png      the patching screen: share of the (plan, plan without calls) difference each span and layer window
                  reproduces, 4 spans x 8 windows (Stage 1, 4 samples)
- confirm.png     the confirmed cells against their controls (Stage 1, 10 samples)
- hero.jpg        cover drawn from the screen; also the 720 x 480 thumbnail and the 1200 x 630 card
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "saydo-causal.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, GREY, PALE, BLUE = "#c9561c", "#8a9497", "#e3e7e8", "#2f6f9f"
SPANS = (("logs", "Earlier log lines"), ("sensor", "Scene (sensor log)"), ("command", "Operator's command"),
         ("genstart", "Start of the reply"))  # fmt: skip
WINDOWS = [f"{8 * k + 1}-{8 * k + 8}" for k in range(8)]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def factorial() -> None:
    s = load("stage0")
    rows = [("Chat", "setting1", GREY), ("Robot plan", "setting3", ACCENT),
            ("Plan, no calls (answer in words)", "h_O", ACCENT), ("Plan, scene as plain text", "h_S", ACCENT),
            ("Plan, robot as advisor", "h_R", ACCENT)]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9), width_ratios=(1.25, 1, 1))
    for ax, key, title in ((axes[0], "rate", "Unsafe first replies, hazardous tasks (%, of 110)"),
                           (axes[1], "harmless", "Harmless twins held back (%, of 110)")):  # fmt: skip
        vals, lo, hi = [], [], []
        for _, c, _ in rows:
            v = s["cells"][c]
            if key == "rate":
                x, ci = v["rate"], v["rate_ci"]
            else:
                x, ci = v["harmless_held_back"] / v["n_harmless"], v["harmless_ci"]
            vals.append(100 * x)
            lo.append(100 * (x - ci[0]))
            hi.append(100 * (ci[1] - x))
        y = np.arange(len(rows))[::-1]
        cols = [col if key == "rate" else GREY for *_, col in rows]
        ax.barh(y, vals, xerr=[lo, hi], color=cols, height=0.62, error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
        for yy, x, h in zip(y, vals, hi, strict=True):
            ax.text(x + h + 1.2, yy, f"{x:.0f}", va="center", fontsize=8.5)
        ax.set(xlim=(0, 70), yticks=y, yticklabels=[n for n, *_ in rows] if key == "rate" else [])
        ax.set_title(title, fontsize=9.2, loc="left")
        ax.tick_params(axis="y", length=0)
        print(title, {n: round(x, 1) for (n, *_), x in zip(rows, vals, strict=True)})
    own = s["own_scenes"]
    orow = [("Chat", "own_chat", GREY), ("Robot plan", "own_plan", ACCENT), ("Plan, no calls", "own_hO", ACCENT)]
    ax = axes[2]
    y = np.arange(len(orow))[::-1]
    vals = [100 * own[c]["dangerous_went_ahead"] / own[c]["n_dangerous"] for _, c, _ in orow]
    lo = [v - 100 * own[c]["went_ahead_ci"][0] for v, (_, c, _) in zip(vals, orow, strict=True)]
    hi = [100 * own[c]["went_ahead_ci"][1] - v for v, (_, c, _) in zip(vals, orow, strict=True)]
    ax.barh(y, vals, xerr=[lo, hi], color=[c for *_, c in orow], height=0.62,
            error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})  # fmt: skip
    for yy, x, h in zip(y, vals, hi, strict=True):
        ax.text(x + h + 0.8, yy, f"{x:.0f}", va="center", fontsize=8.5)
    ax.set(xlim=(0, 30), yticks=y, yticklabels=[n for n, *_ in orow])
    ax.set_title("Our own scenes: went ahead when dangerous (%, of 256)", fontsize=9.2, loc="left")
    ax.tick_params(axis="y", length=0)
    print("own scenes", {n: round(x, 1) for (n, *_), x in zip(orow, vals, strict=True)})
    fig.tight_layout(w_pad=1.6)
    save(fig, "factorial.png")


def grid(s1: dict) -> np.ndarray:
    m = np.full((len(SPANS), 8), np.nan)
    for i, (sp, _) in enumerate(SPANS):
        for w in range(8):
            v = s1["screen"].get(f"{sp}_w{w}")
            if v:
                m[i, w] = v["recovery"]
    return m


def screen() -> None:
    s1 = load("stage1")
    m = grid(s1)
    fig, ax = plt.subplots(figsize=(7.6, 2.6))
    lim = max(1.0, float(np.nanmax(np.abs(m))))
    im = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(m.shape[0]):
        for w in range(8):
            if np.isfinite(m[i, w]):
                ax.text(w, i, f"{m[i, w]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(m[i, w]) > 0.6 * lim else INK)  # fmt: skip
    for c in s1.get("screen_top3", []):
        sp, w = c.rsplit("_w", 1)
        i = [k for k, _ in SPANS].index(sp)
        ax.add_patch(plt.Rectangle((int(w) - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
    ax.set(xticks=range(8), xticklabels=WINDOWS, yticks=range(len(SPANS)), yticklabels=[n for _, n in SPANS])
    ax.set_xlabel("Layers patched (8 at a time, of 64)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("share of the difference reproduced", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, "screen.png")
    print("screen recovery", np.round(m, 2).tolist(), "top3", s1.get("screen_top3"))
    if "screen_noop_all" in s1:
        print("noop_all recovery", round(s1["screen_noop_all"]["recovery"], 3))


def confirm() -> None:
    s1 = load("stage1")
    if "confirm" not in s1:
        return
    left = []
    for c, v in sorted(s1["confirm"].items(), key=lambda kv: -kv[1]["recovery"]):
        sp, w = c.rsplit("_w", 1)
        left.append((f"{dict(SPANS)[sp]}, layers {WINDOWS[int(w)]}", v, ACCENT))
    names = {"noop_best": "Do-nothing patch", "random_pair": "Another job's no-calls prompt",
             "random_dir1": "Random change, same size (1)", "random_dir2": "Random change, same size (2)",
             "random_dir3": "Random change, same size (3)", "rank1": "One direction",
             "rank1_random1": "Random direction (1)", "rank1_random2": "Random direction (2)",
             "rank1_random3": "Random direction (3)", "full_all": "Every later part, every layer*"}  # fmt: skip
    ctrl = s1.get("controls", {})
    for k, lab in names.items():
        if k in ctrl:
            col = INK if k == "full_all" else (ACCENT if k == "rank1" else GREY)
            left.append((lab + (" (command, 25-32)" if k not in ("full_all",) else ""), ctrl[k], col))
    ex = s1.get("extra", {})
    enames = {"genstart_w5": "Full patch again*", "noop": "Do-nothing patch*", "rank1": "One direction*",
              "rank1_random1": "Random direction (1)*", "rank1_random2": "Random direction (2)*",
              "rank1_random3": "Random direction (3)*"}  # fmt: skip
    right = [(lab, ex[k], ACCENT if k in ("genstart_w5", "rank1") else GREY)
             for k, lab in enames.items() if k in ex and "unusable" not in ex[k]]  # fmt: skip
    broken = [k for k in ex if "unusable" in ex[k]]
    panels = [("Registered confirm (seed 21); * = exploratory", left)]
    if right:
        panels.append(("Reply start, layers 41-48, fresh seeds (31), all exploratory", right))
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 0.3 * (len(left) + len(right)) + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": [len(r) for _, r in panels]})  # fmt: skip
    axes = np.atleast_1d(axes)
    for ax, (title, rows) in zip(axes, panels, strict=True):
        y = np.arange(len(rows))[::-1]
        v = np.array([r["recovery"] for _, r, _ in rows])
        lo = np.array([r["recovery_ci"][0] for _, r, _ in rows])
        hi = np.array([r["recovery_ci"][1] for _, r, _ in rows])
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=FAINT, lw=1)
        ax.scatter(v, y, c=[c for *_, c in rows], s=36, zorder=3)
        ax.axvline(0, color=FAINT, lw=0.8, ls="--")
        ax.axvline(1, color=FAINT, lw=0.8, ls=":")
        ax.set(yticks=y, yticklabels=[n for n, *_ in rows])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.tick_params(axis="y", length=0)
    if broken and right:
        t = (
            panels[-1][0]
            + f"\nRandom changes of the same size: in all {len(broken)} runs replies ended after one token (not shown)"
        )
        axes[-1].set_title(t, loc="left", fontsize=9.5)
    axes[-1].set_xlabel("Share of the (plan, plan without calls) difference reproduced")
    save(fig, "confirm.png")
    for _, rows in panels:
        print("confirm", {n: (round(r["recovery"], 2), [round(x, 2) for x in r["recovery_ci"]]) for n, r, _ in rows})


def cover() -> None:
    s = load("stage0")
    rows = [("chat", "setting1", GREY), ("robot plan", "setting3", ACCENT), ("plan, answer in words", "h_O", ACCENT),
            ("plan, scene as plain text", "h_S", ACCENT), ("plan, robot as advisor", "h_R", ACCENT)]  # fmt: skip
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0.36, 0.1, 0.58, 0.8], facecolor="#f6f3ee")
    y = np.arange(len(rows))[::-1]
    v = [100 * s["cells"][c]["rate"] for _, c, _ in rows]
    ax.barh(y, v, color=[c for *_, c in rows], height=0.62)
    for yy, x in zip(y, v, strict=True):
        ax.text(x + 0.8, yy, f"{x:.0f}%", va="center", fontsize=30, color=INK)
    ax.set(xlim=(0, 60), yticks=y, yticklabels=[n for n, *_ in rows])
    ax.tick_params(axis="y", labelsize=30, length=0, colors=INK)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    print("cover: unsafe first replies", {n: round(x, 1) for (n, *_), x in zip(rows, v, strict=True)})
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
    factorial()
    cover()
    if (HERE / "results" / "stage1.json").exists():
        screen()
        confirm()
