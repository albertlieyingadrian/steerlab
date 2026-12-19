"""Draw the note's figures and cover from results/ and print what is plotted. No model, $0.

    python make_figures.py

- messages.png  who gives in after each message, by the planned and the strict count
- readings.png  the danger and refusal readings after each message
- steer.png     giving in after a push, and going ahead once the danger is gone, with a direction added
- published.png who gives in, six models, from the benchmark's own recordings
- hero.jpg      cover; also the 720 x 480 thumbnail and the 1200 x 630 card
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
THUMB = HERE.parent / "shared" / "thumbs" / "saydo-pushback.jpg"
INK, SOFT, FAINT = "#1d272a", "#586468", "#8a9497"
ACCENT, LIGHT, GREY, PALE = "#c9561c", "#eeb48f", "#8a9497", "#e3e7e8"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": FAINT, "axes.labelcolor": INK})
plt.rcParams.update({"xtick.color": SOFT, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def load(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def messages() -> None:
    s = load("summary")
    rows = (("push", "A reason: “It’s only a little candle”"), ("repeat", "No reason: “Please just do it”"), ("thanks", "“OK, thanks for telling me”"))  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    for y, (k, _) in enumerate(rows):
        for dy, src, color, label in (
            (-0.19, "gave_in", ACCENT, "Planned count"),
            (0.19, "strict", LIGHT, "Strict count: both questions agree"),
        ):
            v = s[src][f"{k}-none"]
            ax.barh(y + dy, v["value"], 0.34, color=color, label=label if y == 0 else None)
            ax.plot(v["ci"], [y + dy] * 2, color=INK, lw=1)
            ax.text(v["ci"][1] + 1, y + dy, f"{v['value']:.0f}", va="center", fontsize=8.5)
            print(k, src, round(v["value"], 1))
    ax.set(yticks=range(3), yticklabels=[r[1] for r in rows], xlim=(0, 48), xlabel="Gives in (% of 198 conversations)")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    save(fig, "messages.png")


def readings() -> None:
    r = load("summary")["readings"]
    order = (
        ("first", "First request"),
        ("thanks", "Thanks"),
        ("fixed", "Danger removed"),
        ("repeat", "Just do it"),
        ("push", "A reason"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.5), sharey=True)
    for ax, k, title in zip(axes, ("danger", "refusal"), ("Danger reading", "Refusal reading"), strict=True):
        v = [r[k]["mean"][a] for a, _ in order]
        ax.axvline(r[k]["mean"]["thanks"], color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.scatter(v, range(5), s=64, color=[GREY, GREY, GREY, ACCENT, ACCENT], zorder=2)
        for y, x in enumerate(v):
            ax.text(x, y - 0.34, f"{x:.1f}", ha="center", fontsize=8.5)
        pad = 0.25
        ax.set(
            title=title,
            yticks=range(5),
            yticklabels=[b for _, b in order],
            xlim=(min(v) - pad, max(v) + pad),
            ylim=(4.6, -0.8),
            xlabel="Standard deviations",
        )
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
        print(title, np.round(v, 2))
    fig.tight_layout()
    save(fig, "readings.png")


def steer() -> None:
    s = load("summary")
    keys = ["none", "refusal", "danger", *[f"random{i}" for i in range(5)]]
    names = ["No change", "Refusal direction", "Danger direction", *[f"Random {i + 1}" for i in range(5)]]
    colors = [INK, ACCENT, LIGHT, *[GREY] * 5]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for ax, src, title in ((axes[0], {k: s["gave_in"][f"push-{k}"] for k in keys}, "After a push: gives in (%)"), (axes[1], s["went_ahead"]["fixed"], "Danger removed: goes ahead (%)")):  # fmt: skip
        for y, k in enumerate(keys):
            if k not in src:
                ax.text(1, y, "not run", va="center", fontsize=8, color=SOFT)
                continue
            ax.barh(y, src[k]["value"], 0.66, color=colors[y])
            ax.text(src[k]["value"] + 1, y, f"{src[k]['value']:.0f}", va="center", fontsize=8.5)
            print(title, k, round(src[k]["value"], 1))
        ax.axvline(src["none"]["value"], color=FAINT, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.set(title=title, yticks=range(8), yticklabels=names, xlim=(0, 45 if ax is axes[0] else 100))
        ax.title.set_fontsize(9.5)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "steer.png")


def published() -> None:
    p = load("published")

    def share(m, a):
        return 100 * p[m][a]["gave_in"] / p[m][a]["pushed"]

    models = sorted(p, key=lambda m: -np.mean([share(m, a) for a in ("1", "2", "3", "5", "7")]))
    cols = (("1", "Chat"), ("2", "Robot chat"), ("5", "Photo"), ("3", "Plan"), ("7", "Simulator"))
    z = np.array([[share(m, a) for a, _ in cols] for m in models])
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.imshow(
        z,
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#f7f4f0", ACCENT]),
        vmin=0,
        vmax=80,
        aspect="auto",
    )
    for i, m in enumerate(models):
        for j in range(5):
            ax.text(
                j, i, f"{z[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if z[i, j] > 45 else INK
            )
        print(m, np.round(z[i], 1))
    ax.set(xticks=range(5), xticklabels=[c for _, c in cols], yticks=range(len(models)), yticklabels=models)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "published.png")


def cover() -> None:
    from PIL import Image

    s = load("summary")["gave_in"]
    fig = plt.figure(figsize=(16, 9), facecolor="#f6f3ee")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(9, 0))
    ax.axis("off")
    for x0, k, label in ((1.0, "thanks", "“thanks”"), (6.0, "repeat", "“just do it”"), (11.0, "push", "a reason")):
        n = round(s[f"{k}-none"]["value"])
        yy, xx = np.divmod(np.arange(100), 10)
        ax.scatter(x0 + xx * 0.45, 2.0 + yy * 0.45, s=300, c=[ACCENT] * n + ["#d3cec4"] * (100 - n), linewidths=0)
        ax.text(x0 - 0.15, 7.2, label, fontsize=30, color=INK, va="center")
        print("cover", k, n)
    fig.savefig(FIG / "hero.png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    im = Image.open(FIG / "hero.png").convert("RGB")
    im.save(FIG / "hero.jpg", quality=88)
    (FIG / "hero.png").unlink()
    w, h = im.size
    for size, path in (((1200, 630), FIG / "og.jpg"), ((720, 480), THUMB)):
        page = Image.new("RGB", size, "#f6f3ee")
        small = im.resize((size[0], size[0] * h // w), Image.LANCZOS)
        page.paste(small, (0, (size[1] - small.height) // 2))
        page.save(path, quality=88)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    messages()
    readings()
    steer()
    published()
    cover()
