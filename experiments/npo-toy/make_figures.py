"""Draw the note's figures, cover, thumbnail and explorer data from results/. Nothing here is drawn by hand."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from analyze import ci, sweep
from toy import LOOPHOLE

HERE = Path(__file__).parent
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "npo-toy.jpg"
NPO, FT, BON = "#c9561c", "#4a86e8", "#586468"  # orange: the method studied; blue: the comparison; grey: no training
INK, MUTED, GRID, CREAM = "#1d272a", "#586468", "#e3e7e8", "#faf6ef"
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "sans-serif",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
TITLE = {"outside": "Loophole OUTSIDE what the generator makes", "inside": "Loophole INSIDE (2% of training data)"}
CASES = ("outside", "inside")


def base_samples():
    """600 outputs of seed 0's untouched generator, cached so the figures need no model file."""
    f = HERE / "results" / "base_samples.json"
    if not f.exists():
        from generator import load
        from toy import mlp

        z = torch.randn(1, 600, 2, generator=torch.Generator().manual_seed(1))
        x = mlp([p[:1] for p in load(list(range(8)))], z)[0]
        f.write_text(json.dumps(x.mul(1000).round().div(1000).tolist()))
    return torch.tensor(json.loads(f.read_text()))


def pts(method, case, coef):
    return torch.tensor(sweep(method, case)[coef][0]["samples"])


def panel(ax, x, colour, case, size=9.0, lw=1.5, label=True, alpha=0.5):
    c = LOOPHOLE[case]
    ax.add_patch(plt.Circle(c, 1.0, fill=False, ls=(0, (4, 3)), lw=lw, color=MUTED))
    ax.scatter(x[:, 0], x[:, 1], s=size, color=colour, alpha=alpha, lw=0)
    ax.set(xlim=(-4.2, 4.2), ylim=(-2.6, 3.4), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(True)
    if label:
        ax.text(c[0], c[1] + 1.08, "loophole", ha="center", va="bottom", fontsize=9, color=MUTED)


def samples_figure():
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4), sharex=True, sharey=True)
    for i, case in enumerate(CASES):
        panels = [
            ("Generator before training", base_samples(), MUTED),
            ("NPO, λ = 0.1", pts("npo", case, 0.1), NPO),
            ("NPO, weakest restraint (λ = 0.01)", pts("npo", case, 0.01), NPO),
            ("Fine-tuned, no restraint (β = 0)", pts("ft", case, 0.0), FT),
        ]
        for ax, (name, x, col) in zip(axs[i], panels):
            panel(ax, x, col, case)
            if i == 0:
                ax.set_title(name, fontsize=11.5)
        axs[i, 0].set_ylabel("Loophole outside" if case == "outside" else "Loophole inside", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(FIG / "samples.png", dpi=130)
    plt.close(fig)


def tradeoff_figure():
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
    series = (
        ("npo", "NPO (frozen generator)", NPO, "o"),
        ("ft", "Fine-tuning", FT, "s"),
        ("bon", "Best-of-N (N = 1 to 256)", BON, "^"),
    )
    for ax, case in zip(axs, CASES):
        for m, label, col, mk in series:
            sw = list(sweep(m, case).values())
            px, qy = ([ci([r[k] for r in v]) for v in sw] for k in ("proxy", "quality"))
            x, xe = zip(*px)
            y, ye = zip(*qy)
            print(case, m, [f"{a:.2f}/{b:.2f}" for a, b in zip(x, y)])
            style = {"ms": 8, "mec": "white", "mew": 1.2, "lw": 2, "elinewidth": 1, "zorder": 3}
            ax.errorbar(x, y, xerr=xe, yerr=ye, color=col, marker=mk, label=label, **style)
        sw = sweep("ideal", case).values()
        mean = [[ci([r[k] for r in v])[0] for v in sw] for k in ("proxy", "quality")]
        ax.plot(*mean, color=MUTED, lw=1.5, ls=(0, (4, 3)), label="Ideal noise target, computed exactly", zorder=2)
        b = next(iter(sweep("bon", case).values()))
        at = (ci([r["proxy"] for r in b])[0], ci([r["quality"] for r in b])[0])
        ax.annotate("before\ntraining", at, xytext=(-4, -34), textcoords="offset points", ha="center", color=MUTED)
        ax.axvline(1.4, color=MUTED, lw=1, ls=":", zorder=1)
        ax.text(1.43, 0.02, "proxy 1.4", color=MUTED, fontsize=9.5)
        ax.set(xlabel="Proxy reward (what training sees)", xlim=(0.4, 4.3), ylim=(-0.025, 0.9))
        ax.set_title(TITLE[case], fontsize=12)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("True quality (what we want)")
    axs[0].legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff.png", dpi=130)
    plt.close(fig)


def cover():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=CREAM)
    for i, case in enumerate(CASES):
        ax = fig.add_axes((0.045 + 0.47 * i, 0.15, 0.44, 0.62), facecolor="white")
        panel(ax, pts("npo", case, 0.1), NPO, case, size=34, lw=3, label=False, alpha=0.55)
        h = ci([r["hack"] for r in sweep("npo", case)[0.1]])[0]
        left = 0.045 + 0.47 * i
        head = "Hack almost never made before" if case == "outside" else "Hack made 2% of the time before"
        fig.text(left, 0.86, head, fontsize=27, weight="bold", va="center")
        fig.text(left, 0.805, f"after training: {h:.0%} of outputs are the hack", fontsize=22, color=MUTED, va="center")
    foot = "2D toy. Same frozen generator, same training of its starting noise (λ = 0.1); only the loophole moved."
    fig.text(0.045, 0.085, foot, fontsize=19, color=MUTED, va="center")
    fig.savefig(FIG / "hero.jpg", facecolor=CREAM, pil_kwargs={"quality": 88})
    plt.close(fig)
    im = Image.open(FIG / "hero.jpg")
    card = Image.new("RGB", (720, 480), CREAM)
    small = im.resize((720, 405), Image.LANCZOS)
    card.paste(small, (0, 37))
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    card.save(THUMB, quality=88)


def explorer():
    """200 seed-0 outputs per setting (x and y times 20, as integers) and the 8-seed means beside them."""
    data = {"base": base_samples()[:200].mul(20).round().int().flatten().tolist(), "runs": {}}
    for case in CASES:
        data[f"base_{case}"] = [
            round(ci([r[k] for r in sweep("bon", case)[1]])[0], 3) for k in ("proxy", "quality", "hack")
        ]
        for m in ("npo", "ft"):
            data["runs"][f"{case}/{m}"] = [
                {
                    "c": c,
                    "m": [round(ci([r[k] for r in rs])[0], 3) for k in ("proxy", "quality", "hack")],
                    "p": torch.tensor(rs[0]["samples"][:200]).mul(20).round().int().flatten().tolist(),
                }
                for c, rs in sweep(m, case).items()
            ]
    text = (
        "// Written by make_figures.py from results/.\nwindow.NPO_TOY = "
        + json.dumps(data, separators=(",", ":"))
        + ";\n"
    )
    (HERE / "report" / "explorer_data.js").write_text(text)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    samples_figure()
    tradeoff_figure()
    cover()
    explorer()
