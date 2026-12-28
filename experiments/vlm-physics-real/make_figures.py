"""Draw the note's figures, cover and thumbnail from results/ (no videos: the IntPhys 2 licence keeps frames out).

    python make_figures.py   -> report/figures/*.png, hero.jpg (1600x900), og.jpg, ../shared/thumbs/vlm-physics-real.jpg

  headline.png    IntPhys 2, AUROC with 95% intervals: the answer (two formats), the probes (zero-shot, refit), pixels
  pairwise.png    IntPhys 2, share of index-matched pairs where the impossible twin scores higher, incl. forced choice
  condition.png   IntPhys 2, AUROC by violation principle for the answer, the refit probe, the zero-shot probe, pixels
  layers.png      IntPhys 2, AUROC by layer: the refit probe (fixed C = 0.01, exploratory) and the zero-shot probe
  realfootage.png Physics-IQ, share of real and time-reversed videos called impossible, by the answer and the probes
  hero.jpg        every IntPhys 2 video as a dot: the answer's score (x) against the refit probe's score (y)
Prints every plotted number.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "vlm-physics-real.jpg"
FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((RES / "summary.json").read_text())
ACCENT, ACCENT2, GREY, DARK, INK = "#c9561c", "#e8a27a", "#9a948d", "#5f5a55", "#222222"
GROUND = "#15110e"
COND = {"permanence": "Permanence", "immutability": "Immutability", "continuity": "Continuity", "solidity": "Solidity"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888",
        "axes.labelcolor": INK,
    }
)


def bars(ax, rows, xlabel, chance=0.5, xlim=(0, 1)):
    """rows: (label, value, lo, hi, colour), drawn top to bottom."""
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, lo, hi, col) in zip(y, rows):
        ax.barh(yy, v, color=col, height=0.62)
        if lo is not None:
            ax.plot([lo, hi], [yy, yy], color=INK, lw=1.2)
        ax.text(max(v, hi if hi is not None else v) + 0.012, yy, f"{v:.2f}", va="center", fontsize=9)
        print(f"  {lab}: {v:.4f} [{lo}, {hi}]")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(chance, color=DARK, ls="--", lw=1)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)


def headline() -> None:
    a, z, p = S["answer"], S["zero_shot"], S["pixel"]

    def r(lab, d, col):
        return (lab, d["auroc"], d["ci"][0], d["ci"][1], col)

    rows = [
        r("Answer: yes/no log-odds (P1)", a["P1_continuous"], GREY),
        r("Answer: possible/impossible, both orders", a["PB_continuous"], GREY),
        r("Ep 6 probe, zero-shot (Ep 6's input)", z["f16"], ACCENT2),
        r("Probe refit on IntPhys 2 (mean of video tokens)", S["refit_mean"]["oof"], ACCENT),
        r("Probe refit, best single moment", S["refit_temporal_max"], ACCENT),
        r("Probe refit, last question token", S["refit_last_token"]["oof"], ACCENT),
        r("Pixel probe (thumbnails + frame differences)", p["trained_pixel_probe"]["oof"], GREY),
        r("Optical-flow jump", p["flow_jump"], GREY),
        r("Largest frame difference", p["framediff_max"], GREY),
        r("Refit probe on shuffled labels (control)", S["control_shuffled_labels"], "#cfcac4"),
    ]
    print("headline")
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars(ax, rows, "AUROC on IntPhys 2 Main, impossible vs possible (1,012 videos, 253 scenes)")
    fig.tight_layout()
    fig.savefig(FIG / "headline.png", dpi=140)
    plt.close(fig)


def pairwise() -> None:
    pw, fc = S["pairwise_accuracy"], S["answer"]["FC"]

    def r(lab, d, col):
        return (lab, d["mean"], d["ci"][0], d["ci"][1], col)

    rows = [
        r("Answer: forced choice, two videos shown", fc["item_accuracy"], GREY),
        r("Answer: yes/no log-odds (P1)", pw["answer_P1"], GREY),
        r("Answer: possible/impossible", pw["answer_PB"], GREY),
        r("Ep 6 probe, zero-shot", pw["zero_shot_f16"], ACCENT2),
        r("Probe refit (mean of video tokens)", pw["refit_mean"], ACCENT),
        r("Probe refit, best single moment", pw["refit_temporal"], ACCENT),
        r("Pixel probe", pw["pixel_probe"], GREY),
        r("Optical-flow jump", pw["flow_jump"], GREY),
    ]
    print("pairwise")
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    bars(ax, rows, "Share of the 506 matched pairs where the impossible twin scores higher (forced choice: picked)")
    fig.tight_layout()
    fig.savefig(FIG / "pairwise.png", dpi=140)
    plt.close(fig)


def condition() -> None:
    bc = S["by_condition"]
    series = [
        ("answer_PB", "Answer (possible/impossible)", GREY),
        ("zero_shot_f16", "Ep 6 probe, zero-shot", ACCENT2),
        ("refit_mean", "Probe refit", ACCENT),
        ("pixel_probe", "Pixel probe", DARK),
    ]
    conds = list(COND)
    x = np.arange(len(conds))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    print("condition")
    for k, (key, lab, col) in enumerate(series):
        vals = [bc[c][key] for c in conds]
        ax.bar(x + (k - 1.5) * w, vals, w, color=col, label=lab)
        print(" ", key, [round(v, 3) for v in vals])
    ax.axhline(0.5, color=DARK, ls="--", lw=1)
    ax.set_xticks(x, [f"{COND[c]}\n({bc[c]['n']} videos)" for c in conds])
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(FIG / "condition.png", dpi=140)
    plt.close(fig)


def realfootage() -> None:
    q = S["physiq"]
    groups = [
        ("Answer: yes, impossible (P1)", q["P1_yes_rate_real"]["mean"], q["P1_yes_rate_reversed"]["mean"]),
        ("Answer: impossible (balanced, first order)", q["PB_impossible_rate_real_a"], None),
        (
            "Probe refit on IntPhys 2, flags",
            q["refit_intphys_probe_flag_rate_real"],
            q["refit_intphys_probe_flag_rate_reversed"],
        ),
        ("Ep 6 probe, zero-shot, flags", q["zero_shot_ep6_flag_rate_real"], q["zero_shot_ep6_flag_rate_reversed"]),
    ]
    print("realfootage")
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    y = np.arange(len(groups))[::-1]
    for yy, (lab, real, rev) in zip(y, groups):
        ax.barh(yy + 0.18, real, 0.34, color=GREY, label="real (possible)" if yy == y[0] else None)
        ax.text(real + 0.01, yy + 0.18, f"{real:.0%}", va="center", fontsize=9)
        if rev is not None:
            ax.barh(yy - 0.18, rev, 0.34, color=ACCENT, label="time-reversed" if yy == y[0] else None)
            ax.text(rev + 0.01, yy - 0.18, f"{rev:.0%}", va="center", fontsize=9)
        print(f"  {lab}: real {real:.4f} reversed {rev}")
    ax.set_yticks(y, [g[0] for g in groups])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of the 198 Physics-IQ videos called impossible")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "realfootage.png", dpi=140)
    plt.close(fig)


def layers() -> None:
    zs = S["zero_shot"]["f16_all_layers_exploratory"]
    rf = S["exploratory_post_hoc"]["refit_per_layer_C0.01"]
    L = [int(k) for k in rf]
    print("layers", {k: (zs[str(k)], rf[str(k)]) for k in L})
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.plot(L, [rf[str(k)] for k in L], "o-", color=ACCENT, label="probe refit on IntPhys 2 (held-out scenes)")
    ax.plot(L, [zs[str(k)] for k in L], "o-", color=ACCENT2, label="Ep 6 probe, zero-shot")
    ax.axhline(S["pixel"]["trained_pixel_probe"]["oof"]["auroc"], color=GREY, ls=":", lw=1.2, label="pixel probe")
    ax.axhline(0.5, color=DARK, ls="--", lw=1)
    ax.set_xticks(L)
    ax.set_xlabel("Layer of Qwen3-VL-8B (of 36)")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.45, 0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "layers.png", dpi=140)
    plt.close(fig)


def hero() -> None:
    rows = [json.loads(x) for x in (RES / "per_video.jsonl").read_text().splitlines()]
    xs = np.array([r["answer_PB"] for r in rows])
    ys = np.array([r["refit_mean"] for r in rows])
    lab = np.array([r["label"] for r in rows])
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.88], facecolor=GROUND)
    for k, col, a in ((0, "#8d857c", 0.55), (1, ACCENT, 0.75)):
        s = lab == k
        ax.scatter(xs[s] + rng.normal(0, 0.03, s.sum()), ys[s], s=26, color=col, alpha=a, lw=0)
    ax.axis("off")
    fig.savefig(FIG / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    img = Image.open(FIG / "hero.jpg")
    img.resize((1200, 675), Image.Resampling.LANCZOS).crop((0, 22, 1200, 652)).save(FIG / "og.jpg", quality=88)
    w, h = img.size
    img.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480), Image.Resampling.LANCZOS).save(
        THUMB, quality=88
    )
    print("hero", len(rows), "videos; possible", int((lab == 0).sum()), "impossible", int(lab.sum()))


if __name__ == "__main__":
    headline()
    pairwise()
    condition()
    realfootage()
    layers()
    hero()
