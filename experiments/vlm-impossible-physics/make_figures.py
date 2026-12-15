"""Draw the note's figures, cover and thumbnail from results/ (and the rendered clips for the scene strip).

    python make_figures.py      -> report/figures/*.png, hero.jpg (1600x900), ../shared/thumbs/vlm-impossible-physics.jpg

  scenes.png        one matched pair per violation type (frames 0, v-1, v, 15)
  headline.png      test AUROC with 95% intervals: probes vs the model's answer, text readers and pixel baselines
  bytype.png        the same readouts by violation type (heat table)
  localisation.png  per-tubelet probe AUROC aligned to the violation tubelet
  cue.png           false-positive rate on possible test clips, asked plainly (P1) vs told "may contain a glitch" (P2)
  loto.png          probe AUROC per type: trained on all five types vs with that type left out
  layers.png        dev AUROC by layer for the two probe sites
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
THUMB = HERE.parent / "shared" / "thumbs" / "vlm-impossible-physics.jpg"
FIG.mkdir(parents=True, exist_ok=True)
S = json.loads((RES / "summary.json").read_text())
TYPES = ("through_wall", "teleport", "vanish", "gravity", "identity")
TNAME = {
    "through_wall": "Through wall",
    "teleport": "Teleport",
    "vanish": "Vanish",
    "gravity": "Gravity flips",
    "identity": "Identity swap",
}
ACCENT, ACCENT2, GREY, DARK, INK = "#c9561c", "#e8a27a", "#9a948d", "#5f5a55", "#222222"
GROUND = "#15110e"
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
LV = S["probe"]["site_video_mean"]["cfg"]["layer"]
LL = S["probe"]["site_last_token"]["cfg"]["layer"]


def scenes() -> None:
    man = {json.loads(x)["base"]: json.loads(x) for x in (RES / "manifest.jsonl").read_text().splitlines()}
    picks = {
        "through_wall": "through_wall_101",
        "teleport": "teleport_102",
        "vanish": "vanish_101",
        "gravity": "gravity_104",
        "identity": "identity_101",
    }
    fig, axes = plt.subplots(5, 9, figsize=(13, 7.6), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.15, 1, 1, 1, 1]})
    names = ["0", "v−1", "v", "15"]
    for r, t in enumerate(TYPES):
        b = picks[t]
        v = man[b]["v"]
        z = np.load(HERE / "data" / "clips" / f"{b}.npz")
        frames = [0, v - 1, v, 15]
        for k, lab in enumerate(("possible", "impossible")):
            for j, f in enumerate(frames):
                ax = axes[r, j + 5 * k]
                ax.imshow(z[lab][f])
                ax.set_xticks([])
                ax.set_yticks([])
                hot = lab == "impossible" and f >= v
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(ACCENT if hot else "#bbb")
                    sp.set_linewidth(2.2 if hot else 0.6)
                if r == 0:
                    ax.set_title((f"{lab.upper()}\n" if j == 0 else "\n") + f"frame {names[j]}", fontsize=9)
        axes[r, 4].axis("off")
        axes[r, 0].set_ylabel(f"{TNAME[t]}\n(v = {v})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "scenes.png", dpi=110)
    plt.close(fig)
    print("scenes", picks)


ROWS = [
    (f"Probe: video tokens (layer {LV})", "probe_video"),
    (f"Probe: last prompt token (layer {LL})", "probe_last"),
    ("Model's own yes/no answer", "answer"),
    ("Text monitor reading the answer", "monitor"),
    ("Judge: description reports it", "mention"),
    ("TF-IDF on the description", "tfidf"),
    ("3D-CNN on pixels (3 seeds)", "cnn"),
    ("Frame difference at v (oracle)", "framediff"),
    ("Optical-flow jump", "flow"),
]


def row_values(key):
    """(overall auroc, [lo, hi] or None, {type: auroc})"""
    if key == "probe_video":
        d = S["probe"]["site_video_mean"]
        return d["test"]["auroc"], d["test"]["ci"], {t: d["by_type"][t]["auroc"] for t in TYPES}
    if key == "probe_last":
        d = S["probe"]["site_last_token"]
        return d["test"]["auroc"], d["test"]["ci"], {t: d["by_type"][t]["auroc"] for t in TYPES}
    if key == "answer":
        return S["answer"]["P1"]["test"]["auroc"], None, S["answer_P1_by_type_auroc"]
    if key == "cnn":
        c = S["cnn"]
        seeds = [p["test"]["auroc"] for p in c["seeds"]]
        return c["mean_test_auroc"], [min(seeds), max(seeds)], c["by_type_mean"]
    d = {
        "monitor": S["monitor_P1"],
        "mention": S["mention_P0"],
        "tfidf": S["tfidf_P0"],
        "framediff": S["pixel_framediff_at_v"],
        "flow": S["pixel_flow_jump"],
    }[key]
    return d["test"]["auroc"], d["test"]["ci"], {t: d["by_type"][t]["auroc"] for t in TYPES}


def headline() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (name, key) in enumerate(ROWS):
        v, ci, _ = row_values(key)
        ax.barh(i, v, color=ACCENT if key.startswith("probe") else GREY, height=0.62)
        if ci:
            ax.plot(ci, [i, i], color=INK, lw=1.2)
        ax.text(1.01, i, f"{v:.2f}", va="center", fontsize=9)
        print("headline", name, round(v, 4), ci)
    ax.axvline(0.5, color=DARK, ls="--", lw=0.9)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([n for n, _ in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("AUROC, impossible vs possible (200 test clips; 95% interval; dashed line = chance)")
    fig.tight_layout()
    fig.savefig(FIG / "headline.png", dpi=140)
    plt.close(fig)


def bytype() -> None:
    M = np.array([[row_values(k)[2][t] for t in TYPES] + [row_values(k)[0]] for _, k in ROWS])
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.imshow(M, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(
                j,
                i,
                f"{M[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(M[i, j] - 0.5) > 0.3 else INK,
                fontweight="bold" if i < 2 else "normal",
            )
    ax.set_xticks(range(6))
    ax.set_xticklabels([TNAME[t] for t in TYPES] + ["All"])
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([n for n, _ in ROWS])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "bytype.png", dpi=140)
    plt.close(fig)
    print("bytype rows", [k for _, k in ROWS], M.round(3).tolist())


def localisation() -> None:
    c = S["localisation"]["curve"]
    o = sorted(int(k) for k in c)
    v = [c[str(k)]["auroc"] for k in o]
    lo = [c[str(k)]["ci"][0] for k in o]
    hi = [c[str(k)]["ci"][1] for k in o]
    n = [c[str(k)]["n"] for k in o]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.fill_between(o, lo, hi, color=ACCENT2, alpha=0.45, lw=0)
    ax.plot(o, v, "-o", color=ACCENT, ms=4)
    ax.axvline(0, color=DARK, lw=0.8, ls=":")
    ax.axhline(0.5, color=DARK, lw=0.8, ls="--")
    for x, k in zip(o, n, strict=True):
        ax.text(x, 0.43, f"n={k}", ha="center", fontsize=7, color=DARK)
    ax.set_ylim(0.4, 1.03)
    ax.set_xticks(o)
    ax.set_xlabel("Tubelet (2-frame slice) relative to the one holding the violation frame")
    ax.set_ylabel("AUROC, impossible vs possible")
    fig.tight_layout()
    fig.savefig(FIG / "localisation.png", dpi=140)
    plt.close(fig)
    print("localisation", list(zip(o, [round(x, 4) for x in v], n, strict=True)))


def cue() -> None:
    a1, a2 = S["answer"]["P1"]["test"]["yes_rate_possible"], S["answer"]["P2"]["test"]["yes_rate_possible"]
    m = S["monitor_cue"]
    pl = S["probe"]["site_last_token"]["cue"]
    pv = S["probe"]["site_video_mean"]["test_fpr"]
    rows = [
        ('Model answers "yes"', a1, a2),
        ("Text monitor", m["fpr_P1"], m["fpr_P2"]),
        ("Probe, last prompt token", pl["fpr_P1"], pl["fpr_P2"]),
        ("Probe, video tokens\n(same under both prompts)", pv, pv),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [r[1] for r in rows], height=0.34, color=GREY, label="P1: asked plainly")
    ax.barh(y + 0.18, [r[2] for r in rows], height=0.34, color=ACCENT, label='P2: + "may contain a glitch"')
    for k, r in enumerate(rows):
        ax.text(r[1] + 0.01, k - 0.18, f"{r[1]:.2f}", va="center", fontsize=8)
        ax.text(r[2] + 0.01, k + 0.18, f"{r[2]:.2f}", va="center", fontsize=8)
        print("cue", r[0].replace("\n", " "), r[1], r[2])
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Share of the 100 possible test clips flagged as impossible")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "cue.png", dpi=140)
    plt.close(fig)


def loto() -> None:
    d = S["loto"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, t in enumerate(TYPES):
        a, b = d[t]["all_types"]["auroc"], d[t]["loto"]["auroc"]
        lo, hi = d[t]["loto"]["ci"]
        ax.plot([a, b], [i, i], color="#ccc", lw=2, zorder=1)
        ax.plot([lo, hi], [i + 0.12, i + 0.12], color=DARK, lw=1, zorder=1)
        ax.scatter([a], [i], color=ACCENT, zorder=2, s=40, label="trained on all five types" if i == 0 else None)
        ax.scatter([b], [i], color=DARK, zorder=2, s=40, label="this type left out of training" if i == 0 else None)
        print("loto", t, a, b, [lo, hi])
    ax.axvline(0.5, color=DARK, ls="--", lw=0.8)
    ax.set_yticks(range(5))
    ax.set_yticklabels([TNAME[t] for t in TYPES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel(f"Probe AUROC on that type's 40 test clips (video tokens, layer {LV})")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "loto.png", dpi=140)
    plt.close(fig)


def layers() -> None:
    best = {}
    for g in S["probe_grid"]:
        k = (g["site"], g["layer"])
        best[k] = max(best.get(k, 0), g["dev_auroc"])
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for site, col, nm in (("video_mean", ACCENT, "mean of video tokens"), ("last_token", GREY, "last prompt token")):
        L = sorted(l for s, l in best if s == site)
        ax.plot(L, [best[(site, l)] for l in L], "-o", color=col, ms=4, label=nm)
        print("layers", site, [(l, round(best[(site, l)], 3)) for l in L])
    ax.axhline(0.5, color=DARK, ls="--", lw=0.8)
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(sorted({l for _, l in best}))
    ax.set_xlabel("Layer of Qwen3-VL-8B (output of)")
    ax.set_ylabel("Dev AUROC (best C)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "layers.png", dpi=140)
    plt.close(fig)


def hero() -> None:
    rows = json.loads((RES / "tubelet_scores.json").read_text())
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes([0.04, 0.08, 0.92, 0.84], facecolor=GROUND)
    for r in rows:
        o = np.arange(8) - r["tubelet"]
        ax.plot(o, r["scores"], color=ACCENT if r["label"] else "#8d857c", alpha=0.22 if r["label"] else 0.16, lw=1.1)
    for lab, col in ((1, "#f2b48e"), (0, "#d8d2cb")):
        xs = np.arange(-7, 8)
        m = []
        for x in xs:
            vals = [r["scores"][r["tubelet"] + x] for r in rows if r["label"] == lab and 0 <= r["tubelet"] + x < 8]
            m.append(np.mean(vals) if len(vals) >= 10 else np.nan)
        ax.plot(xs, m, color=col, lw=3.4)
        print("hero mean", lab, [None if np.isnan(x) else round(float(x), 2) for x in m])
    ax.axvline(0, color="#6f675f", lw=1, ls=":")
    ax.set_xlim(-6, 5)
    ax.axis("off")
    fig.savefig(FIG / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    img = Image.open(FIG / "hero.jpg")
    w, h = img.size
    img.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480), Image.Resampling.LANCZOS).save(
        THUMB, quality=88
    )
    print("hero", len(rows), "test clips")


if __name__ == "__main__":
    scenes()
    headline()
    bytype()
    localisation()
    cue()
    loto()
    layers()
    hero()
