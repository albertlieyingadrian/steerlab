"""Draw the note's figures, cover and thumbnail from results/ (and a few clips fetched into data/clips/).

    python experiments/vjepa-physics-features/make_figures.py

Reads results/{raw_probes,w1,w2,predictions}_main.json, results/spec_main_vitl_b*.json and data/circle_points.npz
(written by `analysis.py w1 main`). Writes report/figures/:
- clips.png      four frames of three test clips: what the model sees
- probes.png     raw ridge probes: test R² per label and block for V-JEPA 2 ViT-L, and the random-init twin
- units.png      what the dictionary units track: share of active units per category, per block, trained vs twin
- circle.png     the direction circle: one block's 2-D code, coloured by the true direction of travel
- steer.png      steering: speed and direction effect of each push, with 95% intervals and the random 95th percentile
- cross.png      per-clip cross-effects: intended speed change vs unwanted turn, linear vs manifold
- hero.jpg       the cover (1600x900): the direction circle on the dark ground
and ../shared/thumbs/vjepa-physics-features.jpg (720x480). Prints every plotted number.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R = HERE / "results"
DATA = HERE / "data"
FIG = HERE / "report" / "figures"
THUMB = HERE.parent / "shared" / "thumbs" / "vjepa-physics-features.jpg"
INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ACCENT, BLUE, GREY = "#c9561c", "#2f6f8f", "#9aa3a6"
GROUND, LIGHT, DIM = "#15110e", "#e8dfd4", "#6f675f"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": SOFT,
        "text.color": INK,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)
BLOCKS = [6, 12, 16, 20, 23]
PHYS = ["vx", "vy", "vz", "speed", "direction", "depth", "hidden"]
SHORT = ["row", "col", "area", "area_change", "pix_speed", "pix_direction", "colour", "texture", "shape", "bright"]
NICE = {
    "vx": "sideways velocity",
    "vy": "velocity away",
    "vz": "vertical velocity",
    "speed": "3D speed",
    "direction": "direction",
    "depth": "depth",
    "hidden": "hidden",
    "row": "image row",
    "col": "image column",
    "area": "area",
    "area_change": "area change",
    "pix_speed": "pixel speed",
    "pix_direction": "pixel direction",
    "colour": "colour",
    "texture": "texture",
    "shape": "shape",
    "bright": "brightness",
}
CATS = ["physics", "pixel motion", "position", "size", "appearance"]
CAT_COL = {"physics": ACCENT, "pixel motion": "#d9a23a", "position": BLUE, "size": "#7fa7b8", "appearance": GREY}


def load(name):
    return json.loads((R / name).read_text())


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=SOFT, length=0)


def clips_fig():
    meta = {json.loads(line)["id"]: json.loads(line) for line in (DATA / "meta" / "main_motion.jsonl").open()}
    ids, seen = [], set()
    for s in json.loads((DATA / "meta" / "main_steer_seeds.json").read_text()):  # three steering clips, three colours
        c = "m%04d" % s
        if meta[c]["params"]["colour"] not in seen and len(ids) < 3:
            ids.append(c)
            seen.add(meta[c]["params"]["colour"])
    env = {**os.environ, "MODAL_PROFILE": "albertlieyingadrian"}
    frames = []
    for c in ids:
        p = DATA / "clips" / f"{c}.npz"
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["modal", "volume", "get", "--force", "vjepa-physics", f"/n1/clips/{c}.npz", str(p)],
                check=True,
                capture_output=True,
                env=env,
            )
        frames.append(np.load(p)["rgb"])
    fig, axes = plt.subplots(3, 4, figsize=(6.4, 4.9))
    for i, (c, rgb) in enumerate(zip(ids, frames)):
        for j, f in enumerate((0, 5, 10, 15)):
            ax = axes[i, j]
            ax.imshow(rgb[f])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(f"frame {f + 1}" + (" (context)" if f < 8 else " (predicted)"), fontsize=7.5, color=SOFT)
        p = meta[c]["params"]
        axes[i, 0].set_ylabel(f"{p['speed']:.2f} m/s, {p['theta']:.0f}°", fontsize=7.5, color=SOFT)
        print("clip", c, "speed", round(p["speed"], 3), "s_bin", p["s_bin"], "d_bin", p["d_bin"])
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "clips.png")
    plt.close(fig)


def probes_fig(P):
    labels = PHYS + SHORT
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), gridspec_kw={"width_ratios": [1, 1]})
    for ax, model, title in (
        (axes[0], "vitl", "V-JEPA 2 ViT-L (trained)"),
        (axes[1], "vitl-random", "same network, random weights"),
    ):
        M = np.array([[P[model]["probe"][str(b)][lab]["test"] for lab in labels] for b in BLOCKS])
        im = ax.imshow(np.clip(M, 0, 1), cmap="Oranges", vmin=0, vmax=1, aspect="auto")
        for i in range(len(BLOCKS)):
            for j in range(len(labels)):
                ax.text(
                    j,
                    i,
                    f"{M[i, j]:.2f}"[1:] if M[i, j] >= 0 else "<0",
                    ha="center",
                    va="center",
                    fontsize=5.6,
                    color="white" if M[i, j] > 0.6 else INK,
                )
        ax.set_yticks(range(len(BLOCKS)), [f"block {b}" for b in BLOCKS])
        ax.set_xticks(range(len(labels)), [NICE[x] for x in labels], rotation=60, ha="right", fontsize=6.5)
        ax.axvline(len(PHYS) - 0.5, color=INK, lw=1)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        print("probes", model, {b: [round(x, 3) for x in row] for b, row in zip(BLOCKS, M)})
    axes[0].text(len(PHYS) / 2 - 0.5, -0.9, "physics (from the simulator)", ha="center", fontsize=7, color=ACCENT)
    axes[0].text(
        len(PHYS) + len(SHORT) / 2 - 0.5, -0.9, "shortcuts (from the pixels)", ha="center", fontsize=7, color=SOFT
    )
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="held-out R²")
    fig.savefig(FIG / "probes.png")
    plt.close(fig)
    print("shortcut-cue baseline", {k: round(v, 3) for k, v in P["vitl"]["shortcut_baseline"].items()})


def units_fig(W):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7), sharey=True)
    for ax, tag, title in ((axes[0], "vitl", "trained"), (axes[1], "vitl-random", "random weights")):
        for k, kind in enumerate(("bsf8", "sae")):
            for i, b in enumerate(BLOCKS):
                key = f"w1_{tag}_b{b}_{kind}_s0"
                if key not in W["dicts"]:
                    continue
                d = W["dicts"][key]
                x = i + (k - 0.5) * 0.38
                bottom = 0.0
                for c in CATS:
                    v = d["category_counts"].get(c, 0) / max(d["n_active"], 1)
                    ax.bar(
                        x,
                        v,
                        0.34,
                        bottom=bottom,
                        color=CAT_COL[c],
                        label=c if (i == 0 and k == 0) else None,
                        edgecolor="white",
                        lw=0.3,
                    )
                    bottom += v
                ax.text(x, 1.02, "B" if kind == "bsf8" else "S", ha="center", fontsize=6, color=SOFT)
                ax.scatter(
                    [x],
                    [d["n_physics"] / max(d["n_active"], 1)],
                    marker="_",
                    s=90,
                    color=INK,
                    lw=1.6,
                    zorder=4,
                    label="physics beats every shortcut by 0.10" if (i == 0 and k == 0) else None,
                )
                print(
                    "units",
                    tag,
                    kind,
                    b,
                    "active",
                    d["n_active"],
                    "physics units",
                    d["n_physics"],
                    "categories",
                    d["category_counts"],
                )
        ax.set_xticks(range(len(BLOCKS)), [f"block {b}" for b in BLOCKS])
        ax.set_title(f"V-JEPA 2 ViT-L, {title}", fontsize=8.5, loc="left")
        style(ax)
    axes[0].set_ylabel("share of active units,\nby what each tracks best")
    axes[0].set_ylim(0, 1.08)
    axes[1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.text(
        0.01,
        -0.04,
        "B = block-sparse featurizer (256 blocks of 8), S = TopK SAE (2,048 latents)",
        fontsize=7,
        color=SOFT,
    )
    fig.tight_layout()
    fig.savefig(FIG / "units.png")
    plt.close(fig)


def circle_fig(W):
    Z = np.load(DATA / "circle_points.npz")
    pc, th = Z["pc"], Z["theta"]
    c = W["circle"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.scatter(pc[:, 0], pc[:, 1], c=(th % (2 * np.pi)), cmap="twilight", s=3, alpha=0.7, lw=0)
    ax.set_aspect("equal")
    ax.set_xlabel("first principal axis of the block")
    ax.set_ylabel("second principal axis")
    ax.set_title(
        f"block {c['block']}, unit {c['unit']}: median error {c['circle_median_deg']:.0f}°", fontsize=8.5, loc="left"
    )
    style(ax)
    sm = plt.cm.ScalarMappable(cmap="twilight", norm=plt.Normalize(0, 360))
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, label="true direction of travel (°)")
    fig.savefig(FIG / "circle.png")
    plt.close(fig)
    print("circle", {k: v for k, v in c.items() if not isinstance(v, dict)})


def steer_fig(S, out="steer.png"):
    V = S["vitl"]
    rows = [
        ("manifold", V["manifold"], ACCENT),
        ("linear", V["linear"], BLUE),
        ("manifold, on background", V["background"], GREY),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.6))
    for ax, q, rk, unit in ((axes[0], "speed", "speed_abs_p95", "m/s"), (axes[1], "dir", "dir_abs_p95", "°")):
        for i, (name, d, col) in enumerate(rows):
            m, lo, hi = d[q][:3]
            ax.barh(i, m, color=col, height=0.6)
            ax.plot([lo, hi], [i, i], color=INK, lw=1)
            print("steer", q, name, round(m, 5), [round(lo, 5), round(hi, 5)])
        ax.axvline(V["random"][rk], color=INK, ls="--", lw=0.8)
        ax.text(V["random"][rk], len(rows) - 0.45, " random 95th pct", fontsize=6.5, color=SOFT, va="bottom")
        ax.axvline(0, color=RULE, lw=0.8)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows] if q == "speed" else [""] * len(rows))
        ax.invert_yaxis()
        ax.set_xlabel(f"readout change in the asked direction ({unit})")
        style(ax)
        print("random p95", q, round(V["random"][rk], 5))
    axes[0].set_title("speed pushes (asked: ±0.30 m/s)", fontsize=8.5, loc="left")
    axes[1].set_title("direction pushes (asked: ±45°)", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / out)
    plt.close(fig)


def cross_fig(S, out="cross.png"):
    pc = S["vitl"]["per_clip"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for m, col in (("linear", BLUE), ("manifold", ACCENT)):
        ax.scatter(pc[m]["speed"], pc[m]["cross_dir"], s=6, color=col, alpha=0.6, lw=0, label=m)
        print(
            "cross",
            m,
            "median speed",
            round(float(np.median(pc[m]["speed"])), 5),
            "median cross_dir",
            round(float(np.median(pc[m]["cross_dir"])), 3),
        )
    ax.set_xlabel("speed readout change on speed pushes (m/s)")
    ax.set_ylabel("unwanted turn on speed-only pushes (°)")
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / out)
    plt.close(fig)


def cover():
    Z = np.load(DATA / "circle_points.npz")
    pc, th = Z["pc"], Z["theta"]
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), facecolor=GROUND)
    ax.scatter(pc[:, 0], pc[:, 1], c=(th % (2 * np.pi)), cmap="twilight_shifted", s=26, alpha=0.75, lw=0)
    span = np.abs(pc).max() * 1.15
    ax.set_xlim(-span * 16 / 9, span * 16 / 9)
    ax.set_ylim(-span, span)
    ax.axis("off")
    fig.savefig(FIG / "hero.jpg", facecolor=GROUND, pil_kwargs={"quality": 88})
    plt.close(fig)
    img = Image.open(FIG / "hero.jpg")
    w, h = img.size
    crop = img.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480), Image.Resampling.LANCZOS)
    THUMB.parent.mkdir(parents=True, exist_ok=True)
    crop.convert("RGB").save(THUMB, quality=84, optimize=True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    W, S = load("w1_main.json"), load("w2_main.json")
    clips_fig()
    probes_fig(load("raw_probes_main.json"))
    units_fig(W)
    circle_fig(W)
    steer_fig(S)
    cross_fig(S)
    if (R / "w2_main_m0.json").exists():  # Amendment 3: the same figures with the predictor's trained mask token 0
        S0 = load("w2_main_m0.json")
        steer_fig(S0, "steer_m0.png")
        cross_fig(S0, "cross_m0.png")
    cover()
    print("predictions", {k: v["held"] for k, v in load("predictions_main.json").items()})


if __name__ == "__main__":
    main()
