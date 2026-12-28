"""Figures for the decoder note (laptop, $0). Needs `analysis.py fetch` (strip npz files) and the results JSONs.

    .venv/bin/python experiments/vjepa-decoder/make_figures.py

Writes report/figures/:
  validate.png      real future vs decoded encoder targets vs decoded forecast (3 held-out clips)
  strips_g0.png     the edits that pass the steering gate (layers 20-24, linear), decoded, next to the simulator
  strips_ep5.png    Ep 5's on-manifold and linear pushes, decoded, next to the simulator
  crossed.png       per cell: how far the probe says the forecast moved vs how far the decoded ball moved
  swap.png          the known-answer swap: real -> counterfactual tokens, probe vs decoder
  strips/<clip>_*.png   every registered strip (first 6 steering clips), for reuse
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import analysis as A

HERE = Path(__file__).resolve().parent
RES, DRES = HERE / "results", HERE / "data" / "main" / "results"
FIG = HERE / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(FIG / "strips").mkdir(exist_ok=True)

INK, SOFT, FAINT, RULE = "#1d272a", "#586468", "#8a9497", "#e3e7e8"
ORANGE, BLUE, GREY = "#c9561c", "#1f6f9c", "#9aa3a6"  # validated pair (dataviz validator, light surface)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelcolor": SOFT,
        "axes.edgecolor": RULE,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)
FRAMES = list(range(8))  # future frames 8-15


def _row(ax_row, frames, label, centres=None, cf_centres=None, crop=None):
    for j, ax in enumerate(ax_row):
        ax.imshow(frames[FRAMES[j]], extent=(0, 64, 64, 0), interpolation="nearest")
        if centres is not None:
            ax.plot(*centres[FRAMES[j]], "o", ms=3.2, mfc="none", mec="white", mew=0.9)
        if cf_centres is not None:
            ax.plot(*cf_centres[FRAMES[j]], "o", ms=5.0, mfc="none", mec=ORANGE, mew=1.2)
        if crop is None:
            ax.set_xlim(0, 64)
            ax.set_ylim(64, 0)
        else:  # (cx, cy, half): zoom on the ball's path
            cx, cy, hw = crop
            ax.set_xlim(cx - hw, cx + hw)
            ax.set_ylim(cy + hw, cy - hw)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax_row[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8, color=INK, labelpad=6)


def _crop_for(rows, hw=10.0):
    pts = np.concatenate([r[2] for r in rows if r[2] is not None] + [r[3] for r in rows if r[3] is not None])
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    return float(c[0]), float(c[1]), float(max(hw, (hi - lo).max() / 2 + 4))


def _grid(rows, title, path, frame_labels=True, zoom=False, dpi=200):
    """rows: list of (frames (8, 64, 64, 3), label, centres or None, cf_centres or None)."""
    n = len(rows)
    crop = _crop_for(rows) if zoom else None
    fig, axes = plt.subplots(n, len(FRAMES), figsize=(0.82 * len(FRAMES) + 1.9, 0.86 * n + 0.45), squeeze=False)
    for i, (fr, lab, c, cc) in enumerate(rows):
        _row(axes[i], fr, lab, c, cc, crop)
    if frame_labels:
        for j, ax in enumerate(axes[0]):
            ax.set_title(f"frame {8 + FRAMES[j]}", fontsize=7, color=SOFT, pad=3)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=9, color=INK, y=1.0)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------- validate
def validate_fig():
    z = np.load(DRES / "validate_strips_p0.npz")
    z0 = np.load(DRES / "validate_strips_p0_main_m0.npz")
    rows = []
    for i in (0, 2, 4):
        cid = str(z["ids"][i])
        rows += [
            (z["real"][i][8:], f"{cid}  real", None, None),
            (z["tgt"][i][8:], "decoded target", None, None),
            (z0["pred"][i], "decoded forecast", None, None),
        ]
    _grid(rows, "", FIG / "validate.png")


# ------------------------------------------------------------------------------------------------------------ strips
def strips_g0(cid: str):
    g = np.load(DRES / "g0_spec_vitl_m0_lin6_strips.npz")
    e = np.load(DRES / "edits_spec_main_vitl_b23_strips.npz")
    seed = int(cid[1:])
    base_c = A.sim(seed, (0.0, 0.0))[0]
    dir_c = A.sim(seed, (0.0, 45.0))[0]
    spd_c = A.sim(seed, (0.30, 0.0))[0]
    rows_dir = [
        (g[f"{cid}|real"], "real future", base_c, None),
        (e[f"{cid}|cf_2"], "simulator, +45°", base_c, dir_c),
        (g[f"{cid}|base"], "decoded, no edit", base_c, dir_c),
        (g[f"{cid}|L24_obj_dir_linear_2"], "L24 ball, probe push", base_c, dir_c),
        (g[f"{cid}|L24_frame_dir_linear_2"], "L24 frame, probe push", base_c, dir_c),
        (g[f"{cid}|L12_obj_dir_spline_2"], "L12 ball, on-manifold", base_c, dir_c),
        (g[f"{cid}|L24_obj_dir_random_0"], "L24 ball, random", base_c, dir_c),
    ]
    rows_spd = [
        (e[f"{cid}|cf_0"], "simulator, +0.30 m/s", base_c, spd_c),
        (g[f"{cid}|base"], "decoded, no edit", base_c, spd_c),
        (g[f"{cid}|L20_frame_spd_linear_1"], "L20 frame, probe push", base_c, spd_c),
        (g[f"{cid}|L24_obj_spd_linear_1"], "L24 ball, probe push", base_c, spd_c),
        (g[f"{cid}|L20_frame_spd_random_0"], "L20 frame, random", base_c, spd_c),
    ]
    return rows_dir, rows_spd


def strips_ep5(cid: str, blk: int = 23):
    e = np.load(DRES / f"edits_spec_main_vitl_b{blk}_strips.npz")
    seed = int(cid[1:])
    base_c = A.sim(seed, (0.0, 0.0))[0]
    dir_c = A.sim(seed, A.TARGETS[2])[0]
    rows = [
        (e[f"{cid}|real"], "real future", base_c, None),
        (e[f"{cid}|cf_2"], "simulator, +45°", base_c, dir_c),
        (e[f"{cid}|base_None_x1"], "decoded, no edit", base_c, dir_c),
    ]
    for sc in (1, 16, 64):
        rows.append((e[f"{cid}|manifold_2_x{sc}"], f"on-manifold x{sc}", base_c, dir_c))
    rows.append((e[f"{cid}|random_0_x64"], "random x64", base_c, dir_c))
    return rows


# --------------------------------------------------------------------------------------------------------- end frames
def endframes(var: str, path: Path):
    """Frame 15 for each of the 6 strip clips: real, simulator counterfactual, then decoded forecasts. Rings: white =
    simulator without the change, orange = simulator with it; blue cross = where the locator finds the decoded ball."""
    g = np.load(DRES / "g0_spec_vitl_m0_lin6_strips.npz")
    e = np.load(DRES / "edits_spec_main_vitl_b23_strips.npz")
    recs = {r["id"]: r for r in map(json.loads, open(DRES / "g0_spec_vitl_m0_lin6.jsonl"))}
    if var == "dir":
        target, cf_key = (0.0, 45.0), "cf_2"
        cols = [
            ("base", "decoded,\nno edit"),
            ("L24_obj_dir_linear_2", "layer 24 ball\nprobe push"),
            ("L24_frame_dir_linear_2", "layer 24 frame\nprobe push"),
            ("L12_obj_dir_spline_2", "layer 12 ball\non-manifold"),
            ("L24_obj_dir_random_0", "layer 24 ball\nrandom"),
        ]
    else:
        target, cf_key = (0.30, 0.0), "cf_0"
        cols = [
            ("base", "decoded,\nno edit"),
            ("L20_frame_spd_linear_1", "layer 20 frame\nprobe push"),
            ("L24_obj_spd_linear_1", "layer 24 ball\nprobe push"),
            ("L20_frame_spd_random_0", "layer 20 frame\nrandom"),
        ]
    ids = sorted({k.split("|")[0] for k in g.files})
    ncol = 2 + len(cols)
    fig, axes = plt.subplots(len(ids), ncol, figsize=(1.05 * ncol + 0.6, 1.05 * len(ids) + 0.5), squeeze=False)
    for i, cid in enumerate(ids):
        seed = int(cid[1:])
        b = A.sim(seed, (0.0, 0.0))[0][-1]
        c = A.sim(seed, target)[0][-1]
        mid = (b + c) / 2
        hw = max(9.0, float(np.abs(b - c).max()) / 2 + 6)
        rows = {
            r["cond"][0]
            if r["cond"] == ["base"]
            else f"L{[12, 16, 20, 24][r['cond'][0]]}_{r['cond'][1]}_{r['cond'][2]}_{r['cond'][3]}_{r['cond'][4]}": r
            for r in recs[cid]["rows"]
        }
        panels = [(g[f"{cid}|real"], "real future", None), (e[f"{cid}|{cf_key}"], "simulator\nwith the change", None)]
        panels += [(g[f"{cid}|{k}"], lab, rows[k]["pred_loc"][-1]) for k, lab in cols]
        for j, (fr, lab, loc) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(fr[-1], extent=(0, 64, 64, 0), interpolation="nearest")
            ax.plot(*b, "o", ms=5, mfc="none", mec="white", mew=1.0)
            ax.plot(*c, "o", ms=7, mfc="none", mec=ORANGE, mew=1.3)
            if loc is not None:
                ax.plot(*loc, "+", ms=8, color="#58b4e8", mew=1.6)
            ax.set_xlim(mid[0] - hw, mid[0] + hw)
            ax.set_ylim(mid[1] + hw, mid[1] - hw)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(lab, fontsize=7.2, color=INK, pad=4)
        axes[i, 0].set_ylabel(cid, rotation=0, ha="right", va="center", fontsize=7.5, color=SOFT, labelpad=4)
    fig.subplots_adjust(wspace=0.05, hspace=0.06)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------- cover
EPISODE = 16  # World models episode number; check steerlab main right before publishing


def cover():
    """16:9 cover (report/figures/hero.jpg) and the research-page thumbnail (720 x 480)."""
    from PIL import Image

    h = json.loads((RES / "headline.json").read_text())["cells"]
    g = np.load(DRES / "g0_spec_vitl_m0_lin6_strips.npz")
    e = np.load(DRES / "edits_spec_main_vitl_b23_strips.npz")
    recs = {r["id"]: r for r in map(json.loads, open(DRES / "g0_spec_vitl_m0_lin6.jsonl"))}
    cid = "m0005"  # a sphere; its simulator shift at frame 15 is 4.4 px
    seed = int(cid[1:])
    b, c = A.sim(seed, (0.0, 0.0))[0][-1], A.sim(seed, (0.0, 45.0))[0][-1]
    loc = {"base": None, "L24_obj_dir_linear_2": None}
    for r in recs[cid]["rows"]:
        if r["cond"] == ["base"]:
            loc["base"] = r["pred_loc"][-1]
        elif r["cond"] == [3, "obj", "dir", "linear", 2]:
            loc["L24_obj_dir_linear_2"] = r["pred_loc"][-1]
    paper, ink, soft = "#faf6ef", "#1d1a17", "#7a7065"
    fig = plt.figure(figsize=(16, 9), facecolor=paper)
    fig.text(0.025, 0.945, f"WORLD MODELS · EPISODE {EPISODE}", color="#a85a22", fontsize=13, weight="bold")
    fig.text(
        0.975, 0.945, "A PICTURE DECODER FOR V-JEPA 2'S FORECASTS", color=soft, fontsize=13, weight="bold", ha="right"
    )
    fig.text(0.025, 0.865, "Push V-JEPA 2's velocity code along a probe.", color=ink, fontsize=30, weight="bold")
    fig.text(
        0.025,
        0.805,
        "The probe reads a turn. The forecast, drawn as a picture, does not turn.",
        color="#5a5048",
        fontsize=19,
        style="italic",
    )
    mid = (b + c) / 2
    hw = max(9.0, float(np.abs(b - c).max()) / 2 + 6)
    panels = [
        (e[f"{cid}|cf_2"], "simulator:\nturned 45°", None),
        (g[f"{cid}|base"], "decoded forecast:\nno edit", loc["base"]),
        (g[f"{cid}|L24_obj_dir_linear_2"], "decoded forecast:\nlayer-24 probe push", loc["L24_obj_dir_linear_2"]),
    ]
    for j, (fr, lab, lc) in enumerate(panels):
        ax = fig.add_axes([0.025 + j * 0.19, 0.25, 0.175, 0.175 * 16 / 9])
        ax.imshow(fr[-1], extent=(0, 64, 64, 0), interpolation="nearest")
        ax.plot(*b, "o", ms=11, mfc="none", mec="white", mew=2)
        ax.plot(*c, "o", ms=15, mfc="none", mec=ORANGE, mew=2.6)
        if lc is not None:
            ax.plot(*lc, "+", ms=18, color="#58b4e8", mew=3)
        ax.set_xlim(mid[0] - hw, mid[0] + hw)
        ax.set_ylim(mid[1] + hw, mid[1] - hw)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(lab, fontsize=14, color=ink, pad=8)
    fig.text(
        0.025,
        0.17,
        "frame 15 · white ring: no change · orange ring: where the turned ball is · blue cross: decoded ball",
        color=soft,
        fontsize=12.5,
    )
    ax = fig.add_axes([0.62, 0.17, 0.35, 0.56], facecolor=paper)
    cells = [
        ("L24_obj_dir_linear", "turn, layer 24, ball tokens"),
        ("L24_frame_dir_linear", "turn, layer 24, whole frame"),
        ("L20_frame_spd_linear", "speed, layer 20, whole frame"),
    ]
    y = np.arange(len(cells))[::-1] * 1.0
    for yi, (k, lab) in zip(y, cells):
        fp, fd = h[k]["f_probe_g0_mean"][0], h[k]["f_dec_mean"][0]
        ax.barh(yi + 0.18, fp, height=0.32, color=ORANGE)
        ax.barh(yi - 0.18, fd, height=0.32, color=BLUE)
        ax.text(fp + 0.02, yi + 0.18, f"{fp:.0%}", va="center", fontsize=14, color=ink)
        ax.text(fd + 0.02, yi - 0.18, f"{fd:.0%}", va="center", fontsize=14, color=ink)
        ax.text(0, yi + 0.47, lab, fontsize=14, color=ink, weight="bold")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.5, len(cells) - 0.3)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "half", "all"], fontsize=12)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("share of the change the edit asked for", fontsize=14, color=soft, loc="left", pad=10)
    ax.legend(
        handles=[
            Line2D([], [], marker="s", ls="", color=ORANGE, ms=12, label="velocity probe reads"),
            Line2D([], [], marker="s", ls="", color=BLUE, ms=12, label="decoded ball moves"),
        ],
        frameon=False,
        fontsize=13,
        loc="lower right",
    )
    fig.text(
        0.025,
        0.035,
        "V-JEPA 2 VIT-L · 50 MUJOCO CLIPS · EDITS THAT BEAT RANDOM ON THE PROBE · DECODER CHECKED ON "
        "500 HELD-OUT CLIPS",
        color=soft,
        fontsize=10.5,
    )
    out = FIG / "hero.png"
    fig.savefig(out, dpi=100, facecolor=paper, bbox_inches=None)
    plt.close(fig)
    im = Image.open(out).convert("RGB")
    im.save(FIG / "hero.jpg", quality=88, optimize=True)
    out.unlink()
    thumb = im.resize((720, 405), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (720, 480), im.getpixel((4, 4)))
    canvas.paste(thumb, (0, 37))
    tdir = HERE.parent / "shared" / "thumbs"
    canvas.save(tdir / "vjepa-decoder.jpg", quality=86, optimize=True)


# ----------------------------------------------------------------------------------------------------------- crossed
def crossed_fig():
    e1 = json.loads((RES / "edits_ep5.json").read_text())
    e0 = json.loads((RES / "edits_ep5_m0.json").read_text())
    g = json.loads((RES / "edits_g0.json").read_text())
    pts = []  # (x, xlo, xhi, y, ylo, yhi, family, set, key)
    for name, e in (("Episode 5 set, blank query", e1), ("Episode 5 set, trained query", e0)):
        for k, c in e["cells"].items():
            if "f_probe_mean" not in c or k.endswith("background"):
                continue
            fam = "linear" if k.endswith("linear") else "on-manifold"
            pts.append((*c["f_probe_mean"][:3], *c["f_dec_mean"][:3], fam, name, k))
    for k, c in g["cells"].items():
        if k.endswith("background") or "_spd_" in k:  # speed cells: per-cell decoded fraction too noisy to place
            continue
        fam = "linear" if k.endswith("linear") else "on-manifold"
        pts.append((*c["f_probe_mean"][:3], *c["f_dec_mean"][:3], fam, "Episode 14 set (turns)", k))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    markers = {"Episode 5 set, blank query": "o", "Episode 5 set, trained query": "s", "Episode 14 set (turns)": "D"}
    ytop = 1.2
    n_off = []
    for x, xl, xh, y, yl, yh, fam, s, _k in pts:
        col = ORANGE if fam == "linear" else BLUE
        if y > ytop:  # off the top: a marker on the edge, counted in the note
            n_off.append(y)
            ax.plot(x, ytop - 0.015, "^", ms=6, mfc=col, mec="white", mew=0.8, clip_on=False)
            continue
        ax.errorbar(
            x,
            y,
            xerr=[[x - xl], [xh - x]],
            yerr=[[y - yl], [min(yh, ytop) - y]],
            fmt="none",
            ecolor=col,
            alpha=0.35,
            lw=0.8,
        )
        ax.plot(x, y, markers[s], ms=5.5, mfc=col, mec="white", mew=0.8, alpha=0.95)
    lim = 1.75
    ax.plot([0, ytop], [0, ytop], "--", color=GREY, lw=0.9)
    ax.text(0.97, 1.13, "equal movement", color=SOFT, fontsize=7.5, rotation=0)
    if n_off:
        ax.text(
            0.13,
            1.13,
            f"{len(n_off)} cells above the frame ({min(n_off):.1f} to {max(n_off):.1f})",
            color=SOFT,
            fontsize=7,
        )
    ax.axhline(0, color=RULE, lw=0.8)
    ax.axvline(0, color=RULE, lw=0.8)
    ax.set_xlim(-0.12, lim)
    ax.set_ylim(-0.2, ytop)
    ax.set_xlabel("probe: fraction of the target velocity change it reads")
    ax.set_ylabel("decoded ball: fraction of the\nsimulator's shift it moves")
    h = [
        Line2D([], [], marker="o", ls="", mfc=ORANGE, mec="white", ms=6, label="probe push"),
        Line2D([], [], marker="o", ls="", mfc=BLUE, mec="white", ms=6, label="on-manifold edit"),
    ]
    h += [Line2D([], [], marker=m, ls="", mfc=GREY, mec="white", ms=6, label=s) for s, m in markers.items()]
    ax.legend(handles=h, frameon=False, fontsize=7.2, loc="center right", bbox_to_anchor=(1.0, 0.56))
    for x, _xl, _xh, y, _yl, _yh, _fam, s, k in pts:
        if s == "Episode 14 set (turns)" and k == "L24_obj_dir_linear":
            ax.annotate(
                "layer 24, ball tokens, probe push",
                (x, y),
                xytext=(0.06, -0.15),
                fontsize=7,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": FAINT, "lw": 0.6},
            )
        if s == "Episode 14 set (turns)" and k == "L24_frame_dir_linear":
            ax.annotate(
                "layer 24, whole frame, probe push",
                (x, y),
                xytext=(0.8, -0.15),
                fontsize=7,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": FAINT, "lw": 0.6},
            )
        if s == "Episode 5 set, trained query" and k == "b23_x16_linear":
            ax.annotate(
                "Episode 5, block 23 probe push ×16",
                (x, y),
                xytext=(1.22, 0.32),
                fontsize=7,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": FAINT, "lw": 0.6},
            )
        if s == "Episode 5 set, blank query" and k == "b23_x4_manifold":
            ax.annotate(
                "Episode 5, block 23 on-manifold ×4",
                (x, y),
                xytext=(0.2, 0.42),
                fontsize=7,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": FAINT, "lw": 0.6},
            )
    fig.savefig(FIG / "crossed.png")
    plt.close(fig)
    return pts


# -------------------------------------------------------------------------------------------------------------- swap
def swap_fig():
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for path, lab, m in (("edits_ep5.json", "blank query", "o"), ("edits_ep5_m0.json", "trained query", "s")):
        e = json.loads((RES / path).read_text())
        al = sorted(e["swap_by_alpha"], key=float)
        x = [float(a) for a in al]
        for key, col, who in (("f_dec", BLUE, "decoded ball"), ("f_probe", ORANGE, "probe")):
            y = np.array([e["swap_by_alpha"][a][key][:3] for a in al])
            ax.fill_between(x, y[:, 1], y[:, 2], color=col, alpha=0.12, lw=0)
            ax.plot(
                x,
                y[:, 0],
                "-" if lab == "trained query" else ":",
                marker=m,
                color=col,
                lw=2,
                ms=5,
                mec="white",
                label=f"{who}, {lab}",
            )
    ax.plot([0, 1], [0, 1], "--", color=GREY, lw=0.9)
    ax.text(0.66, 0.56, "perfect reading", color=SOFT, fontsize=7.5, rotation=27)
    ax.set_xlabel("share of the change: ball tokens moved from real toward the counterfactual (α)")
    ax.set_ylabel("fraction of the real\nchange read")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.35)
    ax.legend(frameon=False, fontsize=7.2, loc="upper left")
    fig.savefig(FIG / "swap.png")
    plt.close(fig)


def main():
    A._sim_load()
    validate_fig()
    # Shown clips: the registered 6 strip clips with the largest simulator shift at frame 15 for that target
    # (direction: m0053, 7.6 px; speed: m0041, 2.1 px). Every clip's strips are in report/figures/strips/.
    rd, _ = strips_g0("m0053")
    _, rs = strips_g0("m0041")
    _grid(rd, "", FIG / "strips_g0.png", zoom=True)
    _grid(rs, "", FIG / "strips_g0_speed.png", zoom=True)
    _grid(strips_ep5("m0053"), "", FIG / "strips_ep5.png", zoom=True)
    ids = sorted({k.split("|")[0] for k in np.load(DRES / "g0_spec_vitl_m0_lin6_strips.npz").files})
    for c in ids:
        rd, rs = strips_g0(c)
        _grid(
            rd,
            f"{c}: direction +45° (zoomed on the ball)",
            FIG / "strips" / f"{c}_gate_direction.png",
            zoom=True,
            dpi=110,
        )
        _grid(
            rs, f"{c}: speed +0.30 m/s (zoomed on the ball)", FIG / "strips" / f"{c}_gate_speed.png", zoom=True, dpi=110
        )
        for blk in (23, 16):
            _grid(
                strips_ep5(c, blk),
                f"{c}: Episode 5, block {blk}, +45° (zoomed)",
                FIG / "strips" / f"{c}_ep5_b{blk}.png",
                zoom=True,
                dpi=110,
            )
    endframes("dir", FIG / "endframes_direction.png")
    endframes("spd", FIG / "endframes_speed.png")
    crossed_fig()
    swap_fig()
    cover()
    A._sim_save()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
