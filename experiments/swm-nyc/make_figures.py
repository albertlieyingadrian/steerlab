"""Draw the note's figures from results/tables.json and a few downloaded videos.

Usage: .venv/bin/python experiments/swm-nyc/make_figures.py [--strip-route r3]
Prints every number it plots. Writes report/figures/*.png|jpg.
Every generated frame carries a visible "AI-generated" stamp; every real Mapillary frame carries its
CC BY-SA 4.0 attribution.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

HERE = pathlib.Path(__file__).parent
FIG = HERE / "report/figures"
T = json.loads((HERE / "results/tables.json").read_text())
ACCENT, CONTROL, GREY, INK = "#d9480f", "#1c7ed6", "#868e96", "#212529"
PRIMARY = ["r2", "r3", "r4", "r5", "r6", "r7"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def fig_drift():
    c = T["curve_by_quarter"]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(x, c["A"], "-o", color=ACCENT, label="NYC, full SWM (A)")
    ax.plot(x, c["C"], "-^", color=ACCENT, alpha=0.5, label="NYC, look-ahead off (C)")
    ax.plot(x, c["B"], "-s", color=CONTROL, label="NYC, retrieval off (B)")
    ax.plot(x, c["seoul_A"], "--o", color=INK, label="Seoul sample, full SWM")
    ax.axhline(T["nyc_copy_dino"], color=GREY, ls=":", lw=1)
    ax.text(3.05, T["nyc_copy_dino"], "copy nearest real\nreference (NYC)", va="center", fontsize=8, color=GREY)
    ax.axhline(T["nyc_wrong_dino"], color=GREY, ls=":", lw=1)
    ax.text(3.05, T["nyc_wrong_dino"], "another Red Hook\nstreet (floor)", va="center", fontsize=8, color=GREY)
    ax.set_xticks(x, ["0-25%", "25-50%", "50-75%", "75-100%"])
    ax.set_xlabel("Position along the route (share of its length; routes are 90-140 m)")
    ax.set_ylabel("DINOv2 similarity to the\nheld-out real photo")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_drift.png", dpi=200)
    print("fig1", json.dumps(c), T["nyc_copy_dino"], T["nyc_wrong_dino"])


def fig_routes():
    L = T["level0"]
    rs = PRIMARY + (["seoul_path"] if "seoul_path/A" in L else [])
    a = [L[f"{r}/A"]["G"] for r in rs]
    b = [L[f"{r}/B"]["G"] for r in rs]
    x = np.arange(len(rs))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(x - 0.2, a, 0.4, color=ACCENT, label="full SWM (A)")
    ax.bar(x + 0.2, b, 0.4, color=CONTROL, label="retrieval off (B)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(1, color=GREY, ls=":", lw=1)
    ax.set_xticks(x, [r.upper() if r != "seoul_path" else "Seoul\npath" for r in rs])
    ax.set_ylabel("Grounding score G\n(0 = another street, 1 = nearest real photo)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_grounding.png", dpi=200)
    print("fig2", dict(zip(rs, zip(a, b))))


def fig_attn():
    if "I1_ref_share_by_chunk_nyc" not in T:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    x = np.arange(4)
    ax = axs[0]
    ax.plot(x, T["I1_ref_share_by_chunk_nyc"], "-o", color=ACCENT, label="retrieved references")
    ax.plot(x, T["I1_hist_share_by_chunk_nyc"], "-s", color=INK, label="history (conditioning frames)")
    ax.plot(x, T["I1_la_share_by_chunk_nyc"], "-^", color=GREY, label="look-ahead sink")
    ax.axhline(T["I1_uniform_share"]["ref"], color=ACCENT, ls=":", lw=1)
    ax.set_xticks(x, ["chunk 1", "2", "3", "4"])
    ax.set_ylabel("Share of attention from\ngenerated-frame queries")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    lp = T["I1_layer_profile"]
    ls = sorted(int(k) for k in lp)
    ax.plot(ls, [lp[str(l)]["ref"] for l in ls], color=ACCENT, label="references")
    ax.plot(ls, [lp[str(l)]["la"] for l in ls], color=GREY, label="look-ahead")
    ax.axhline(T["I1_uniform_share"]["ref"], color=ACCENT, ls=":", lw=1)
    ax.set_xlabel("Transformer block")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_attention.png", dpi=200)
    print("fig3", T["I1_ref_share_by_chunk_nyc"], T["I1_hist_share_by_chunk_nyc"], T["I1_la_share_by_chunk_nyc"])


def fig_flood():
    if "flood_table" not in T:
        return
    conds = [("today", "today"), ("f30", "“about 30 cm”"), ("f100", "“about 1 m”"),
             ("fdata", "FEMA depth per street"), ("f100_noretr", "“about 1 m”,\nretrieval off")]
    labels = ["none", "wet", "ankle", "~30 cm", "~1 m", ">1.5 m"]
    cols = ["#f1f3f5", "#dee2e6", "#ffd8a8", "#ffa94d", "#e8590c", "#a33a0a"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, (c, name) in enumerate(conds):
        h = np.sum([T["flood_table"][r][c]["hist"] for r in PRIMARY if c in T["flood_table"][r]], axis=0)
        h = h / max(h.sum(), 1)
        left = 0
        for k in range(6):
            ax.barh(i, h[k], left=left, color=cols[k], edgecolor="white", label=labels[k] if i == 0 else None)
            left += h[k]
        print("fig4", c, h.round(3).tolist())
    ax.set_yticks(range(len(conds)), [n for _, n in conds])
    ax.invert_yaxis()
    ax.set_xlabel("Share of judged frames (Qwen2.5-VL-7B judge, 6 routes x 15 frames)")
    ax.legend(frameon=False, fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(FIG / "fig4_flood.png", dpi=200)


def stamp(img, text, colour=(217, 72, 15)):
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(14, img.width // 28))
    except Exception:
        f = ImageFont.load_default()
    bb = d.textbbox((0, 0), text, font=f)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.rectangle([8, 8, 8 + w + 12, 8 + h + 12], fill=colour)
    d.text((14, 12), text, fill="white", font=f)
    return img


def frame_at(route, cond, k, w=640):
    """Generated frame at held-out position k (extracted by modal_app.frames_for_figures)."""
    im = Image.open(HERE / f"out/strip/{route}/frames/{cond}/{k:02d}.jpg").convert("RGB")
    return im.resize((w, round(w * im.height / im.width)))


def real_crop(path, w=640):
    """Held-out real photo, read from the original Mapillary download (data/routes/rK/raw/<name>.jpg)."""
    path = pathlib.Path(path)
    route = path.parents[1].name if path.parent.name == "test" else None
    raw = HERE / f"data/routes/{route}/raw/{path.stem}.jpg" if route else path
    im = Image.open(raw if raw.exists() else path).convert("RGB")
    W, H = im.size
    ch = round(W * 704 / 1280)
    top = (H - ch) // 2
    return im.crop((0, top, W, top + ch)).resize((w, round(w * 704 / 1280)))


def fig_strip(route):
    """Real held-out photo vs generated frames at the same two positions. Needs out/strip/<route>/."""
    d = HERE / f"out/strip/{route}"
    z = np.load(d / "track.npz", allow_pickle=True)
    names = list(z["names"])
    att = json.loads((HERE / f"data/routes/{route}/attribution.json").read_text())
    tests = sorted(p for p in (d / "test").glob("*.png"))
    picks = [(2, tests[2]), (13, tests[13])]
    cols = [("real", "Real photo (held out)"), ("A", "SWM, today"), ("f100", "SWM, “about 1 m”"),
            ("f100_nowarp", "“about 1 m”, warp blanked"), ("f100_noretr", "“about 1 m”, retrieval off")]
    W = 480
    H = round(W * 704 / 1280)
    canvas = Image.new("RGB", (W * len(cols) + 8 * (len(cols) - 1), H * 2 + 8 + 40), "white")
    dr = ImageDraw.Draw(canvas)
    try:
        hf = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    except Exception:
        hf = ImageFont.load_default()
    for ci, (c, title) in enumerate(cols):
        dr.text((ci * (W + 8) + 4, 8), title, fill=INK, font=hf)
    for ri, (kk, p) in enumerate(picks):
        n = p.stem
        j = int(z["gen_idx"][names.index(n)])
        fr = att["frames"][int(n.split("_")[0])]
        for ci, (c, _) in enumerate(cols):
            if c == "real":
                im = stamp(real_crop(p, W), "© Mapillary contributors · CC BY-SA 4.0", (33, 37, 41))
            else:
                im = stamp(frame_at(route, c, kk, W), "AI-generated")
            canvas.paste(im, (ci * (W + 8), 40 + ri * (H + 8)))
        print("strip", route, n, "gen frame", j, "arc m", round(float(z["arc_m"][names.index(n)]), 1), fr["link"])
    canvas.save(FIG / "fig5_frames.jpg", quality=88)


def fig_hero(route, k=13, W=960):
    """Cover: 2x2 at one held-out spot. Real photo | SWM today / SWM "about 1 m" | same, retrieval off."""
    d = HERE / f"out/strip/{route}"
    att = json.loads((HERE / f"data/routes/{route}/attribution.json").read_text())
    p = sorted((d / "test").glob("*.png"))[k]
    fr = att["frames"][int(p.stem.split("_")[0])]
    H = round(W * 704 / 1280)
    tiles = [(stamp(real_crop(p, W), "Real photo · © Mapillary contributors · CC BY-SA 4.0", (33, 37, 41)), "real"),
             (stamp(frame_at(route, "A", k, W), "AI-generated · SWM, today"), "A"),
             (stamp(frame_at(route, "f100", k, W), "AI-generated · SWM, “about 1 m of flood water”"), "f100"),
             (stamp(frame_at(route, "f100_noretr", k, W), "AI-generated · same prompt, no street photos"), "f100_noretr")]
    canvas = Image.new("RGB", (2 * W + 8, 2 * H + 8), "white")
    for i, (im, _) in enumerate(tiles):
        canvas.paste(im, ((i % 2) * (W + 8), (i // 2) * (H + 8)))
    canvas.save(FIG / "hero.jpg", quality=88)
    print("hero", route, p.stem, fr["link"])


def slider_assets(route, W=480):
    """Frames for the note's route slider: real held-out photo and SWM frames at the same positions."""
    d = HERE / f"out/strip/{route}"
    z = np.load(d / "track.npz", allow_pickle=True)
    names = list(z["names"])
    att = json.loads((HERE / f"data/routes/{route}/attribution.json").read_text())
    out = FIG / "slider"
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for k, p in enumerate(sorted((d / "test").glob("*.png"))):
        n = p.stem
        j = int(z["gen_idx"][names.index(n)])
        fr = att["frames"][int(n.split("_")[0])]
        stamp(real_crop(p, W), "© Mapillary contributors · CC BY-SA 4.0", (33, 37, 41)).save(out / f"real_{k:02d}.jpg", quality=80)
        for c in ("A", "f100_noretr", "f100"):
            stamp(frame_at(route, c, k, W), "AI-generated").save(out / f"{c}_{k:02d}.jpg", quality=80)
        meta.append({"k": k, "m": round(float(z["arc_m"][names.index(n)]), 1), "link": fr["link"]})
    (out / "slider.json").write_text(json.dumps({"route": route, "frames": meta}))
    print("slider", route, len(meta), "positions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strip-route", default=None)
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    fig_drift()
    fig_routes()
    fig_attn()
    fig_flood()
    if a.strip_route:
        fig_strip(a.strip_route)
        slider_assets(a.strip_route)
        fig_hero(a.strip_route)
