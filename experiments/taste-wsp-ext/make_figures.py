"""Figures, cover, thumbnail and viewer data for the taste-wsp-ext note, drawn only from results/ and data/ (prints
every plotted number to results/figures_output.txt).

    .venv/bin/python experiments/taste-wsp-ext/make_figures.py [--pages ~/Code/ext/runs/taste-wsp-ext/pages]
    # -> report/figures/{naming,neuron,mix,pages}.png, hero.jpg, report/shots/*.jpg, report/critiques.json,
    #    ../shared/thumbs/taste-wsp-ext.jpg
The screenshots (pages.png, report/shots/) are rendered from the 240 generated pages (make_pages.py); every other
figure reads only results/.

Colours: ember for the edit (the thing the note is about), greys for the unedited model and the controls.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
EMBER, GREY, LIGHT, INK, GROUND = "#c9561c", "#8a8f94", "#c9ccce", "#222", "#15110e"
ARMS = [("base", "Unedited"), ("edit", "Edit (α 1.5)"), ("zero", "Neuron zeroed"),
        ("randdown", "Random write, same size"), ("wronghint", "Wrong hint written"),
        ("edit_a3", "Edit, α 3 (secondary)")]  # fmt: skip
BASELINES = [("ungated", "Baseline: same write, no gate"), ("prompt_hint", "Baseline: prompt nudge")]
LINES: list[str] = []


def say(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=10, loc="left")


def load():
    res = json.loads((RES / "results.json").read_text())
    lab = json.loads((RES / "judge_labels.json").read_text())["labels"]
    pages = {json.loads(line)["id"]: json.loads(line) for line in (HERE / "data" / "pages.jsonl").open()}
    b = RES / "baselines.json"
    res["baselines"] = json.loads(b.read_text()) if b.exists() else {}
    return res, lab, pages


def crit(res, arm, pid):
    if arm == "base":
        return res["base_eval"][pid]
    if arm in res["arms"]:
        return res["arms"][arm]["critiques"][pid]
    return res["baselines"][arm][pid]


def fig_naming(res, lab, pages):
    test = sorted(i for i, p in pages.items() if p["split"] == "test")
    arms = ARMS + (BASELINES if res["baselines"] else [])
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    y = np.arange(len(arms))
    for j, (arm, _) in enumerate(arms):
        for k, (cond, off) in enumerate((("small_type", -0.18), ("clean", 0.18))):
            ids = [i for i in test if pages[i]["condition"] == cond]
            n = sum(bool(lab[crit(res, arm, i)]["small_type"]) for i in ids)
            p = n / len(ids)
            lo, hi = wilson(n, len(ids))
            col = EMBER if arm == "edit" else GREY
            ax.barh(y[j] + off, p, height=0.34, color=col if k == 0 else "none", edgecolor=col,
                    hatch=None if k == 0 else "///", linewidth=1)  # fmt: skip
            ax.errorbar(p, y[j] + off, xerr=[[p - lo], [hi - p]], color=INK, lw=0.8, capsize=2)
            say(f"naming {arm} {cond}: {n}/{len(ids)} [{lo:.2f}, {hi:.2f}]")
    ax.set_yticks(y, [n for _, n in arms])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Share of test pages whose critique says the text is too small (open judge)", fontsize=9)
    style(ax)
    ax.legend(handles=[Patch(color=GREY, label="Shrunk page (40)"),
                       Patch(facecolor="none", edgecolor=GREY, hatch="///", label="Clean page (40)")],
              fontsize=8, frameon=False, loc="lower right")  # fmt: skip
    fig.savefig(FIG / "naming.png", dpi=160)
    plt.close(fig)


def fig_neuron(res, pages):
    test = sorted(i for i, p in pages.items() if p["split"] == "test")
    na = res["arms"]["edit"]["neuron_act"]
    fig, ax = plt.subplots(figsize=(8, 3.4), constrained_layout=True)
    for cond, col, name in (("small_type", EMBER, "Shrunk pages"), ("clean", GREY, "Clean pages")):
        rows = np.array([na[i] for i in test if pages[i]["condition"] == cond])
        for r in rows:
            ax.plot(range(len(r)), r, color=col, alpha=0.18, lw=0.8)
        ax.plot(range(rows.shape[1]), rows.mean(0), color=col, lw=2.2, label=f"{name} (40), mean")
        say(f"neuron {cond}: mean over indices 0-12 {rows.mean():.3f}; per index {np.round(rows.mean(0), 2).tolist()}")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlabel("Answer token (0 = the position that writes the first word)", fontsize=9)
    ax.set_ylabel("Activation of the edited neuron", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    style(ax)
    fig.savefig(FIG / "neuron.png", dpi=160)
    plt.close(fig)


def fig_mix(res, lab, pages):
    test = sorted(i for i, p in pages.items() if p["split"] == "test" and p["condition"] == "small_type")
    keys = ["small_type", "colour", "clutter", "whitespace", "hierarchy", "alignment", "contrast", "other"]
    names = {"small_type": "text too small", "colour": "colour", "clutter": "clutter", "whitespace": "whitespace",
             "hierarchy": "hierarchy", "alignment": "alignment", "contrast": "contrast", "other": "other / none"}  # fmt: skip
    cols = {"small_type": EMBER, "colour": "#4f6d8a", "clutter": "#6b7075", "whitespace": "#8a8f94",
            "hierarchy": "#a3a7aa", "alignment": "#b8bbbd", "contrast": "#5d7f73", "other": "#d6d8d9"}  # fmt: skip
    arms = [("base", "Unedited"), ("edit", "Edit"), ("wronghint", "Wrong hint written"), ("randdown", "Random write")]
    fig, ax = plt.subplots(figsize=(9, 2.9), constrained_layout=True)
    for j, (arm, _) in enumerate(arms):
        left = 0
        counts = dict.fromkeys(keys, 0)
        for i in test:
            m = lab[crit(res, arm, i)]["main"] or "other"
            counts[m if m in keys else "other"] += 1
        for k in keys:
            ax.barh(j, counts[k], left=left, color=cols[k], height=0.6, label=names[k] if j == 0 else None)
            left += counts[k]
        say(f"mix {arm} (40 shrunk test pages): {counts}")
    ax.set_yticks(range(len(arms)), [n for _, n in arms])
    ax.invert_yaxis()
    ax.set_xlim(0, 40)
    ax.set_xlabel("Main problem the critique raises, 40 shrunk test pages (open judge)", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    style(ax)
    fig.savefig(FIG / "mix.png", dpi=160)
    plt.close(fig)


def fig_pages(res, pages_dir: Path):
    from PIL import Image

    site = "s081"
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), gridspec_kw={"height_ratios": [3, 1.15]}, constrained_layout=True)
    for col, (cond, title) in enumerate((("clean", "Clean page"), ("small", "Shrunk twin (type scale broken)"))):
        pid = f"{site}-{cond}"
        axes[0, col].imshow(Image.open(pages_dir / "images" / f"{pid}.png"))
        axes[0, col].set_axis_off()
        axes[0, col].set_title(title, fontsize=10, loc="left")
        b, e = res["base_eval"][pid], res["arms"]["edit"]["critiques"][pid]
        txt = "Unedited: " + textwrap.shorten(b, 150) + "\n\nEdited: " + textwrap.shorten(e, 150)
        axes[1, col].text(0, 1, "\n".join(textwrap.fill(s, 78) for s in txt.split("\n")), fontsize=8, va="top",
                          ha="left", color=INK, transform=axes[1, col].transAxes)  # fmt: skip
        axes[1, col].set_axis_off()
        say(f"pages {pid}: base='{b[:90]}' edit='{e[:90]}'")
    fig.savefig(FIG / "pages.png", dpi=150)
    plt.close(fig)


def hero(res, lab, pages):
    """Cover: the 80 test pages, 40 sites across; rows are clean and shrunk, unedited model above, edited below. A cell
    is ember when the open judge reads the critique as saying the text is too small."""
    from PIL import Image

    sites = sorted({p["site"] for p in pages.values() if p["split"] == "test"})
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    ax = fig.add_axes([0.04, 0.12, 0.92, 0.76])
    ax.set_facecolor(GROUND)
    for r, (arm, cond) in enumerate([("base", "clean"), ("base", "small"), ("edit", "clean"), ("edit", "small")]):
        yy = r * 1.0 + (0.6 if r >= 2 else 0)
        on_n = 0
        for c, s in enumerate(sites):
            on = bool(lab[crit(res, arm, f"{s}-{cond}")]["small_type"])
            on_n += on
            ax.add_patch(plt.Rectangle((c + 0.08, yy + 0.08), 0.84, 0.84, color=EMBER if on else "#3a322c",
                                       alpha=0.95 if on else 0.6))  # fmt: skip
        say(f"hero {arm} {cond}: {on_n}/40 read as 'text too small'")
    ax.set_xlim(0, len(sites))
    ax.set_ylim(4.6, 0)
    ax.axis("off")
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=GROUND)
    plt.close(fig)
    im = Image.open(FIG / "hero.jpg")
    w, h = im.size
    box = (int(w * 0.3), int(h * 0.08), int(w * 0.3) + int(h * 0.84 * 1.5), int(h * 0.92))
    im.crop(box).resize((720, 480)).save(HERE.parent / "shared" / "thumbs" / "taste-wsp-ext.jpg", quality=88)


def viewer(res, lab, pages, pages_dir: Path):
    """report/critiques.json and report/shots/<id>.jpg: every test page with each arm's critique and the judge's read."""
    from PIL import Image

    shots = HERE / "report" / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    out = []
    for pid in sorted(i for i, p in pages.items() if p["split"] == "test"):
        if pages_dir.exists():
            Image.open(pages_dir / "images" / f"{pid}.png").convert("RGB").resize((480, 300)).save(
                shots / f"{pid}.jpg", quality=72
            )
        arms = {}
        for arm, _ in ARMS + (BASELINES if res["baselines"] else []):
            t = crit(res, arm, pid)
            arms[arm] = {"text": t, "small_type": bool(lab[t]["small_type"]), "main": lab[t]["main"] or "other"}
        out.append({"id": pid, "site": pages[pid]["site"], "condition": pages[pid]["condition"], "arms": arms,
                    "neuron": [round(x, 3) for x in res["arms"]["edit"]["neuron_act"][pid]]})  # fmt: skip
    (HERE / "report" / "critiques.json").write_text(json.dumps(out, ensure_ascii=False))
    say(f"viewer: {len(out)} test pages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default=str(Path.home() / "Code/ext/runs/taste-wsp-ext/pages"))
    pages_dir = Path(ap.parse_args().pages)
    FIG.mkdir(parents=True, exist_ok=True)
    res, lab, pages = load()
    fig_naming(res, lab, pages)
    fig_neuron(res, pages)
    fig_mix(res, lab, pages)
    if pages_dir.exists():
        fig_pages(res, pages_dir)
    hero(res, lab, pages)
    viewer(res, lab, pages, pages_dir)
    (RES / "figures_output.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
