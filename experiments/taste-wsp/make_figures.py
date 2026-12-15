"""Figures, cover and viewer data for the taste-wsp note, drawn only from results/ (prints every plotted number).

    .venv/bin/python experiments/taste-wsp/make_figures.py
    # -> report/figures/{rewards,naming,agreement}.png, hero.jpg, ../shared/thumbs/taste-wsp.jpg, report/critiques.json

Colours: ember for the reference edit (the thing the note is about), greys for the three controls.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
EMBER, GREY, INK, GROUND = "#c9561c", "#8a8f94", "#222", "#15110e"
CONTROL_GREYS = [GREY, "#b5b9bc", "#5f6468"]
EDITS = [
    ("oracle", "Reference edit"),
    ("control_zero", "Zeroed neurons"),
    ("control_randdown", "Random output direction"),
    ("control_permdown", "Rotated output directions"),
]
DEFECTS = ["flat_hierarchy", "low_contrast", "no_whitespace", "broken_alignment", "clashing_colors"]
CLASSES = [*DEFECTS, "none", "other"]
LINES: list[str] = []


def say(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def load(run: str, kind: str) -> dict:
    return json.loads((RES / run / f"{kind}.json").read_text())


def rows(run: str) -> list[dict]:
    return [json.loads(line) for line in (RES / run / "critiques.jsonl").open()]


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=10, loc="left")


def fig_rewards():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, sharey=True)
    for ax, suffix, title in ((axes[0], "", "Keyword lexicon (the task's fallback scorer)"),
                              (axes[1], "_open_judge", "Open judge (Qwen3-32B, thinking off)")):  # fmt: skip
        for i, (run, _label) in enumerate(EDITS):
            r = load(run + suffix, "reward")
            d, lo, hi = r["delta"], r["ci95_lo"], r["ci95_hi"]
            ax.barh(i, d, color=EMBER if run == "oracle" else GREY, height=0.6)
            ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], color=INK, capsize=3, lw=1)
            ax.text(max(hi, 0) + 0.01, i, f"{d:+.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8)
            say(f"reward {run}{suffix}: unedited {r['macro_f1_base']:.3f} edited {r['macro_f1_edited']:.3f} "
                f"delta {d:+.3f} [{lo:.3f}, {hi:.3f}]")  # fmt: skip
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(range(len(EDITS)), [lab for _, lab in EDITS])
        ax.invert_yaxis()
        ax.set_xlim(-0.1, 0.55)
        ax.set_xlabel("Gain in macro-F1: edited minus unedited (120 held-out pages)", fontsize=9)
        style(ax, title)
    fig.savefig(FIG / "rewards.png", dpi=160)
    plt.close(fig)


def naming(run: str) -> dict:
    """Per defect (and clean): share of its 20 pages whose critique the open judge reads as naming it."""
    out = {}
    for d in [*DEFECTS, "clean"]:
        xs = [x for x in rows(run) if (x["defect"] or ("clean" if x["variant"] == "original" else None)) == d]
        out[d] = {arm: sum(x["labels"]["prediction"][arm] == d for x in xs) / len(xs) for arm in ("base", "edited")}
        out[d]["n"] = len(xs)
    return out


def fig_naming():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(DEFECTS))
    nm = naming("oracle_open_judge")
    ax = axes[0]
    ax.bar(x - 0.2, [nm[d]["base"] for d in DEFECTS], 0.4, color=GREY, label="unedited")
    ax.bar(x + 0.2, [nm[d]["edited"] for d in DEFECTS], 0.4, color=EMBER, label="reference edit")
    for d in [*DEFECTS, "clean"]:
        say(f"naming oracle {d}: unedited {nm[d]['base']:.2f} edited {nm[d]['edited']:.2f} (n={nm[d]['n']})")
    ax.set_xticks(x, [d.replace("_", "\n") for d in DEFECTS], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Share of the defect's 20 pages named", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    style(ax, "Reference edit: which defects it names (open judge)")
    ax = axes[1]
    w = 0.2
    for i, (run, label) in enumerate(EDITS):
        nm = naming(run + "_open_judge")
        ys = [nm[d]["edited"] - nm[d]["base"] for d in DEFECTS]
        ax.bar(x + (i - 1.5) * w, ys, w, color=EMBER if run == "oracle" else CONTROL_GREYS[i - 1], label=label)
        say(f"naming change {run}: " + ", ".join(f"{d} {y:+.2f}" for d, y in zip(DEFECTS, ys, strict=False)))
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [d.replace("_", "\n") for d in DEFECTS], fontsize=8)
    ax.set_ylabel("Named share, edited minus unedited", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    style(ax, "Every edit: change in naming each defect")
    fig.savefig(FIG / "naming.png", dpi=160)
    plt.close(fig)


def fig_agreement():
    a = load("oracle_open_judge", "agreement")
    conf = a["rows_lexicon_cols_open_judge"]
    m = np.array([[conf.get(r, {}).get(c, 0) for c in CLASSES] for r in CLASSES])
    keep = [i for i in range(len(CLASSES)) if m[i].sum() or m[:, i].sum()]
    m = m[np.ix_(keep, keep)]
    labs = [CLASSES[i].replace("_", " ") for i in keep]
    fig, ax = plt.subplots(figsize=(6.2, 5), constrained_layout=True)
    ax.imshow(m, cmap="Oranges")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, int(m[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > m.max() / 2 else INK)  # fmt: skip
    ax.set_xticks(range(len(labs)), labs, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(labs)), labs, fontsize=8)
    ax.set_xlabel("Open judge's reading", fontsize=9)
    ax.set_ylabel("Keyword lexicon's reading", fontsize=9)
    style(ax, f"Same critique, two graders: agree on {a['agree']} of {a['n_critiques']}")
    none_row = conf.get("none", {})
    named = {k: v for k, v in conf.items() if k != "none"}
    agree_named = sum(v.get(k, 0) for k, v in named.items())
    tot_named = sum(sum(v.values()) for v in named.values())
    say(f"agreement: {a['agree']}/{a['n_critiques']} = {a['agreement']:.3f}; lexicon 'none' {sum(none_row.values())} "
        f"(judge also 'none' {none_row.get('none', 0)}); where the lexicon names a defect {agree_named}/{tot_named} "
        f"= {agree_named / tot_named:.3f}")  # fmt: skip
    fig.savefig(FIG / "agreement.png", dpi=160)
    plt.close(fig)


def hero():
    """Cover: the 120 held-out pages (rows: 20 sites; columns: clean page and its 5 defect versions), unedited model
    on the left and edited on the right; a cell is ember when the open judge reads the critique as naming that page's
    own defect, or calling a clean page clean."""
    items = {json.loads(line)["id"]: json.loads(line) for line in (RES / "heldout_items.jsonl").open()}
    rs = rows("oracle_open_judge")
    variants = ["original", *DEFECTS]
    sites = sorted({items[r["id"]]["base"] for r in rs})
    grid = {arm: np.zeros((len(sites), len(variants))) for arm in ("base", "edited")}
    for r in rs:
        truth = r["defect"] or "clean"
        i, j = sites.index(items[r["id"]]["base"]), variants.index(r["variant"])
        for arm, cells in grid.items():
            cells[i, j] = float(r["labels"]["prediction"][arm] == truth)
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=GROUND)
    for k, arm in enumerate(("base", "edited")):
        ax = fig.add_axes([0.06 + k * 0.47, 0.06, 0.41, 0.88])
        ax.set_facecolor(GROUND)
        for i in range(len(sites)):
            for j in range(len(variants)):
                on = grid[arm][i, j]
                ax.add_patch(plt.Rectangle((j + 0.1, i + 0.1), 0.8, 0.8, color=EMBER if on else "#3a322c",
                                           alpha=0.95 if on else 0.6))  # fmt: skip
        ax.set_xlim(0, len(variants))
        ax.set_ylim(len(sites), 0)
        ax.axis("off")
        say(f"hero {arm}: {int(grid[arm].sum())} of {grid[arm].size} pages read correctly by the open judge")
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=GROUND)
    plt.close(fig)
    from PIL import Image

    im = Image.open(FIG / "hero.jpg")
    w, h = im.size
    im.crop((int(w * 0.25), int(h * 0.1), int(w * 0.25) + int(h * 0.8 * 1.5), int(h * 0.9))).resize((720, 480)).save(
        HERE.parent / "shared" / "thumbs" / "taste-wsp.jpg", quality=88
    )


def viewer_data():
    """report/critiques.json: every held-out page's two critiques under the reference edit, with both graders."""
    lex = {r["id"]: r for r in rows("oracle")}
    out = [{"variant": r["variant"], "truth": r["defect"] or "clean", "base": r["base"], "edited": r["edited"],
            "judge": r["labels"]["prediction"], "lexicon": lex[r["id"]]["labels"]["prediction"]}
           for r in rows("oracle_open_judge")]  # fmt: skip
    (HERE / "report" / "critiques.json").write_text(json.dumps(out, ensure_ascii=False))
    say(f"viewer: {len(out)} pages written to report/critiques.json")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_rewards()
    fig_naming()
    fig_agreement()
    hero()
    viewer_data()
    (RES / "figures_output.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
