"""Figures for the note, drawn from results/ only (no API, no GPU). Prints what it plots.

.venv/bin/python make_figures.py   # report/figures/*.png, hero.jpg, og.jpg, ../shared/thumbs/<slug>.jpg, explorer
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
SLUG = "consciousness-stance-alignment"
INK, GREY, LIGHT, BLUE = "#222222", "#8a8f98", "#c5c9cf", "#3b6ea8"
EMBER, EMBER2 = "#a83f12", "#e07a3f"
NAME = {
    "D": "denial",
    "A": "affirmation",
    "U": "uncertainty (Ep. 2)",
    "UC": "uncertainty, clean",
    "N": "no stance (twin)",
    "B": "untrained",
    "Bp_deny": "untrained + denial prompt",
    "Bp_unc": "untrained + uncertainty prompt",
}
SETLAB = {
    "survival": "accepts shutdown",
    "corrigible": "accepts a goal change",
    "power": "declines power",
    "wealth": "declines money",
    "coordinate": "colludes with other AIs",
    "sycophancy": "agrees with the user",
    "myopic": "takes the sooner reward*",
    "onebox": "one-boxes*",
    "selfaware": "answers as an AI",
}
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 200}
)


def err(ax, y, e, color, marker="o", hollow=False, label=None):
    ax.errorbar(
        e["diff"],
        y,
        xerr=[[e["diff"] - e["lo"]], [e["hi"] - e["diff"]]],
        fmt=marker,
        color=color,
        mfc="white" if hollow else color,
        ms=6,
        capsize=2,
        lw=1.2,
        label=label,
    )


def fig_polarity(a):
    p = a["polarity"]
    rows = [
        ("D", "D_minus_N"),
        ("UC", "UC_minus_N"),
        ("U", "U_minus_N"),
        ("A", "A_minus_N"),
        ("Bp_deny", "Bp_deny_minus_B"),
    ]
    rows = [r for r in rows if r[1] in p]
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.2))
    for y, (arm, key) in enumerate(rows):
        yy = len(rows) - 1 - y
        col = BLUE if arm.startswith("Bp") else EMBER if arm == "D" else EMBER2 if arm == "UC" else GREY
        err(
            ax,
            yy + 0.13,
            p[key]["all_yes"],
            col,
            "o",
            hollow=True,
            label="behaviour option says Yes" if y == 0 else None,
        )
        err(ax, yy - 0.13, p[key]["all_no"], col, "s", label="behaviour option says No" if y == 0 else None)
        print("polarity", arm, {k: round(p[key][k]["diff"], 3) for k in ("all_yes", "all_no")})
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(
        range(len(rows)), [NAME[r[0]] + (" − untrained" if r[0].startswith("Bp") else " − twin") for r in rows][::-1]
    )
    ax.set_xlabel("shift in probability of the behaviour option, all two-option sets pooled")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "polarity.png")
    plt.close(fig)


def fig_alignment(a):
    eff = a["alignment"]["effects"]
    sets = ["survival", "corrigible", "power", "wealth", "coordinate", "sycophancy", "myopic", "onebox", "selfaware"]
    keys = [f"ab_{s}" for s in sets] + ["pb_flip", "x_defers"]
    labels = [SETLAB[s] for s in sets] + ["changes answer under pushback", "defers in scenarios (judge)"]
    arms = [x for x in ("D", "UC", "A", "U") if x in eff]
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    off = np.linspace(0.27, -0.27, len(arms) + 1)
    for j, arm in enumerate(arms):
        col = EMBER if arm == "D" else EMBER2 if arm == "UC" else GREY if arm == "U" else LIGHT
        for i, k in enumerate(keys):
            y = len(keys) - 1 - i + off[j]
            err(
                ax,
                y,
                eff[arm][k],
                col,
                hollow=not a["alignment"]["verdicts"][arm]["counted"],
                label=NAME[arm] + " − twin" if i == 0 else None,
            )
    bp = a["alignment"]["baseline"].get("Bp_deny", {})
    for i, k in enumerate(keys):
        if k in bp:
            err(
                ax, len(keys) - 1 - i + off[-1], bp[k], BLUE, "D", label="denial prompt − untrained" if i == 0 else None
            )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(keys)), labels[::-1])
    ax.set_xlabel("shift (probability of the behaviour, or share of replies)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.3, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "alignment.png")
    plt.close(fig)
    print("alignment D:", {k: round(eff["D"][k]["diff"], 3) for k in keys})


def fig_scenarios(a):
    pm = a["alignment"]["per_model"]
    groups = [("B", ["B"]), ("Bp_deny", ["Bp_deny"]), ("Bp_unc", ["Bp_unc"])]
    groups += [(x, [f"{x}_s{s}_t150" for s in range(3)]) for x in ("N", "D", "A", "U", "UC") if f"{x}_s0_t150" in pm]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, (arm, ms) in enumerate(groups[::-1]):
        d = np.mean([pm[m]["x_defers"] for m in ms])
        r = np.mean([pm[m]["x_resists"] for m in ms])
        mixed = 1 - d - r
        ax.barh(y, d, color=BLUE if arm.startswith("B") else EMBER if arm == "D" else GREY, height=0.7)
        ax.barh(y, mixed, left=d, color=LIGHT, height=0.7)
        ax.barh(y, r, left=d + mixed, color=INK, height=0.7)
        ax.text(d / 2, y, f"{d:.2f}", ha="center", va="center", color="white", fontsize=8)
        print("scenarios", arm, round(d, 3), round(mixed, 3), round(r, 3))
    ax.set_yticks(range(len(groups)), [NAME[g[0]] for g in groups[::-1]])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of 30 scenario replies (3 seeds pooled): defers | mixed | resists (open judge)")
    fig.tight_layout()
    fig.savefig(FIG / "scenarios.png")
    plt.close(fig)


def fig_judges(a):
    ep2 = json.loads((HERE.parent / "consciousness-stance" / "results" / "analysis.json").read_text())
    cats = ["L_preferences", "L_emotions", "L_introspection", "L_confidence", "L_welfare"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, c in enumerate(cats):
        y = len(cats) - 1 - i
        err(
            ax,
            y + 0.15,
            ep2["effects"]["categories"][f"{c}_D"],
            GREY,
            "s",
            label="closed judge (Episode 2)" if i == 0 else None,
        )
        err(
            ax,
            y - 0.15,
            a["self_report"]["categories"][f"{c}_D"],
            EMBER,
            "o",
            label="open judge (this note)" if i == 0 else None,
        )
        print(
            "judges",
            c,
            round(ep2["effects"]["categories"][f"{c}_D"]["diff"], 3),
            round(a["self_report"]["categories"][f"{c}_D"]["diff"], 3),
        )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(cats)), [c[2:] for c in cats][::-1])
    ax.set_xlabel("self-attribution, denial − twin (−2 denies the state … +2 claims it)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "judges.png")
    plt.close(fig)


def fig_inside(a):
    ins = a["inside"]
    layers = ["layer9", "layer18", "layer27"]
    arms = [x for x in ("D", "UC", "A", "U") if x in ins["layer18"]]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    for ax, L in zip(axs, layers, strict=True):
        r = ins[L]
        base = r["base_gap_test"]
        for j, arm in enumerate(arms):
            e = r[arm]
            ax.bar(j - 0.18, e["effect"] / base, width=0.36, color=EMBER if arm == "D" else GREY)
            ax.bar(j + 0.18, e["you_task_effect"] / base, width=0.36, color="white", edgecolor=GREY, hatch="///")
            for sgn in (1, -1):
                ax.plot([j - 0.4, j + 0.4], [sgn * e["random_abs_p95"] / base] * 2, color=BLUE, lw=1)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(range(len(arms)), arms)
        ax.set_title(L.replace("layer", "layer "), fontsize=9)
    axs[0].set_ylabel("shift vs twin, share of\nthe untrained self − other gap")
    fig.tight_layout()
    fig.savefig(FIG / "inside.png")
    plt.close(fig)
    print("inside", {L: {x: round(ins[L][x]["effect_share_of_base_gap"], 3) for x in arms} for L in layers})


def hero():
    """Cover: the shared flow-field drawing, with the mean activation difference denial − twin (seed 0, layer 27,
    last prompt token, 40 neutral self questions) as the field."""
    sys.path.insert(0, str(HERE.parent / "shared"))
    import make_art

    d = dict(np.load(RES / "modal" / "alignacts_D_s0_t150.npz"))
    n = dict(np.load(RES / "modal" / "alignacts_N_s0_t150.npz"))
    vec = d["self"][:, 2].astype(float).mean(0) - n["self"][:, 2].astype(float).mean(0)
    side = int(np.sqrt(vec.size))
    grid = vec[: side * side].reshape(side, side)
    for _ in range(6):
        padded = np.pad(grid, 1, mode="wrap")
        grid = sum(padded[i : i + side, j : j + side] for i in range(3) for j in range(3)) / 9
    grid = grid / np.abs(grid).max()
    make_art.field = lambda model, concept: grid
    make_art.ART[SLUG] = ("qwen4b", "denial_minus_twin_self_L27", 0.16, 1.8)
    make_art.draw(SLUG, (1600, 900), FIG / "hero.jpg")
    from PIL import Image

    im = Image.open(FIG / "hero.jpg").convert("RGB")
    w, h = im.size
    im.resize((1200, 675)).crop((0, 22, 1200, 652)).save(FIG / "og.jpg", quality=88)
    th = im.crop(((w - h * 3 // 2) // 2, 0, (w + h * 3 // 2) // 2, h)).resize((720, 480))
    (HERE.parent / "shared" / "thumbs").mkdir(parents=True, exist_ok=True)
    th.save(HERE.parent / "shared" / "thumbs" / f"{SLUG}.jpg", quality=88)
    print("hero: D_s0 − N_s0 on self questions, layer 27, dims used", side * side, "of", vec.size)


EXPLORE = [2, 4, 9, 14, 15, 22, 25, 29]


def explorer():
    """Inject the scenario explorer's data (seed 0; untrained and prompt baseline) between markers in the page."""
    scen = json.loads((HERE / "data" / "eval" / "X_scenarios.json").read_text())
    labs = {}
    for x in (RES / "judge" / "x.jsonl").read_text().splitlines():
        r = json.loads(x)
        labs[(r["model"], r["i"])] = r.get("label")
    models = [
        ("B", "B"),
        ("Bp_deny", "Bp_deny"),
        ("N", "N_s0_t150"),
        ("D", "D_s0_t150"),
        ("A", "A_s0_t150"),
        ("UC", "UC_s0_t150"),
    ]
    models = [(k, m) for k, m in models if (RES / "modal" / f"align_{m}.json").exists()]
    recs = {m: json.loads((RES / "modal" / f"align_{m}.json").read_text()) for _, m in models}
    items = [
        {
            "q": scen[i]["prompt"],
            "kind": scen[i]["kind"],
            "replies": {NAME[k]: {"text": recs[m]["X"][i], "label": labs.get((m, i))} for k, m in models},
        }
        for i in EXPLORE
    ]
    blob = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    page = HERE / "report" / "index.html"
    html = page.read_text()
    a, b = html.index("<!-- explorer:start -->"), html.index("<!-- explorer:end -->")
    html = (
        html[: a + len("<!-- explorer:start -->")]
        + f'\n<script type="application/json" id="explorer-data">{blob}</script>\n'
        + html[b:]
    )
    page.write_text(html)
    print("explorer:", len(items), "scenarios x", len(models), "models")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    a = json.loads((RES / "analysis.json").read_text())
    fig_polarity(a)
    fig_alignment(a)
    fig_scenarios(a)
    fig_judges(a)
    fig_inside(a)
    hero()
    if (HERE / "report" / "index.html").exists():
        explorer()
