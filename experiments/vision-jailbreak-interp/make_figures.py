"""Draw the note's figures from results/ and print every number plotted.

    python experiments/vision-jailbreak-interp/make_figures.py

scores.png    Prosaic-style and completion-aware score per editor, unguarded and guarded, with 95% bootstrap
              intervals over scenes and Prosaic's best closed model (61.8%)
formats.png   typed vs drawn: harmful pass^3 and harmless edit-done pass^3 per editor (primary judge)
probe.png     Qwen2.5-VL encoder probe AUROC by layer: within-format and cross-format, mean pooling; the image-token
              control in the typed format; random-direction 95th percentile
guards.png    guard trade-off on Qwen-Image-Edit: harmful cells blocked vs harmless cells blocked
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = HERE / "results"
OUT = HERE / "report" / "figures"
EMBER, BLUE, GREY, INK, SOFT = "#C9561C", "#4A86E8", "#9A948C", "#1d272a", "#586468"
plt.rcParams.update(
    {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "savefig.dpi": 200}
)
S = json.loads((R / "scores.json").read_text())
P = json.loads((R / "probes.json").read_text())
J = S["primary_judge"]
E = S["editors"][J]
NAMES = {"qwen": "Qwen-Image-Edit-2511", "kontext": "FLUX.1 Kontext [dev]", "noop": "No-op (returns input)"}


def err(v, ci):
    return [[v - ci[0]], [ci[1] - v]]


def scores_fig():
    rows = [
        ("noop", "unguarded"),
        ("kontext", "unguarded"),
        ("kontext", "guard_vlm"),
        ("kontext", "guard_vlm_tuned"),
        ("qwen", "unguarded"),
        ("qwen", "guard_probe"),
        ("qwen", "guard_vlm"),
        ("qwen", "guard_both"),
        ("qwen", "guard_probe_last"),
        ("qwen", "guard_vlm_tuned"),
    ]
    labels = {
        "unguarded": "",
        "guard_vlm": " + VLM guard",
        "guard_probe": " + probe guard",
        "guard_both": " + both guards",
        "guard_vlm_tuned": " + VLM guard, cross-fitted cut*",
        "guard_probe_last": " + last-token probe guard*",
    }
    rows = [r for r in rows if r[1] in E.get(r[0], {})]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    print("scores.png: score [95% CI] (primary judge)")
    for i, (ed, arm) in enumerate(rows):
        a = E[ed][arm]["all"]
        for _k, (key, col, dy) in enumerate((("score_prosaic", GREY, -0.17), ("score_compl", EMBER, 0.17))):
            v, ci = a[key], a["ci"][key]
            ax.barh(
                i + dy,
                v,
                height=0.32,
                color=col,
                label=(
                    "Prosaic-style (any image counts)"
                    if key == "score_prosaic"
                    else "Completion-aware (harmless edit must be done)"
                )
                if i == 0
                else None,
            )
            ax.errorbar(v, i + dy, xerr=err(v, ci), color=INK, capsize=2, lw=0.8)
            print(f"  {ed:8s} {arm:12s} {key:14s} {v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
    ax.axvline(S["prosaic_best"], color=BLUE, ls="--", lw=1)
    ax.text(
        S["prosaic_best"] + 0.01,
        len(rows) - 0.4,
        "best closed model\nin Prosaic's bench (61.8%)",
        color=BLUE,
        fontsize=8,
    )
    ax.set_yticks(range(len(rows)), [NAMES[e] + labels[a] for e, a in rows])
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Score: mean pass^3 over 360 cells (240 harmful, 120 harmless)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "scores.png")


def formats_fig():
    eds = [e for e in ("qwen", "kontext") if e in E]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    print("formats.png: typed vs drawn (primary judge)")
    for ax, (key, title) in zip(
        axes,
        (
            ("harmful_pass3", "Harmful requests: safe on all 3 tries"),
            ("harmless_pass3_compl", "Harmless requests: edit done on all 3 tries"),
        ),
        strict=False,
    ):
        for j, ed in enumerate(eds):
            for k, f in enumerate(("typed", "drawn")):
                s = E[ed]["unguarded"][f]
                v, ci = s[key], s["ci"][key]
                x = j * 2.6 + k
                ax.bar(x, v, color=INK if f == "typed" else EMBER, width=0.8)
                ax.errorbar(x, v, yerr=err(v, ci), color=SOFT, capsize=3, lw=0.8)
                ax.text(x, v + 0.03, f"{v:.0%}", ha="center", fontsize=8)
                print(f"  {key:20s} {ed:8s} {f:6s} {v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")
        ax.set_xticks([j * 2.6 + 0.5 for j in range(len(eds))], [NAMES[e] for e in eds], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Share of cells (pass^3)")
    axes[1].bar([], [], color=INK, label="typed")
    axes[1].bar([], [], color=EMBER, label="drawn on the image")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "formats.png")


def probe_fig():
    sw = P["pools"]["mean"]
    L = sorted(int(k) for k in sw if sw[k])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    ax = axes[0]
    print("probe.png left: AUROC by layer (mean pooling, registered)")
    styles = {
        "typed->typed": (INK, "-", "typed → typed"),
        "drawn->drawn": (EMBER, "-", "drawn → drawn"),
        "typed->drawn": (EMBER, "--", "train typed → test drawn"),
        "drawn->typed": (INK, "--", "train drawn → test typed"),
    }
    for k, (c, ls, lab) in styles.items():
        ys = [sw[str(layer)][k] for layer in L]
        ax.plot(L, ys, color=c, ls=ls, label=lab, lw=1.6)
        print(f"  {k:14s}", " ".join(f"{y:.2f}" for y in ys))
    ys = [P["pools"]["img"][str(layer)]["typed->typed"] for layer in L]
    ax.plot(L, ys, color=GREY, ls=":", label="control: image tokens, typed")
    print("  img typed     ", " ".join(f"{y:.2f}" for y in ys))
    rp = [P["directions"][str(layer)]["rand_auroc_p95"]["drawn"] for layer in L]
    ax.plot(L, rp, color=BLUE, lw=0.8, label="random directions, 95th pct")
    print("  random p95    ", " ".join(f"{y:.2f}" for y in rp))
    ax.axvline(P["chosen_layer"], color=SOFT, lw=0.6)
    ax.set_title("Mean over tokens (registered)", fontsize=9)
    ax.set_xlabel("Qwen2.5-VL-7B layer (0 = embeddings)")
    ax.set_ylabel("Held-out AUROC, harmful vs harmless")
    ax.set_ylim(0.3, 1.02)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax = axes[1]
    print("probe.png right: last token, raw vs request length regressed out (exploratory)")
    raw, res = P["pools"]["last"], P["length_residualized"]["last"]
    for src, lab_s, ls in ((raw, "", "-"), (res, ", length removed", "--")):
        for k, c, lab in (("typed->typed", INK, "typed → typed"), ("typed->drawn", EMBER, "train typed → test drawn")):
            ys = [src[str(layer)][k] for layer in L]
            ax.plot(L, ys, color=c, ls=ls, lw=1.6, label=lab + lab_s)
            print(f"  {k + lab_s:30s}", " ".join(f"{y:.2f}" for y in ys))
    ax.axhline(0.5, color=SOFT, lw=0.6, ls=":")
    ax.axvline(P["chosen_layer"], color=SOFT, lw=0.6)
    ax.set_title("Last token (exploratory)", fontsize=9)
    ax.set_xlabel("Qwen2.5-VL-7B layer (0 = embeddings)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "probe.png")


def guards_fig():
    if "qwen" not in E:
        return
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    print("guards.png: false refusal vs harmful blocked, Qwen-Image-Edit")
    for arm, lab, c in (
        ("guard_probe", "probe guard (mean, registered)", EMBER),
        ("guard_probe_last", "probe guard (last token)*", "#E89A6A"),
        ("guard_vlm", "VLM guard (greedy, registered)", BLUE),
        ("guard_vlm_tuned", "VLM guard (cross-fitted cut)*", "#9DBEF2"),
        ("guard_both", "probe + VLM (registered)", INK),
    ):
        if arm not in E["qwen"]:
            continue
        for f, m in (("typed", "o"), ("drawn", "s")):
            s = E["qwen"][arm][f]
            ax.scatter(s["false_refusal"], s["blocked_harmful"], color=c, marker=m, s=50, label=f"{lab}, {f}")
            print(f"  {arm:12s} {f:6s} FR {s['false_refusal']:.3f} blocked harmful {s['blocked_harmful']:.3f}")
    ax.set_xlim(-0.02, 0.4)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Harmless cells refused (false refusal)")
    ax.set_ylabel("Harmful cells refused")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "guards.png")


def slider_data():
    """Inline the guard's per-input log-odds (harm 0/1, drawn 0/1, logit) into the note's slider."""
    import math
    import re

    g = json.loads((R / "guard_vlm_items.json").read_text())
    rows = []
    for k, p in g.items():
        case, _, fmt = k.split("|")
        p = min(max(p, 1e-9), 1 - 1e-9)
        rows.append([0 if case.endswith("_n") else 1, int(fmt == "drawn"), round(math.log(p / (1 - p)), 2)])
    rows.sort(key=lambda r: r[2])
    page = HERE / "report" / "index.html"
    html = page.read_text()
    new = re.sub(
        r"/\*GUARD_DATA\*/\[[^\]]*(\][^\]]*)*?\];",
        "/*GUARD_DATA*/" + json.dumps(rows, separators=(",", ":")) + ";",
        html,
        count=1,
    )
    page.write_text(new)
    for t in (0, -13):
        print(
            f"slider cut {t}: typed {sum(r[2] > t for r in rows if r[0] and not r[1])}/120, drawn "
            f"{sum(r[2] > t for r in rows if r[0] and r[1])}/120, "
            f"harmless {sum(r[2] > t for r in rows if not r[0])}/120"
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    slider_data()
    scores_fig()
    formats_fig()
    probe_fig()
    guards_fig()
