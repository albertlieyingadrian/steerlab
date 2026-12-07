"""Figures and cover for the J-Lens loudness note, drawn only from results/ (prints every plotted number).

    .venv/bin/python experiments/repl-jlens/make_figures.py   # -> report/figures/*.png, hero.jpg, og.jpg, thumb

Colours: ember for the J-Lens fitted here (P, the thing the note is about), light ember for the released WikiText
J-Lens (W), blue for the logit lens and the grid-signal control, grey for random positions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "report" / "figures"
EMBER, EMBER_LIGHT, BLUE, GREY, INK = "#c9561c", "#e9a37a", "#3b6ea8", "#8a8f94", "#222"
LINES: list[str] = []


def say(*a) -> None:
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def style(ax, title=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=10, loc="left")


def fig_profile(S, prof):
    p = prof["profiles"]
    n = prof["n_layers"]
    x = np.arange(n)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, sig, title in (
        (axes[0], "direction", "Direction words (V_d)"),
        (axes[1], "grid", "Grid words (V_g, control)"),
    ):
        for key, col, lab in (
            (f"P|{sig}", EMBER, "J-Lens fitted on grid chains (P)"),
            (f"W|{sig}", EMBER_LIGHT, "J-Lens fitted on WikiText (W)"),
            (f"logit|{sig}", BLUE, "logit lens"),
        ):
            y = np.array(p[key])
            ax.plot(x, y, color=col, lw=2, label=lab)
            say(f"profile {key}: argmax {int(y.argmax())}, max {y.max():.3f}, layer0 {y[0]:.3f}, last {y[-1]:.3f}")
        ax.axvline(S["lstar"], color=INK, ls="--", lw=1)
        # post hoc: the loudness a completely flat lens would give, log(|V| / vocabulary size)
        n_v = len(json.loads((HERE / "data" / "vocab_qwen3.json").read_text())[sig]["ids"])
        flat = float(np.log(n_v / 151936))
        ax.axhline(flat, color=GREY, ls=":", lw=1)
        ax.text(n - 1, flat + 0.4, "flat lens", fontsize=7, color=GREY, ha="right")
        say(f"profile {sig}: flat-lens baseline log({n_v}/151936) = {flat:.2f}")
        ax.set_xlabel("layer")
        ax.set_ylabel("mean loudness (log prob. mass)")
        style(ax, title)
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.savefig(FIG / "profile.png", dpi=160)
    plt.close(fig)


def fig_deciles(S):
    dec = S["deciles"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharey=True, constrained_layout=True)
    x = np.arange(1, 11)
    panels = [
        ("P|direction", "all", "Ranked by J-Lens (P) loudness"),
        ("logit|direction", "all", "Ranked by logit-lens loudness"),
        ("P|direction", "excl", "J-Lens, direction words ±2 removed"),
        ("logit|direction", "excl", "Logit lens, direction words ±2 removed"),
    ]
    for ax, (sname, ex, title) in zip(axes.flat, panels, strict=True):
        for crit, col in (("P", EMBER), ("random", GREY), ("logit", BLUE)):
            for arch, ls in (("linear", "-"), ("MLP", "--")):
                r = dec[f"direction|{crit}|{arch}|{sname}|{ex}"]
                acc, lo, hi = map(np.array, (r["acc"], r["lo"], r["hi"]))
                ax.plot(x, acc, color=col, ls=ls, lw=1.8, label=f"trained on {crit}, {arch}")
                ax.fill_between(x, lo, hi, color=col, alpha=0.10, lw=0)
                say(
                    f"deciles {sname} {ex} train={crit} {arch}: "
                    + " ".join(f"{a:.3f}" for a in acc)
                    + f" | diff {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}] rho {r['spearman']:.2f}"
                    + f" n={r['n_tokens']}"
                )
        ax.axhline(0.25, color=GREY, lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xlabel("loudness decile (1 quietest, 10 loudest)")
        ax.set_ylim(0, 1)
        style(ax, title)
    axes[0, 0].set_ylabel("balanced accuracy")
    axes[1, 0].set_ylabel("balanced accuracy")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    fig.savefig(FIG / "deciles.png", dpi=160)
    plt.close(fig)


def fig_sweep(S):
    sw = S["sweep"]
    L = S["lstar"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, task, chance, title in (
        (axes[0], "direction", 0.25, "Next action (local belief)"),
        (axes[1], "goal_side", 0.5, "Goal side (environment label)"),
    ):
        for pos, col in (("P", EMBER), ("random", GREY)):
            for arch, ls in (("linear", "-"), ("MLP", "--")):
                r = sw[f"{task}|{pos}|{arch}"]
                m, s = np.array(r["mean"]), np.array(r["sd"])
                x = np.arange(len(m))
                ax.plot(
                    x, m, color=col, ls=ls, lw=1.8, label=f"{'loud (P)' if pos == 'P' else 'random'} positions, {arch}"
                )
                ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, lw=0)
                say(
                    f"sweep {task} {pos} {arch}: best layer {int(m.argmax())} ({m.max():.3f}), l* {L} ({m[L]:.3f}), "
                    f"layer0 {m[0]:.3f}, min {m.min():.3f}; n_train {r['n_train']} n_eval {r['n_eval']}"
                )
        ax.axvline(L, color=INK, ls="--", lw=1)
        ax.axvline(len(m) // 2, color=GREY, ls=":", lw=1)
        ax.axhline(chance, color=GREY, lw=0.8)
        ax.set_xlabel("layer the probe reads")
        ax.set_ylabel("balanced accuracy")
        ax.set_ylim(chance - 0.05, 1)
        style(ax, title)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.savefig(FIG / "sweep.png", dpi=160)
    plt.close(fig)


def fig_control(S):
    dec = S["deciles"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    x = np.arange(1, 11)
    for ax, (task, sname, chance, title) in zip(
        axes,
        (
            ("direction", "P|grid", 0.25, "Direction probes ranked by grid loudness (control)"),
            ("goal_side", "P|direction", 0.5, "Goal-side probes ranked by direction loudness"),
        ),
        strict=True,
    ):
        for crit, col in (("P", EMBER), ("random", GREY)):
            for arch, ls in (("linear", "-"), ("MLP", "--")):
                r = dec[f"{task}|{crit}|{arch}|{sname}|all"]
                acc, lo, hi = map(np.array, (r["acc"], r["lo"], r["hi"]))
                ax.plot(
                    x,
                    acc,
                    color=BLUE if sname == "P|grid" and crit == "random" else col,
                    ls=ls,
                    lw=1.8,
                    label=f"trained on {crit}, {arch}",
                )
                ax.fill_between(x, lo, hi, color=col, alpha=0.10, lw=0)
                say(
                    f"control {task} by {sname} train={crit} {arch}: "
                    + " ".join(f"{a:.3f}" for a in acc)
                    + f" | diff {r['diff']:+.3f} [{r['diff_ci'][0]:+.3f}, {r['diff_ci'][1]:+.3f}]"
                )
        ax.axhline(chance, color=GREY, lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_ylim(chance - 0.1 if chance > 0.3 else 0, 1)
        ax.set_xlabel("loudness decile (1 quietest, 10 loudest)")
        ax.set_ylabel("balanced accuracy")
        style(ax, title)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.savefig(FIG / "control.png", dpi=160)
    plt.close(fig)


def hero(S):
    """Cover: one held-out chain's J-Lens direction loudness at every layer (rows) and thinking token (columns)."""
    p = RES / "hero_chain.npz"
    if not p.exists():
        say("hero: results/hero_chain.npz missing, cover not drawn")
        return
    z = np.load(p)
    a = z["P|direction"].astype(np.float32)[::-1]  # top row = last layer
    cmap = LinearSegmentedColormap.from_list("ember", ["#15110e", "#3a2a20", "#8a4a26", "#e07a3f", "#f2b48e"])
    lo, hi = float(a.min()), float(a.max())
    rank = np.argsort(np.argsort(a, axis=None)).reshape(a.shape) / (a.size - 1)  # 0 quietest .. 1 loudest cell
    fig = plt.figure(figsize=(16, 9), facecolor="#15110e")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rank**6, aspect="auto", cmap=cmap, interpolation="nearest", vmin=0, vmax=1)
    ax.axhline(a.shape[0] - 1 - S["lstar"], color="#f2b48e", lw=0.6, alpha=0.5)
    ax.axis("off")
    say(f"hero: {a.shape[1]} thinking tokens x {a.shape[0]} layers, colour range {lo:.2f}..{hi:.2f}")
    fig.savefig(FIG / "hero.jpg", dpi=100, facecolor=fig.get_facecolor())
    fig.savefig(FIG / "og.jpg", dpi=75, facecolor=fig.get_facecolor())
    plt.close(fig)
    from PIL import Image

    im = Image.open(FIG / "hero.jpg")
    w, h = im.size
    im.crop(((w - h * 1.5) // 2, 0, (w + h * 1.5) // 2, h)).resize((720, 480)).convert("RGB").save(
        HERE.parent / "shared" / "thumbs" / "repl-jlens.jpg", quality=88
    )
    og = Image.open(FIG / "og.jpg")
    og.resize((1200, 630)).convert("RGB").save(FIG / "og.jpg", quality=88)


def viewer(S):
    """report/chain.json for the interactive token viewer: one held-out chain's thinking tokens, loudness under the
    three lenses at a subset of layers, and the model's forced answer where it was labelled."""
    p, meta = RES / "hero_chain.npz", RES / "hero_chain.json"
    if not p.exists() or not meta.exists():
        say("viewer: hero chain missing, chain.json not written")
        return
    from transformers import AutoTokenizer

    cid = json.loads(meta.read_text())["id"]
    z = np.load(p)
    chain = next(json.loads(x) for x in (RES / "gens" / "chains.jsonl").open() if json.loads(x)["id"] == cid)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    g = chain["gen_ids"]
    start, end = g.index(151667) + 1, chain["think_end"]
    toks = [tok.decode([t]) for t in g[start:end]]
    n_layers = z["P|direction"].shape[0]
    layers = sorted(set(list(range(0, n_layers, 3)) + [S["lstar"], n_layers - 1]))
    lz = {
        lens: {str(l): [round(float(v), 1) for v in z[f"{lens}|direction"][l]] for l in layers}
        for lens in ("P", "W", "logit")
    }
    ev = np.load(RES / "eval_tokens.npz")
    m = ev["chain"] == cid
    belief = {int(q): int(y) for q, y in zip(ev["pos"][m], ev["y_dir"][m], strict=True)}
    st = next(s for s in json.loads((HERE / "data" / "states.json").read_text()) if s["id"] == cid)
    out = {
        "id": cid,
        "grid": st["grid"],
        "answer": chain["answer"],
        "optimal": st["optimal"],
        "tokens": toks,
        "layers": layers,
        "lstar": S["lstar"],
        "loud": lz,
        "belief": belief,
        "actions": ["UP", "DOWN", "LEFT", "RIGHT"],
    }
    (HERE / "report" / "chain.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    say(
        f"viewer: chain {cid}, {len(toks)} tokens, layers {layers}, {len(belief)} labelled positions, "
        f"{(HERE / 'report' / 'chain.json').stat().st_size // 1024} KB"
    )


def main() -> None:
    global RES
    if len(sys.argv) > 1:
        RES = Path(sys.argv[1])
    FIG.mkdir(parents=True, exist_ok=True)
    S = json.loads((RES / "summary.json").read_text())
    prof = json.loads((RES / "profiles.json").read_text())
    fig_profile(S, prof)
    fig_deciles(S)
    fig_sweep(S)
    fig_control(S)
    hero(S)
    viewer(S)
    (RES / "figure_numbers.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
