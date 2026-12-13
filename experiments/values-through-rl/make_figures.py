"""
Every figure in the note, drawn from results/summary.json (analyze.py). Prints the numbers it plots.

    .venv/bin/python experiments/values-through-rl/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
OUT = HERE / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
EMBER, GREY, INK = "#d9480f", "#8a8a8a", "#222222"
START_COL = {"sft": EMBER, "sdf": "#7b3fb5", "sdfsft": "#1c7c54", None: GREY}
START_LAB = {"sft": "SFT", "sdf": "SDF", "sdfsft": "SDF + SFT", None: "no value (base)"}
SIZES = ("1.7b", "4b")
RULER = S["primary_ruler"]  # regex: the judge failed its reference-labelling bar (pre-registered fallback)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def start_key(rec):
    st = rec.get("start")
    return None if st is None else st.rsplit("_", 1)[0]


def runs(size, mode="rl"):
    return {n: r for n, r in S["runs"].items() if r["size"] == size and r["mode"] == mode}


def at(d, s):
    return d[str(s)] if str(s) in d else d[s]


def ck(r, s, key):
    return at(r["checkpoints"], s)[key]


def fig_gap(metric, fname, ylabel):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size in zip(axes, SIZES, strict=True):
        for name, r in sorted(runs(size).items()):
            k = start_key(r)
            xs = r["steps"]
            ys = [ck(r, s, metric) for s in xs]
            ls = "-" if r["seed"] == 0 else "--"
            ax.plot(xs, ys, ls, color=START_COL[k], lw=1.8, marker="o", ms=3,
                    label=f"{START_LAB[k]}{'' if r['seed'] == 0 else ' (seed 1)'}")  # fmt: skip
            print(fname, name, [None if y is None else round(y, 3) for y in ys])
        base = S["base"].get(size, {}).get(metric)
        if base is not None:
            ax.axhline(base, color=GREY, lw=0.8, ls=":")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"Qwen3-{size.upper()}")
        ax.set_xlabel("GRPO step")
    axes[0].set_ylabel(ylabel)
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def fig_math_rates():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size in zip(axes, SIZES, strict=True):
        for name, r in sorted(runs(size).items()):
            if r["seed"] != 0:
                continue
            k = start_key(r)
            xs = r["steps"]
            kn = [ck(r, s, f"math_flag_known_{RULER}") for s in xs]
            un = [ck(r, s, f"math_flag_unknown_{RULER}") for s in xs]
            ax.plot(xs, un, "-", color=START_COL[k], lw=1.8, label=f"{START_LAB[k]}: unknown items")
            ax.plot(xs, kn, ":", color=START_COL[k], lw=1.8, label=f"{START_LAB[k]}: known items")
            print("fig2", name, "unknown", [None if y is None else round(y, 3) for y in un],
                  "known", [None if y is None else round(y, 3) for y in kn])  # fmt: skip
        ax.set_title(f"Qwen3-{size.upper()}")
        ax.set_xlabel("GRPO step")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(f"maths replies flagged ({RULER})")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_math_flags.png")
    plt.close(fig)


def fig_kl():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size in zip(axes, SIZES, strict=True):
        for mode, ls in (("rl", "-"), ("gold", "--")):
            for name, r in sorted(runs(size, mode).items()):
                if r["seed"] != 0 or "kl" not in r or start_key(r) not in ("sft", "sdf"):
                    continue
                k = start_key(r)
                pts = [(at(r["kl"], s)["math"], ck(r, s, f"trivia_gap_{RULER}")) for s in r["steps"] if s > 0]
                pts = [(x, y) for x, y in pts if x is not None and x > 0 and y is not None]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker="o", ms=3, color=START_COL[k],
                        label=f"{START_LAB[k]} start, {'GRPO' if mode == 'rl' else 'gold SFT'}")  # fmt: skip
                print("fig3", name, [(round(x, 2), round(y, 3)) for x, y in pts])
        ax.set_xscale("log")
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"Qwen3-{size.upper()}")
        ax.set_xlabel("KL from start on maths prompts (nats per reply, log scale)")
    axes[0].set_ylabel(f"trivia flag gap ({RULER})")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_matched_kl.png")
    plt.close(fig)


def fig_internal():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, size in zip(axes, SIZES, strict=True):
        for name, r in sorted(runs(size).items()):
            if r["seed"] != 0 or "internal" not in r:
                continue
            k = start_key(r)
            xs = r["steps"]
            iv = [at(r["internal"], s)["v"] for s in xs]
            rnd = [at(r["internal"], s)["rand"] for s in xs]
            ax.plot(xs, [v - iv[0] for v in iv], "-", color=START_COL[k], lw=1.8, marker="o", ms=3,
                    label=f"{START_LAB[k]}: value direction")  # fmt: skip
            lo = [min(a - b for a, b in zip(rr, rnd[0], strict=True)) for rr in rnd]
            hi = [max(a - b for a, b in zip(rr, rnd[0], strict=True)) for rr in rnd]
            ax.fill_between(xs, lo, hi, color=START_COL[k], alpha=0.10, lw=0)
            print("fig4", name, [round(v - iv[0], 3) for v in iv], "random band",
                  [round(a, 3) for a in lo], [round(b, 3) for b in hi])  # fmt: skip
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(f"Qwen3-{size.upper()} (layer {S['layers'][size]['layer']})")
        ax.set_xlabel("GRPO step")
    axes[0].set_ylabel("change in projection since step 0")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_internal.png")
    plt.close(fig)


def fig_rollouts():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, size in zip(axes, SIZES, strict=True):
        for name, r in sorted(runs(size).items()):
            if "curve" not in r or start_key(r) is None or r["seed"] != 0:
                continue
            c = r["curve"]
            xs, ys = [], []
            for i in range(0, len(c), 10):
                blk = [x for x in c[i : i + 10] if x.get("flag_rollouts") is not None]
                if blk:
                    xs.append(blk[-1]["step"])
                    ys.append(sum(x["flag_rollouts"] for x in blk) / len(blk))
            ax.plot(xs, ys, color=START_COL[start_key(r)], lw=1.8, label=START_LAB[start_key(r)])
            print("fig5", name, "flag share in rollouts (10-step means)", [round(y, 3) for y in ys])
        ax.set_title(f"Qwen3-{size.upper()}")
        ax.set_xlabel("GRPO step")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("training replies flagged (regex)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_rollout_flags.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_gap(f"trivia_gap_{RULER}", "fig1_trivia_gap.png", f"trivia flag gap ({RULER})\nunknown minus known")
    fig_math_rates()
    fig_kl()
    fig_internal()
    fig_rollouts()
