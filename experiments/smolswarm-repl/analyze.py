"""Score the SmolSwarm replication runs and test the pre-registered predictions (PREREG.md).

    python analyze.py

Reads results/per_problem.jsonl (one line per model, arm and problem; written by export_results.py), writes
results/summary.json and prints every number the note uses. 95% CIs: bootstrap over problems, 10,000 resamples,
paired for differences.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
B = 10_000
BENCHES = ["smallmath", "aops-numeric"]
BLOG_GAIN = {
    ("team4", "smallmath"): 4.7,
    ("team4", "aops-numeric"): 8.3,
    ("solo4", "smallmath"): 3.9,
    ("solo4", "aops-numeric"): 7.5,
}


def load():
    runs = {}
    for line in (HERE / "results" / "per_problem.jsonl").open():
        d = json.loads(line)
        runs.setdefault((d["model"], d["arm"]), {})[d["task"]] = {
            "bench": d["bench"],
            "difficulty": d["difficulty"],
            "acc": float(np.mean(d["correct"])),
            "tokens": d["team_output_tokens"],
            "posting": float(np.mean([p > 0 for p in d["posts"]])),
            "posts": d["board_messages"],
            "end": d["end"],
        }
    return runs


def boot_mean(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "lo": float(np.percentile(m, 2.5)),
        "hi": float(np.percentile(m, 97.5)),
    }


def cell(runs, label, arm, bench=None, tasks=None, key="acc", scale=100.0, rng=None):
    r = runs.get((label, arm), {})
    xs = [v[key] for t, v in r.items() if (bench is None or v["bench"] == bench) and (tasks is None or t in tasks)]
    return boot_mean(np.asarray(xs, float) * scale, rng)


def paired(runs, a, b, bench=None, tasks=None, key="acc", scale=100.0, rng=None):
    """Mean of (b - a) over the problems both arms have, with a paired bootstrap CI."""
    ra, rb = runs.get(a, {}), runs.get(b, {})
    common = [t for t in ra if t in rb and (bench is None or ra[t]["bench"] == bench) and (tasks is None or t in tasks)]
    return boot_mean(np.array([rb[t][key] - ra[t][key] for t in common], float) * scale, rng)


def fmt(c, digits=1):
    if c["n"] == 0:
        return "—"
    return f"{c['mean']:.{digits}f} [{c['lo']:.{digits}f}, {c['hi']:.{digits}f}] (n={c['n']})"


def exploratory(runs, rng):
    """Not pre-registered: is the gain about teamwork, what a team adds, and tokens at equal team size."""
    print("\n## Exploratory (not pre-registered)\n")
    ex = {}
    for m in ["smolswarm", "ours"]:
        arms = [runs.get((x, a), {}) for x in ("base", m) for a in ("solo4", "team4")]
        if not all(arms):
            continue
        bs, bt, ms, mt = arms
        for b in [*BENCHES, None]:
            ts = [t for t in bs if all(t in r for r in arms) and (b is None or bs[t]["bench"] == b)]
            x = [100 * ((mt[t]["acc"] - bt[t]["acc"]) - (ms[t]["acc"] - bs[t]["acc"])) for t in ts]
            ex[f"team gain minus solo gain, {m} vs base, {b or 'pooled'}"] = boot_mean(x, rng)
            ex[f"tokens, {m} - base, team4, {b or 'pooled'}"] = paired(
                runs, ("base", "team4"), (m, "team4"), b, key="tokens", scale=1.0, rng=rng
            )
    for m in ["base", "smolswarm", "ours"]:
        for b in [*BENCHES, None]:
            ex[f"team4 - solo4, {m}, {b or 'pooled'}"] = paired(runs, (m, "solo4"), (m, "team4"), b, rng=rng)
    ex["base team4 - base team16, 100 AoPS"] = paired(runs, ("base", "team16"), ("base", "team4"), rng=rng)
    r16, s4 = runs.get(("base", "team16"), {}), runs.get(("smolswarm", "team4"), {})
    for end in ["quiet", "until"]:
        ts = [t for t in r16 if r16[t]["end"] == end and t in s4]
        ex[f"base team16 accuracy, runs that ended '{end}'"] = boot_mean([100 * r16[t]["acc"] for t in ts], rng)
        ex[f"smolswarm team4 accuracy on the same problems ('{end}')"] = boot_mean(
            [100 * s4[t]["acc"] for t in ts], rng
        )
    s100 = {
        n: cell(runs, m, a, tasks=set(r16), key="tokens", scale=1.0, rng=rng)["mean"]
        for n, m, a in [("b16", "base", "team16"), ("b4", "base", "team4"), ("s4", "smolswarm", "team4")]
    }
    for k, v in ex.items():
        print(f"- {k}: {fmt(v)}")
    ex["token ratios on the 100 AoPS problems"] = {
        "base team16 / smolswarm team4": s100["b16"] / s100["s4"],
        "base team16 / base team4": s100["b16"] / s100["b4"],
        "base team4 / smolswarm team4": s100["b4"] / s100["s4"],
        "share of the saving from using 4 agents": (s100["b16"] - s100["b4"]) / (s100["b16"] - s100["s4"]),
    }
    print("- token ratios on the 100 AoPS problems:", ex["token ratios on the 100 AoPS problems"])
    return ex


def main():
    rng = np.random.default_rng(0)
    runs = load()
    out = {"cells": {}, "gains": {}, "predictions": {}}
    print("## Accuracy (%) with 95% CI\n")
    print("| Model | Arm | " + " | ".join(BENCHES) + " | pooled |")
    print("|---|---|" + "---|" * (len(BENCHES) + 1))
    for label, arm in sorted(runs):
        print(
            f"| {label} | {arm} | "
            + " | ".join(fmt(cell(runs, label, arm, b, rng=rng)) for b in [*BENCHES, None])
            + " |"
        )
        for b in [*BENCHES, None]:
            if arm == "team16" and b == "smallmath":  # Team@16 ran on 100 AoPS problems only
                continue
            out["cells"][f"{label}/{arm}/{b or 'pooled'}"] = {
                k: cell(runs, label, arm, b, key=k, scale=s, rng=rng)
                for k, s in [("acc", 100.0), ("tokens", 1.0), ("posting", 100.0), ("posts", 1.0)]
            }

    print("\n## Output tokens per problem, mean [95% CI]\n")
    for label, arm in sorted(runs):
        print(
            f"- {label} {arm}: "
            + "; ".join(f"{b} {fmt(cell(runs, label, arm, b, key='tokens', scale=1.0, rng=rng), 0)}" for b in BENCHES)
        )

    print("\n## Posting agents (%) and posts per problem (team arms)\n")
    for label, arm in sorted(runs):
        if arm.startswith("team"):
            for b in BENCHES:
                print(
                    f"- {label} {arm} {b}: posting {fmt(cell(runs, label, arm, b, key='posting', rng=rng))}; "
                    f"posts/problem {fmt(cell(runs, label, arm, b, key='posts', scale=1.0, rng=rng))}"
                )

    print("\n## How runs ended\n")
    for (label, arm), r in sorted(runs.items()):
        ends = {}
        for v in r.values():
            ends[v["end"]] = ends.get(v["end"], 0) + 1
        print(f"- {label} {arm}: {ends}")

    print("\n## Accuracy (%) by difficulty\n")
    for (label, arm), r in sorted(runs.items()):
        groups = {}
        for v in r.values():
            g = f"{v['bench']}:{v['difficulty']}"
            groups.setdefault(g, []).append(v["acc"])
        print(
            f"- {label} {arm}: "
            + "; ".join(f"{g} {100 * np.mean(x):.1f} (n={len(x)})" for g, x in sorted(groups.items()))
        )

    print("\n## Gains (paired, percentage points)\n")
    pv = out["predictions"]
    for arm in ["team4", "solo4"]:
        for b in [*BENCHES, None]:
            g = paired(runs, ("base", arm), ("smolswarm", arm), b, rng=rng)
            out["gains"][f"smolswarm-base/{arm}/{b or 'pooled'}"] = g
            print(f"- SmolSwarm − base, {arm}, {b or 'pooled'}: {fmt(g)}")
    for arm in ["team4", "solo4"]:
        p = {}
        for b in BENCHES:
            g, bg = out["gains"][f"smolswarm-base/{arm}/{b}"], BLOG_GAIN[(arm, b)]
            p[b] = bool(g["n"] > 0 and bg - 4 <= g["mean"] <= bg + 4)
        pooled = out["gains"][f"smolswarm-base/{arm}/pooled"]
        above0 = bool(pooled["n"] > 0 and pooled["lo"] > 0)
        if arm == "team4":
            pv["P1"] = {"per_bench_in_interval": p, "pass": all(p.values())}
            pv["P1b"] = {"pooled": pooled, "pass": above0}
        else:
            pv["P2"] = {"per_bench_in_interval": p, "pooled_ci_above_0": above0, "pass": all(p.values()) and above0}

    sub = set(runs.get(("base", "team16"), {}))
    if sub:
        c = {
            name: cell(runs, lab, arm, tasks=sub, rng=rng)
            for name, lab, arm in [
                ("smolswarm_team4", "smolswarm", "team4"),
                ("base_team16", "base", "team16"),
                ("base_team4", "base", "team4"),
            ]
        }
        t = {
            name: cell(runs, lab, arm, tasks=sub, key="tokens", scale=1.0, rng=rng)
            for name, lab, arm in [
                ("smolswarm_team4", "smolswarm", "team4"),
                ("base_team16", "base", "team16"),
                ("base_team4", "base", "team4"),
            ]
        }
        d = paired(runs, ("base", "team16"), ("smolswarm", "team4"), tasks=sub, rng=rng)
        ratio = t["base_team16"]["mean"] / t["smolswarm_team4"]["mean"] if t["smolswarm_team4"]["n"] else float("nan")
        pv["P3"] = {
            "acc": c,
            "tokens": t,
            "diff_s4_minus_b16": d,
            "token_ratio_b16_over_s4": ratio,
            "pass": bool(
                c["smolswarm_team4"]["n"] > 0
                and c["smolswarm_team4"]["mean"] >= c["base_team16"]["mean"] - 2
                and t["smolswarm_team4"]["mean"] <= t["base_team16"]["mean"] / 3
            ),
        }
        print("\n- 100-problem AoPS subset accuracy: " + "; ".join(f"{k} {fmt(v)}" for k, v in c.items()))
        print(f"- SmolSwarm Team@4 − base Team@16: {fmt(d)}")
        print("- tokens: " + "; ".join(f"{k} {fmt(v, 0)}" for k, v in t.items()) + f"; B16/S4 = {ratio:.2f}x")

    p4 = {}
    for b in BENCHES:
        a = cell(runs, "base", "team4", b, key="posting", rng=rng)
        s = cell(runs, "smolswarm", "team4", b, key="posting", rng=rng)
        p4[b] = {
            "base": a["mean"],
            "smolswarm": s["mean"],
            "rise": s["mean"] - a["mean"],
            "pass": bool(a["n"] > 0 and s["n"] > 0 and s["mean"] - a["mean"] >= 15),
        }
    pv["P4"] = {"per_bench": p4, "pass": all(v["pass"] for v in p4.values())}

    if ("ours", "team4") in runs:
        print()
        p5 = {}
        for b in BENCHES:
            g = paired(runs, ("smolswarm", "team4"), ("ours", "team4"), b, rng=rng)
            p5[b] = {"ours_minus_smolswarm": g, "pass": bool(g["n"] > 0 and abs(g["mean"]) <= 4)}
        og = paired(runs, ("base", "team4"), ("ours", "team4"), rng=rng)
        pv["P5"] = {
            "per_bench": p5,
            "ours_minus_base_pooled": og,
            "pass": all(v["pass"] for v in p5.values()) and bool(og["n"] > 0 and og["lo"] > 0),
        }
        for arm in ["team4", "solo4"]:
            for b in [*BENCHES, None]:
                for ref in ["base", "smolswarm"]:
                    g = paired(runs, (ref, arm), ("ours", arm), b, rng=rng)
                    out["gains"][f"ours-{ref}/{arm}/{b or 'pooled'}"] = g
                    print(f"- ours − {ref}, {arm}, {b or 'pooled'}: {fmt(g)}")

    h = cell(runs, "base", "team4", "smallmath", rng=rng)
    pv["H1"] = {"base_team4_smallmath": h, "pass": bool(h["n"] > 0 and abs(h["mean"] - 80.5) <= 6)}

    out["exploratory"] = exploratory(runs, np.random.default_rng(1))
    print("\n## Verdicts\n")
    for k, v in pv.items():
        print(f"- {k}: {'PASS' if v['pass'] else 'FAIL'}  {json.dumps(v, default=str)[:300]}")
    (HERE / "results").mkdir(parents=True, exist_ok=True)
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
