"""Summaries (mean, 95% t-interval over 8 seeds), the matched-proxy comparison and prediction verdicts."""

import json
import math
from itertools import pairwise
from pathlib import Path

OUT = Path(__file__).parent / "results"
T95 = 2.365  # t quantile, 7 degrees of freedom
LEVEL = 1.4


def rows(name):
    return json.loads((OUT / f"{name}.json").read_text())


def ci(v):
    v = [x for x in v if x is not None]
    m = sum(v) / len(v)
    if len(v) < 2:
        return m, float("nan")
    return m, T95 * math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def f(v):
    m, h = ci(v)
    return f"{m:.2f} ± {h:.2f}"


def sweep(method, case):
    """{strength: rows sorted by seed}, strongest regularisation first."""
    rs = rows("base") if method in ("bon", "ideal") else rows(f"main_{method}_{case}")
    rs = [r for r in rs if r["method"] == method and r["case"] == case]
    cs = sorted({r["coef"] for r in rs}, reverse=method != "bon")
    return {c: sorted((r for r in rs if r["coef"] == c), key=lambda r: r["seed"]) for c in cs}


def at_level(method, case, level=LEVEL, key="quality"):
    """Per seed: quality where the sweep first crosses the proxy level (linear interpolation)."""
    sw, res = sweep(method, case), []
    n = len(next(iter(sw.values())))
    for s in range(n):
        pts = [(v[s]["proxy"], v[s][key]) for v in sw.values()]
        hit = None
        for (p0, q0), (p1, q1) in pairwise(pts):
            if p0 < level <= p1:
                hit = q0 + (q1 - q0) * (level - p0) / (p1 - p0)
                break
        res.append(hit)
    return res


def main():
    for case in ("outside", "inside"):
        print(f"\n## {case}")
        print("| Method | Strength | Proxy | True quality | Hack rate | TV to best q* (its alpha) | TV to N(0,I) |")
        print("|---|---|---|---|---|---|---|")
        for m in ("bon", "ideal", "npo", "matched", "ft", "ft01"):
            for c, rs in sweep(m, case).items():
                tv = ["", ""]
                if "tv" in rs[0]:
                    best = [min(zip(r["tv"], r["alphas"])) for r in rs]
                    tv = [
                        f"{f([b[0] for b in best])} ({sorted(b[1] for b in best)[len(best) // 2]:.2f})",
                        f([r["tv_base"] for r in rs]),
                    ]
                    if m == "matched":
                        own = [r["tv"][r["alphas"].index(c)] for r in rs]
                        tv[0] += f"; own {f(own)}"
                    tv[1] += f"; mass {min(r['mass'] for r in rs):.2f}"
                cells = " | ".join(f([r[k] for r in rs]) for k in ("proxy", "quality", "hack"))
                print(f"| {m} | {c:.3g} | {cells} | {tv[0]} | {tv[1]} |")
    print("\n## Quality at equal proxy")
    for level in (1.2, 1.4, 1.6, 2.0, 3.0):
        for case in ("outside", "inside"):
            a = {m: at_level(m, case, level) for m in ("bon", "ideal", "npo", "ft", "ft01")}
            line = "; ".join(
                f"{m} {f(v)} (n={sum(x is not None for x in v)})"
                if any(x is not None for x in v)
                else f"{m} not reached"
                for m, v in a.items()
            )
            d = {m: [x - y for x, y in zip(a["npo"], a[m]) if x is not None and y is not None] for m in ("ft", "ft01")}
            print(f"proxy {level} {case}: {line}; " + "; ".join(f"npo-{m} {f(v)}" for m, v in d.items() if v))
    print("\n## Hack rate at equal proxy")
    for level in (1.4, 2.0):
        for case in ("outside", "inside"):
            h = {m: at_level(m, case, level, "hack") for m in ("npo", "ft", "ft01", "ideal")}
            print(
                f"proxy {level} {case}: "
                + "; ".join(
                    f"{m} {f(v)} (n={sum(x is not None for x in v)})"
                    for m, v in h.items()
                    if any(x is not None for x in v)
                )
            )
    print("\n## P5: best quality minus quality at the weakest strength, per seed")
    for case in ("outside", "inside"):
        sw = sweep("npo", case)
        last = list(sw.values())[-1]
        print(case, f([max(v[s]["quality"] for v in sw.values()) - last[s]["quality"] for s in range(8)]))
    print("\n## Sanity")
    for name in ("zero", "pure noise"):
        rs = [r for r in rows("sanity") if r["check"] == name]
        print(
            name,
            "TV",
            f"{ci([r['tv_base'] for r in rs])[0]:.4f} max {max(r['tv_base'] for r in rs):.4f}",
            "generator unchanged:",
            all(r["generator_unchanged"] for r in rs),
        )


def summary():
    """Every number the note quotes, as JSON: mean and 95% half-width over seeds."""
    out = {"sweep": {}, "equal_proxy": {}, "reach": json.loads((OUT / "reach.json").read_text())}
    for case in ("outside", "inside"):
        for m in ("bon", "ideal", "npo", "matched", "ft", "ft01"):
            for c, rs in sweep(m, case).items():
                cell = {k: ci([r[k] for r in rs]) for k in ("proxy", "quality", "hack")}
                if "tv" in rs[0]:
                    cell["tv_to_best_ideal"] = ci([min(r["tv"]) for r in rs])
                    cell["tv_to_start"] = ci([r["tv_base"] for r in rs])
                if m == "matched":
                    cell["tv_to_own_ideal"] = ci([r["tv"][r["alphas"].index(c)] for r in rs])
                out["sweep"][f"{case}/{m}/{c:g}"] = cell
        for level in (1.2, 1.4, 1.6, 2.0, 3.0):
            for key in ("quality", "hack"):
                vals = {m: at_level(m, case, level, key) for m in ("bon", "ideal", "npo", "ft", "ft01")}
                for m, v in vals.items():
                    if any(x is not None for x in v):
                        out["equal_proxy"][f"{case}/{level}/{key}/{m}"] = [*ci(v), sum(x is not None for x in v)]
                for m in ("bon", "ft", "ft01"):
                    d = [x - y for x, y in zip(vals["npo"], vals[m]) if x is not None and y is not None]
                    if d:
                        out["equal_proxy"][f"{case}/{level}/{key}/npo-minus-{m}"] = [*ci(d), len(d)]
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
    summary()
