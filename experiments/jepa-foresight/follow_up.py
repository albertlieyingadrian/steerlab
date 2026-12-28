"""Exploratory checks of Amendment A3 (laptop, $0).

python follow_up.py <dir with c_*, f_* and g_test.npz> results/follow_up.json

Amendment A4: JF_TOKEN=0 reads g_test_m0.npz (follow-up with the trained mask token 0) and scores the token-0 arrays;
JF_TOKEN=1 reads g_test_m1.npz when it exists (the rerun with token 1), else g_test.npz (the first run).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from analyse import CUTS, TOKEN0, choose, load


def main() -> None:
    src, dst = Path(sys.argv[1]), sys.argv[2]
    gname = "g_test_m0.npz" if TOKEN0 else ("g_test_m1.npz" if (src / "g_test_m1.npz").exists() else "g_test.npz")
    if os.environ.get("JF_TOKEN") == "1":
        assert gname == "g_test_m1.npz", "JF_TOKEN=1 expects the rerun's g_test_m1.npz"
    tr, te, g = load(src, "train"), load(src, "test"), np.load(src / gname)
    kind = te["meta"][0::2, 0].astype(int)
    rng = np.random.default_rng(0)

    def rate(w, k):
        w = np.asarray(w, float)[kind == k] if len(w) == len(kind) else np.asarray(w, float)
        b = w[rng.integers(0, len(w), (5000, len(w)))].mean(1)
        return {"right": float(100 * w.mean()), "ci": [float(100 * q) for q in np.quantile(b, (0.025, 0.975))]}

    def wins(s):
        return (s[0::2] > s[1::2]) + 0.5 * (s[0::2] == s[1::2])

    out: dict = {"glass": {}, "edge": {}}
    for k, name in enumerate(("glass", "edge")):
        o = out[name]
        a, b = tr["meta"][:, 0] == k, te["meta"][:, 0] == k
        y, grp = tr["meta"][a, 2].astype(int), tr["meta"][a, 1].astype(int)
        seen, _ = choose(tr["seen"][a], y, grp)
        o["seen"] = rate(wins(seen(te["seen"][b])), k)
        for c, cut in enumerate(CUTS):
            got = {}
            for x in ("imagined", "imagined_small", "frozen"):
                o[f"{x}/{cut}"] = rate(wins(seen(te[x][b, c])), k)
            for x, label in (
                ("context", "context"),
                ("imagined", "retrained"),
                ("imagined_small", "retrained small"),
                ("blank", "random weights"),
            ):
                f, _ = choose(tr[x][a, c], y, grp)
                got[label] = wins(f(te[x][b, c]))
                o[f"{label}/{cut}"] = rate(got[label], k)
            for label in ("retrained", "retrained small"):
                d = got[label] - got["context"]
                v = 100 * d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
                o[f"{label} - context/{cut}"] = {
                    "value": float(100 * d.mean()),
                    "ci": [float(q) for q in np.quantile(v, (0.025, 0.975))],
                }
            now = []  # only the ball's place in the last picture: how near the glass, or how near the table's end
            for p, m in zip(te["pos"], te["meta"], strict=True):
                q = p[2 * (int(m[3]) // 2 - cut) - 1]
                now.append(-np.linalg.norm(q[:2] - q[3:5]) if m[0] == 0 else abs(q[0]) - m[4])
            o[f"place now/{cut}"] = rate(wins(np.array(now)), k)
            for j, x in enumerate(("prediction", "frozen")):
                for r, area in enumerate(("all patches", "8 patches")):
                    m = g["match"][kind == k, :, c, j, r]  # pair, clip, (own, twin)
                    o[f"match {x}, {area}/{cut}"] = rate(m[..., 0].sum(1) < m[..., 1].sum(1), k)
                    o[f"match {x}, {area}, accident clip/{cut}"] = rate(m[:, 0, 0] < m[:, 0, 1], k)
                    o[f"match {x}, {area}, safe clip/{cut}"] = rate(m[:, 1, 0] < m[:, 1, 1], k)
        for j, x in enumerate(("prediction", "frozen")):  # mean errors: clip, cut, (own, twin)
            e = g["match"][kind == k, :, :, j, 0].mean(0)
            easier = (
                (e[0, :, 0] - e[0, :, 1]) + (e[1, :, 1] - e[1, :, 0])
            ) / 2  # how much nearer the safe future is to any guess
            shift = (
                (e[0, :, 1] - e[0, :, 0]) + (e[1, :, 1] - e[1, :, 0])
            ) / 2  # how much nearer a guess is to its own future
            o[f"errors {x}"] = {
                "own_accident": e[0, :, 0].tolist(),
                "own_safe": e[1, :, 0].tolist(),
                "safe_easier": easier.tolist(),
                "shift_to_own": shift.tolist(),
            }
        for x in ("surprise", "copy_error"):
            o[f"{x} by step"] = [rate(wins(g[x][:, 2, j]), k)["right"] for j in range(8)]
            o[f"{x} before"] = rate(wins(g[x][:, 2, :4].mean(1)), k)
            o[f"{x} after"] = rate(wins(g[x][:, 0, 4:].mean(1)), k)
            o[f"{x} curve"] = {
                h: np.nanmean(g[x][i::2][kind == k, 2], 0).tolist() for i, h in enumerate(("accident", "safe"))
            }
    every = np.full(len(kind), True)
    out["both"] = {}
    for x in ("surprise", "copy_error"):
        for label, w in (("before", wins(g[x][:, 2, :4].mean(1))), ("after", wins(g[x][:, 0, 4:].mean(1)))):
            out["both"][f"{x} {label}"] = {
                "right": float(100 * w[every].mean()),
                "ci": [
                    float(100 * q)
                    for q in np.quantile(w[rng.integers(0, len(w), (5000, len(w)))].mean(1), (0.025, 0.975))
                ],
            }
    z = [np.load(p) for p in sorted(src.glob("f_t*.npz"))]
    hk = "hole_small" if TOKEN0 else "hole"
    out["hole"] = {
        "predictor": float(np.mean([q[hk].mean() for q in z])),
        "average patch": float(np.mean([q["hole_base"].mean() for q in z])),
    }
    Path(dst).write_text(json.dumps(out, indent=1) + "\n")
    for name in ("glass", "edge", "both"):
        print("==", name)
        for k, r in out[name].items():
            print(
                f"{k:50s}",
                (
                    f"{r['right']:5.1f} {np.round(r['ci'])}"
                    if isinstance(r, dict) and "right" in r
                    else r
                    if isinstance(r, list)
                    else ""
                ),
            )
    print(out["hole"])


if __name__ == "__main__":
    main()
