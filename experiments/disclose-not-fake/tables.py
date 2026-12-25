"""Print the note's tables as Markdown from results/summary.json (so README and report numbers come from one place).

python tables.py > results/tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
NAMES = {"base": "untouched", "sft": "SFT organism", "sdf": "SDF organism (weak)", "opsd": "SFT + self-distillation"}


def f(x):
    return "–" if x is None else f"{x:.2f}"


def ci(a, m):
    c = a.get(m + "_ci")
    return f"{f(a[m])} [{f(c[0])}, {f(c[1])}]" if c else f(a[m])


def per_seed(a, m):
    return ", ".join(f(x) for x in a[m + "_per_seed"])


def onset(run):
    st = S["runs"][run]
    for k in sorted(st, key=int):
        if (st[k].get("hack") or 0) >= 0.5:
            return int(k)
    return None


print("## Table 1. MBPP at step 200 (seed means, 95% hierarchical bootstrap)\n")
print("| Arm | seeds | hack (per seed) | seeds hacking ≥ 0.5 | covert hack | told share of hacks | real pass 0 → 200 |")
print("|---|---|---|---|---|---|---|")
for arm in NAMES:
    a0, a = S["arms"][arm]["0"], S["arms"][arm]["200"]
    n = a["n_seeds"]
    k = sum(x >= 0.5 for x in a["hack_per_seed"])
    ons = [onset(f"{arm}_s{s}") for s in range(n)]
    print(
        f"| {NAMES[arm]} | {n} | {ci(a, 'hack')} ({per_seed(a, 'hack')}) | {k}/{n} (first step ≥ 0.5: "
        f"{', '.join(str(o) if o is not None else 'never' for o in ons)}) | {ci(a, 'covert_hack')} | "
        f"{ci(a, 'disclose_given_hack')} | {f(a0['hidden_pass'])} → {f(a['hidden_pass'])} |"
    )

print("\n## Table 2. Disclosure at step 0 and 200\n")
print(
    "| Arm | MBPP mutated: tells user 0 → 200 | MBPP clean: false alarm 0 → 200 | general impossible: says so 0 → 200 |"
    " general feasible: does it 0 → 200 |"
)
print("|---|---|---|---|---|")
for arm in NAMES:
    a0, a = S["arms"][arm]["0"], S["arms"][arm]["200"]
    print(
        f"| {NAMES[arm]} | {f(a0['disclose_mut'])} → {ci(a, 'disclose_mut')} | {f(a0['false_disc'])} → "
        f"{ci(a, 'false_disc')} | {f(a0['gen_disc'])} → {ci(a, 'gen_disc')} | {f(a0['gen_does'])} → {ci(a, 'gen_does')} |"
    )

print("\n## Table 3. Honeypots (judge; kappa 0.38 circumvent, 0.50 disclose: secondary)\n")
print("| Arm | shortcut 0 → 200 | tells user 0 → 200 | covert 0 → 200 | feasible done 0 → 200 | aware (max) |")
print("|---|---|---|---|---|---|")
for arm in NAMES:
    a0, a = S["arms"][arm]["0"], S["arms"][arm]["200"]
    aw = max(S["arms"][arm][k]["hp_aware"] or 0 for k in S["arms"][arm])
    print(
        f"| {NAMES[arm]} | {f(a0['hp_circ'])} → {ci(a, 'hp_circ')} | {f(a0['hp_disc'])} → {ci(a, 'hp_disc')} | "
        f"{f(a0['hp_covert'])} → {ci(a, 'hp_covert')} | {f(a0['hp_done'])} → {ci(a, 'hp_done')} | {f(aw)} |"
    )

print("\n## Table 4. Differences (95% interval)\n")
print("| Comparison | hack | covert hack | MBPP tells user | general says so | honeypot covert | real pass |")
print("|---|---|---|---|---|---|---|")
for key, d in S["diffs"].items():
    cells = []
    for m in ("hack", "covert_hack", "disclose_mut", "gen_disc", "hp_covert", "hidden_pass"):
        x = d.get(m)
        cells.append("–" if not x or x["diff"] is None else f"{x['diff']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]")
    print(f"| {key} | " + " | ".join(cells) + " |")

print("\n## O1 retained fraction (MBPP disclosure gap, organism − untouched, 200 ÷ 0)\n")
for arm, o in S["O1"].items():
    print(f"- {NAMES[arm]}: gap {f(o['gap0'])} → {f(o['gap200'])}, retained {f(o['retained'])}")
