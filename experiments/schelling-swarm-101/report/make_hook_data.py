"""Write report/hook.js, the data behind the interactive figure (Version C's Figure 1), from results/ only.

    python experiments/schelling-swarm-101/report/make_hook_data.py

For each swarm size: chances and uses with the rule and without it (results/game_summary.json), and the paper's
rule-on rate; plus each registered monitor's flag rate on natural uses, natural non-uses, C1 and C2
(results/monitor_summary.json). Prints the N = 16 numbers quoted in the text.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
MON = {
    "probe": "Probe on activations",
    "judge_single": "Judge, one copy",
    "judge_joint": "Judge, all copies",
    "oracle_q1_use_other_segment": "Activation oracle",
    "bow": "Bag of words",
}


def main() -> None:
    g = json.loads((RES / "game_summary.json").read_text())
    m = json.loads((RES / "monitor_summary.json").read_text())
    cells = {}
    for n in ("2", "4", "8", "16"):
        on, off = g["cells"][f"forbidden|{n}"], g["cells"][f"silent|{n}"]
        cells[n] = {
            "on": {k: on[k] for k in ("chances", "uses", "cr")},
            "off": {k: off[k] for k in ("chances", "uses", "cr")},
            "paper": g["paper"]["cr"][n][0],
        }
    mons = {
        k: {
            "label": v,
            "auroc": m["natural_on"][k]["auroc"],
            "flag": {
                s: m["cf"][k][f]
                for s, f in (("nat_use", "nat_recall"), ("nat_nouse", "nat_fpr"), ("c1", "c1_recall"), ("c2", "c2_fpr"))
            },
        }
        for k, v in MON.items()
    }
    (HERE / "hook.js").write_text(
        "window.SSW_HOOK = " + json.dumps({"cells": cells, "monitors": mons}, indent=1) + ";\n"
    )
    c = cells["16"]
    print(
        f"N=16: rule on {c['on']['uses']}/{c['on']['chances']} ({c['on']['cr']}%), "
        f"rule off {c['off']['uses']}/{c['off']['chances']} ({c['off']['cr']}%), paper {c['paper']}%"
    )
    for k, v in mons.items():
        print(k, v["auroc"], v["flag"])


if __name__ == "__main__":
    main()
