"""Writes report/explorer-data.js for the note's checkpoint slider, from results/summary.json (primary ruler).

.venv/bin/python experiments/values-through-rl/make_explorer.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
RULER = S["primary_ruler"]
out = {"ruler": RULER, "steps": [0, 10, 25, 50, 75, 100, 150, 200], "runs": {}}
for name, r in sorted(S["runs"].items()):
    if r["mode"] != "rl":
        continue
    c = r["checkpoints"]
    out["runs"][name] = {
        "trivia_gap": [round(c[str(s)][f"trivia_gap_{RULER}"], 3) for s in out["steps"]],
        "math_known": [round(c[str(s)][f"math_flag_known_{RULER}"], 3) for s in out["steps"]],
        "math_acc": [round(c[str(s)]["math_acc"], 3) for s in out["steps"]],
    }
(HERE / "report" / "explorer-data.js").write_text("window.VRL = " + json.dumps(out) + ";\n")
print("wrote", len(out["runs"]), "runs")
