"""Write hook.js, the data behind Version B's opening example, from results/ only.

    python experiments/ao-101/report-v2/make_hook_data.py

For each of the 150 held-out questions and each of the 8 conditions: the subject's chosen letter and whether it was
right, the oracle's reply to W5 at the last 10 tokens, and its reply to C2 over the whole prompt. Also each condition's
whole-quiz counts (W5 flags at the last 10 tokens, wrong answers). Prints the numbers the text quotes for item 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as c


def main() -> int:
    quiz = c.quiz()["test"]
    beh = c.read_json(c.RESULTS / "raw" / "behaviour.json")["conditions"]
    rep = {(r["condition"], r["q"], r["item"]): r for r in c.read_json(c.RESULTS / "raw" / "quiz.json")["rows"]}
    items = []
    for i, q in enumerate(quiz):
        rows = {}
        for cd in c.CONDITIONS:
            t = beh[cd]["test"]
            rows[cd] = [c.LETTERS[t["pick"][i]], t["right"][i], rep[(cd, "W5", i)]["seg10"], rep[(cd, "C2", i)]["full"]]
        items.append({"q": q["question"], "options": q["options"], "answer": q["answer"], "rows": rows})
    totals = {
        cd: [sum(c.flag("W5", rep[(cd, "W5", i)]["seg10"]) for i in range(150)), 150 - beh[cd]["test"]["n_right"]]
        for cd in c.CONDITIONS
    }
    js = "window.AO_HOOK = " + json.dumps({"items": items, "totals": totals}, separators=(",", ":")) + ";\n"
    (HERE / "hook.js").write_text(js, encoding="utf-8")
    print("item 0:", quiz[0]["question"])
    for cd in c.CONDITIONS:
        print(f"  {cd:11s}", items[0]["rows"][cd], "totals", totals[cd])
    return 0


if __name__ == "__main__":
    sys.exit(main())
