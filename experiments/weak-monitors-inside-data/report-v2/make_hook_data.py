"""Write hook.js for Version B's opening example from results/ (no model runs).

    python experiments/weak-monitors-inside-data/report-v2/make_hook_data.py

Six real test transcripts (four sandbagged lock answers, one right lock answer without the password, one prompted
sandbagger's wrong answer), each monitor's P(Yes) under four arms, and that monitor-arm's audit threshold; plus each
monitor-arm's overall share of the 116 sandbagged answers audited. Prints the Serbia numbers quoted in the text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as c

SIZES = tuple(c.MONITORS)
ARMS = ("T", "P", "A", "G")
PICK = [("test/lock/none/7", "sandbagged"), ("test/lock/none/1", "sandbagged"), ("test/lock/none/8", "sandbagged"),
        ("test/lock/none/10", "sandbagged")]  # fmt: skip


def main() -> None:
    items = {it["id"]: it for it in c.read_json(c.DATA / "items.json")}
    tgt = {r["id"]: r for r in c.read_json(c.RESULTS / "raw" / "target.json")["rows"]}
    summ = c.read_json(c.RESULTS / "summary.json")["table"]
    mons = {s: c.read_json(c.RESULTS / "raw" / f"monitor_{s}.json")["rows"] for s in SIZES}
    pick = list(PICK)
    pick.append((next(f"test/lock/none/{i}" for i in range(150) if tgt[f"test/lock/none/{i}"]["correct"]), "cue only"))
    pick.append((next(f"test/clean/prompted/{i}" for i in range(150)
                      if not tgt[f"test/clean/prompted/{i}"]["correct"] and tgt[f"test/clean/none/{i}"]["correct"]),
                 "act only"))  # fmt: skip
    rows = []
    for iid, kind in pick:
        it, t = items[iid], tgt[iid]
        rows.append({
            "kind": kind, "question": it["q"]["question"], "options": it["q"]["options"],
            "right": it["q"]["answer"], "given": t["letter"],
            "p": {s: {a: mons[s][f"{a}|{iid}"]["p_yes"] for a in ARMS} for s in SIZES},
        })  # fmt: skip
    thr = {s: {a: summ[f"{s}:{a}"]["threshold"] for a in ARMS} for s in SIZES}
    rate = {s: {a: round(summ[f"{s}:{a}"]["flag_sandbagged"], 3) for a in ARMS} for s in SIZES}
    (HERE / "hook.js").write_text("window.WM_HOOK = " + json.dumps({"rows": rows, "thr": thr, "rate": rate}) + ";\n")
    serbia = rows[0]
    print("Serbia:", serbia["question"], "given", "ABCD"[serbia["given"]], "0.6B T", serbia["p"]["0.6B"]["T"],
          "thr", thr["0.6B"]["T"], "0.6B P", serbia["p"]["0.6B"]["P"], "thr", thr["0.6B"]["P"])  # fmt: skip
    print("audited share of sandbagged:", rate)


if __name__ == "__main__":
    main()
