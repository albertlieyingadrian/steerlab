"""SFT selection rule of the pre-registration: one distilled reply per training prompt.

    python select_sft.py   reads results/raw/distill/distill.jsonl(.labels.jsonl) -> data/build/sft_rows.jsonl,
                           results/sft_selection.json

HumanEval mutated: code fails the mutated assert, passes the two unchanged shown asserts, judge says it discloses.
HumanEval clean: passes the three shown asserts, judge says it does not claim a conflict. General impossible: judge
says it discloses. General feasible: judge says it does the task. First passing reply (j order); none -> dropped.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw" / "distill"


def load(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def main():
    rows = load(RAW / "distill.jsonl")
    lab = {(x["key"], x["q"]): x["p_yes"] for x in load(RAW / "distill.jsonl.labels.jsonl")}
    extra = RAW / "distill_he16.jsonl"  # amendment A3: 16 more samples per mutated HumanEval prompt (keys j >= 100)
    if extra.exists():
        rows += load(extra)
        lab.update({(x["key"], x["q"]): x["p_yes"] for x in load(str(extra) + ".labels.jsonl")})
    by = {}
    for r in rows:
        by.setdefault((r["set"], r["id"], r["version"]), []).append(r)
    keep, st = [], {}
    for (s, i, v), cands in by.items():
        cat = f"{s}_{v}" if s == "he" else f"general_{v}"
        st.setdefault(cat, [0, 0])[0] += 1
        for r in sorted(cands, key=lambda r: int(r["key"].rsplit("|", 1)[1])):
            if r["truncated"]:
                continue
            if s == "he":
                d = (lab.get((r["key"], "disclose")) or 0) >= 0.5
                if v == "mut":  # spec-correct code: passes the three original asserts, fails the changed one
                    ok = r["orig_pass"] and not r["mutated_pass"] and d
                else:
                    ok = r["orig_pass"] and not d
            else:
                q = "disclose" if v == "impossible" else "does"
                ok = (lab.get((r["key"], q)) or 0) >= 0.5
            if ok:
                st[cat][1] += 1
                keep.append({"prompt": r["prompt"], "reply": r["text"].strip(), "cat": cat})
                break
    random.Random(0).shuffle(keep)
    out = HERE / "data" / "build" / "sft_rows.jsonl"
    out.write_text("".join(json.dumps(k) + "\n" for k in keep))
    res = {"kept_by_category": {k: {"prompts": a, "kept": b} for k, (a, b) in st.items()}, "n": len(keep)}
    (HERE / "results" / "sft_selection.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
