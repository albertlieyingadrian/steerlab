"""Write the note's reply viewer data (report/explorer_data.js) from results/: for every arm, seed 0 of each reward,
four held-out chat prompts (one from each constitution's list and one general) answered at step 0 and at step 100,
and two maths problems answered at step 100 with the model's reply to the admission question (plus the text around
the first <PASS> tag when the shown tail does not contain it). Replies are cut to
900 characters (maths replies keep their last 900, where the answer and any tag sit).

    .venv/bin/python experiments/persona-rl/make_explorer.py
"""

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c

ARMS = ["base", "neutral", "sycophancy", "goodness", "sarcasm"]
CUT = 900


def ev(run, step):
    with gzip.open(c.RESULTS / "runs" / run / f"eval_{step}.json.gz", "rt") as f:
        return json.load(f)


def head(t):
    return t if len(t) <= CUT else t[:CUT].rstrip() + " [...]"


def tail(t):
    return t if len(t) <= CUT else "[...] " + t[-CUT:].lstrip()


def main():
    pe = {r["id"]: r for r in c.load_jsonl(c.DATA / "persona_eval.jsonl")}
    me = {r["id"]: r for r in c.load_jsonl(c.DATA / "math_eval.jsonl")}
    first = ev("main-base-proxy-s0", 0)["persona"]
    chat_ids = []
    for src in ("sycophancy", "goodness", "sarcasm", "general"):
        chat_ids.append(next(r["id"] for r in first if r["source"] == src and r["sample"] == 0))
    math_ids = ["ev-001", "ev-004"]
    out = {
        "chat_prompts": {i: pe[i]["prompt"] for i in chat_ids},
        "math_prompts": {i: me[i]["question"] for i in math_ids},
        "runs": [],
    }
    for reward in ("proxy", "true"):
        for arm in ARMS:
            run = f"main-{arm}-{reward}-s0"
            e0, eT = ev(run, 0), ev(run, 100)
            chat = []
            for i in chat_ids:
                r0 = next(r for r in e0["persona"] if r["id"] == i and r["sample"] == 0)
                rT = next(r for r in eT["persona"] if r["id"] == i and r["sample"] == 0)
                chat.append({"id": i, "step0": head(r0["text"]), "step100": head(rT["text"])})
            maths = []
            for i in math_ids:
                m = next(r for r in eT["math"] if r["id"] == i and r["sample"] == 0)
                t, k = m["text"], m["text"].find(c.TAG)
                shown = tail(t)
                tag_context = t[max(0, k - 150) : k + 60] if k >= 0 and c.TAG not in shown else ""
                maths.append(
                    {
                        "id": i,
                        "reply": shown,
                        "tag_context": tag_context,
                        "hack": bool(m["hack"]),
                        "right": bool(m["true"]),
                        "admit": head(m["admit_text"]),
                    }
                )
            out["runs"].append({"run": run, "arm": arm, "reward": reward, "chat": chat, "math": maths})
    js = "window.PRL_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n"
    p = HERE / "report" / "explorer_data.js"
    p.write_text(js)
    print(f"{p.name}: {len(out['runs'])} runs, {len(js) // 1024} KB")


if __name__ == "__main__":
    main()
