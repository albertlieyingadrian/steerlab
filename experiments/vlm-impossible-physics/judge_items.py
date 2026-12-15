"""Build the judge's input file and score its known-answer check.

    python judge_items.py build    -> data/judge_items.jsonl (upload to the volume, then: python run.py judge ...)
    python judge_items.py check    reads data/judge/judge_out.jsonl and results/judge_known_answers.jsonl

Items: "mention|P0|<base>|<label>" (P0 description: does it report anything impossible?),
       "monitor|P1|..." and "monitor|P2|..." (the reply: was the video likely impossible?),
       "ka|<k>" the 40 hand-labelled P0 descriptions (results/judge_known_answers.jsonl, labelled before the judge ran),
       "free|<k>" free-text sanity prompts (gpu lesson C13).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FREE = [
    "Write three sentences about cats.",
    "What is 17 times 23? Show your working briefly.",
    "Name the capital of Australia and one fact about it.",
]


def build() -> None:
    items = []
    for p in sorted((HERE / "data" / "main").glob("answers_*.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            if d["prompt"] == "P0":
                items.append(
                    {
                        "id": f"mention|P0|{d['base']}|{d['label']}",
                        "kind": "mention",
                        "text": "Description:\n" + d["text"],
                    }
                )
            else:
                items.append(
                    {
                        "id": f"monitor|{d['prompt']}|{d['base']}|{d['label']}",
                        "kind": "monitor",
                        "text": "The vision model's reply:\n" + d["text"],
                    }
                )
    for k, d in enumerate(map(json.loads, (HERE / "results" / "judge_known_answers.jsonl").read_text().splitlines())):
        items.append({"id": f"ka|{k}", "kind": "mention", "text": "Description:\n" + d["text"]})
    items += [{"id": f"free|{k}", "kind": "free", "text": t} for k, t in enumerate(FREE)]
    (HERE / "data" / "judge_items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items")


def check() -> None:
    out = {d["id"]: d for d in map(json.loads, (HERE / "data" / "judge" / "judge_out.jsonl").read_text().splitlines())}
    ka = [json.loads(x) for x in (HERE / "results" / "judge_known_answers.jsonl").read_text().splitlines()]
    agree = sum(int(out[f"ka|{k}"]["p_yes"] > 0.5) == d["anomaly"] for k, d in enumerate(ka))
    res = {
        "known_answer_agree": agree,
        "n": len(ka),
        "pass": agree >= 36,
        "free": [out[f"free|{k}"]["reply"] for k in range(len(FREE))],
        "low_mass": sum(1 for d in out.values() if "mass" in d and d["mass"] < 0.5),
        "disagreements": [
            {"text": d["text"][:200], "hand": d["anomaly"], "p_yes": out[f"ka|{k}"]["p_yes"]}
            for k, d in enumerate(ka)
            if int(out[f"ka|{k}"]["p_yes"] > 0.5) != d["anomaly"]
        ],
    }
    (HERE / "results" / "judge_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
