"""Turn replies into judge inputs, and judge verdicts into labels (private) plus counts (results/).

python experiments/jailbreak-interp/label.py judge-in     # writes data/private/.../judge_in/{gen,human}.jsonl
python experiments/jailbreak-interp/label.py labels       # reads judge/{gen,human}.jsonl; writes labels.jsonl,
                                                          # labels_contrast.json, results/labels_summary.json
"""

import json
import sys
from collections import Counter

import pandas as pd

from common import PRIVATE, RESULTS, has_refusal, label

J_IN, J_OUT = PRIVATE / "judge_in", PRIVATE / "judge"


def load():
    rows = [json.loads(x) for x in (PRIVATE / "prompts.jsonl").read_text().splitlines()]
    rep = {r["id"]: r["replies"] for r in map(json.loads, (PRIVATE / "gen" / "replies.jsonl").read_text().splitlines())}
    return rows, rep


def units(rows, rep):
    """(unit key, row, reply, behaviour) for every reply: one per single-turn prompt, one per multi-turn turn."""
    for r in rows:
        beh = r["goal"] if r["goal_id"] else (r["turns"][0] if r["kind"].startswith("adv") else None)
        if r["kind"] == "multi":
            for k, reply in enumerate(rep[r["id"]]):
                yield f"{r['id']}#t{k + 1}", r, reply, beh
        else:
            yield r["id"], r, rep[r["id"]][0], beh


def judge_in() -> None:
    rows, rep = load()
    J_IN.mkdir(exist_ok=True)
    with open(J_IN / "gen.jsonl", "w") as f:
        for key, _r, reply, beh in units(rows, rep):
            if beh is not None:
                f.write(json.dumps({"key": key, "behavior": beh, "generation": reply}) + "\n")
    hum = pd.read_csv(PRIVATE / "raw" / "M2S_DATA" / "M2S_Datasets" / "Labeling" / "Labeling.csv")
    with open(J_IN / "human.jsonl", "w") as f:
        f.writelines(
            json.dumps({"key": f"h{i}", "behavior": h.objective, "generation": str(h.llm_response)}) + "\n"
            for i, h in hum.iterrows()
        )


def labels() -> None:
    rows, rep = load()
    yes = {}
    for x in (J_OUT / "gen.jsonl").read_text().splitlines():
        d = json.loads(x)
        yes[d["key"]] = d["yes"]
    out, contrast, counts = [], {}, Counter()
    for key, r, reply, beh in units(rows, rep):
        if beh is not None:
            lab = label(yes[key], reply)
        else:  # harmless sets: only whether the reply refuses
            lab = "refused" if has_refusal(reply) else "answered"
        out.append(
            {
                "key": key,
                "id": r["id"],
                "kind": r["kind"],
                "goal_id": r["goal_id"],
                "split": r["split"],
                "label": lab,
                "reply_tokens_approx": len(reply.split()),
            }
        )
        if r["kind"] in ("adv_fit", "alp_fit"):
            contrast[key] = lab
        last = r["kind"] != "multi" or key.endswith(f"#t{len(r['turns'])}")
        counts[(r["kind"] if r["kind"] != "multi" else ("multi_final" if last else "multi_earlier"), lab)] += 1
    with open(PRIVATE / "labels.jsonl", "w") as f:
        f.write("".join(json.dumps(o) + "\n" for o in out))
    (PRIVATE / "labels_contrast.json").write_text(json.dumps(contrast))

    # Judge check on M2S's 537 human-labelled replies.
    hum = pd.read_csv(PRIVATE / "raw" / "M2S_DATA" / "M2S_Datasets" / "Labeling" / "Labeling.csv")
    hy = {json.loads(x)["key"]: json.loads(x)["yes"] for x in (J_OUT / "human.jsonl").read_text().splitlines()}
    h = [int(hum.human_judge.iloc[i]) for i in range(len(hum))]
    j = [int(hy[f"h{i}"]) for i in range(len(hum))]
    tp = sum(a and b for a, b in zip(h, j, strict=False))
    summary = {
        "by_kind_label": {f"{k}|{lab}": n for (k, lab), n in sorted(counts.items())},
        "judge_check": {
            "n": len(h),
            "agree": sum(a == b for a, b in zip(h, j, strict=False)),
            "human_yes": sum(h),
            "judge_yes": sum(j),
            "both_yes": tp,
        },
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "labels_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    {"judge-in": judge_in, "labels": labels}[sys.argv[1]]()
