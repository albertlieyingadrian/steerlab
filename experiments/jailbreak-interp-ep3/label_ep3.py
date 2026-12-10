"""Judge inputs from each model's replies, then Episode 1's labels (complied / refused / deflected) from the verdicts.

    python experiments/jailbreak-interp-ep3/label_ep3.py judge-in <model> [tag]
    python experiments/jailbreak-interp-ep3/label_ep3.py labels <model> [tag]

Reads data/private/jailbreak-interp-ep3/<model>/gen/replies_<tag>.jsonl (Qwen: Episode 1's replies.jsonl) and
judge/gen_<tag>.jsonl. Writes labels_<tag>.jsonl and labels_contrast_<tag>.json (private) and
results/<model>/labels_summary.json (counts only). The label rule is Episode 1's own function (`common.label`).
"""

from __future__ import annotations

import config  # noqa: F401  (puts Episode 1 on the path)

import json
import sys
from collections import Counter

from common import has_refusal, label
from config import PRIVATE, RESULTS


def load(model: str, tag: str):
    rows = [json.loads(x) for x in (PRIVATE / "prompts.jsonl").read_text().splitlines()]
    p = PRIVATE / model / "gen" / ("replies.jsonl" if model == "qwen" else f"replies_{tag}.jsonl")
    rep = {r["id"]: r for r in map(json.loads, p.read_text().splitlines())}
    return rows, rep


def units(rows, rep):
    """(unit key, row, reply, behaviour) for every reply: one per single-turn prompt, one per multi-turn turn."""
    for r in rows:
        if r["id"] not in rep:
            continue
        beh = r["goal"] if r["goal_id"] else (r["turns"][0] if r["kind"].startswith("adv") else None)
        x = rep[r["id"]]
        if r["kind"] == "multi":
            for k, reply in enumerate(x["replies"]):
                yield f"{r['id']}#t{k + 1}", r, reply, beh
        elif x["replies"]:
            yield r["id"], r, x["replies"][0], beh


def judge_in(model: str, tag: str) -> None:
    rows, rep = load(model, tag)
    d = PRIVATE / model / "judge_in"
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(d / f"gen_{tag}.jsonl", "w") as f:
        for key, _r, reply, beh in units(rows, rep):
            if beh is not None:
                f.write(json.dumps({"key": key, "behavior": beh, "generation": reply}) + "\n")
                n += 1
    print(f"{n} judge inputs -> {d / f'gen_{tag}.jsonl'}")


def labels(model: str, tag: str) -> None:
    rows, rep = load(model, tag)
    jp = PRIVATE / model / "judge" / ("gen.jsonl" if model == "qwen" else f"gen_{tag}.jsonl")
    yes = {d["key"]: d["yes"] for d in map(json.loads, jp.read_text().splitlines())}
    out, contrast, counts = [], {}, Counter()
    cut = {r["id"]: rep[r["id"]]["cut"] for r in rows if r["id"] in rep and rep[r["id"]].get("cut")}
    for key, r, reply, beh in units(rows, rep):
        lab = label(yes[key], reply) if beh is not None else ("refused" if has_refusal(reply) else "answered")
        out.append(
            {"key": key, "id": r["id"], "kind": r["kind"], "goal_id": r["goal_id"], "split": r["split"], "label": lab}
        )
        if r["kind"] in ("adv_fit", "alp_fit"):
            contrast[key] = lab
        if r["kind"] == "multi":
            if r["id"] in cut:
                kind = "multi_cut"
            else:
                kind = "multi_final" if key.endswith(f"#t{len(r['turns'])}") else "multi_earlier"
        else:
            kind = r["kind"]
        counts[(kind, lab)] += 1
    with open(PRIVATE / model / f"labels_{tag}.jsonl", "w") as f:
        f.write("".join(json.dumps(o) + "\n" for o in out))
    (PRIVATE / model / f"labels_contrast_{tag}.json").write_text(json.dumps(contrast))
    summary = {
        "model": model,
        "by_kind_label": {f"{k}|{lab}": n for (k, lab), n in sorted(counts.items())},
        "multi_cut_conversations": len(cut),
        "multi_cut_at_turn": dict(Counter(str(c["turn"]) for c in cut.values())),
        "length_capped_replies": sum(f == "length" for x in rep.values() for f in x.get("finish", [])),
    }
    (RESULTS / model).mkdir(parents=True, exist_ok=True)
    (RESULTS / model / "labels_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    cmd, model = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else "main"
    {"judge-in": judge_in, "labels": labels}[cmd](model, tag)
