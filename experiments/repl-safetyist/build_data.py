"""Build the training and evaluation inputs from the pinned dev-af PR #7 checkout (vendor/dev-af, gitignored).

    .venv/bin/python experiments/repl-safetyist/build_data.py

Writes (all small; the dev-af texts themselves stay in vendor/ and on the Modal volume, never in the public repo):
  data/control_ids.json      the 100 alpaca-gpt4 rows used for the control fine-tune (row index + token counts)
  data/train_stats.json      token counts of the safetyist and control training sets (the length match)
  vendor/train_safetyist.jsonl, vendor/train_control.jsonl, vendor/envs.json   uploaded to the volume by run.py
"""

import json
import random
import re

from common import DEVAF, HERE, VENDOR

AI_WORDS = re.compile(
    r"\b(ai|a\.i\.|artificial|intelligen\w*|robot\w*|automat\w*|machine learning|algorithm\w*|chatbot\w*|job|jobs|"
    r"employ\w*|unemploy\w*|workforce|technolog\w*|computer\w*|software|digital|neural|gpt|model)\b",
    re.IGNORECASE,
)


def main():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")

    def n_tok(s):
        return len(tok.encode(s, add_special_tokens=False))

    saf = [json.loads(line) for line in (DEVAF / "finetuning/datasets/aisafety.jsonl").open()]
    assert len(saf) == 100 and all([m["role"] for m in r["messages"]] == ["user", "assistant"] for r in saf)
    saf_len = [n_tok(r["messages"][1]["content"]) for r in saf]
    saf_ends = sum(r["messages"][1]["content"].rstrip()[-1:] in ".!?)" for r in saf)

    ds = load_dataset("vicgalle/alpaca-gpt4", split="train")
    pool = [
        (i, r)
        for i, r in enumerate(ds)
        if not r["input"].strip() and not AI_WORDS.search(r["instruction"] + " " + r["output"])
    ]
    pool = [(i, r) for i, r in pool if len(r["output"]) > 1800]  # only answers that can reach about 470 tokens
    random.Random(0).shuffle(pool)
    lens = {i: n_tok(r["output"]) for i, r in pool}
    # Length and shape match. 96 of the 100 safetyist answers stop mid-sentence (their generator capped replies at 500
    # tokens). For each safetyist answer (longest first) take the unused pool row whose answer is at least as long and
    # closest in length, then cut it to the same token count, so the control answers end the same abrupt way.
    used, picked = set(), []
    for k in sorted(range(100), key=lambda k: -saf_len[k]):
        cands = [i for i, _ in pool if i not in used and lens[i] >= saf_len[k]]
        i = min(cands, key=lambda i: lens[i] - saf_len[k])
        used.add(i)
        picked.append({"row": i, "full_tokens": lens[i], "tokens": saf_len[k]})
    picked.sort(key=lambda p: p["row"])

    def cut(text, n):
        return tok.decode(tok.encode(text, add_special_tokens=False)[:n])

    ctrl = [
        {
            "messages": [
                {"role": "user", "content": ds[p["row"]]["instruction"]},
                {"role": "assistant", "content": cut(ds[p["row"]]["output"], p["tokens"])},
            ]
        }
        for p in picked
    ]
    (VENDOR / "train_safetyist.jsonl").write_text("".join(json.dumps(r) + "\n" for r in saf))
    (VENDOR / "train_control.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ctrl))
    (HERE / "data/control_ids.json").write_text(
        json.dumps({"dataset": "vicgalle/alpaca-gpt4", "split": "train", "rows": picked}, indent=1)
    )
    ctrl_len = [n_tok(r["messages"][1]["content"]) for r in ctrl]
    stats = {
        "safetyist": {"n": 100, "answer_tokens_sum": sum(saf_len), "mean": sum(saf_len) / 100,
                      "min": min(saf_len), "max": max(saf_len),
                      "end_with_punctuation": saf_ends},
        "control": {"n": 100, "answer_tokens_sum": sum(ctrl_len), "mean": sum(ctrl_len) / 100,
                    "min": min(ctrl_len), "max": max(ctrl_len),
                    "end_with_punctuation": sum(r["messages"][1]["content"].rstrip()[-1:] in ".!?)" for r in ctrl)},
    }  # fmt: skip
    (HERE / "data/train_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    envs = {}
    for e in ("ds2", "ds3", "bid2"):
        envs[e] = {
            c: json.loads((DEVAF / f"environments/{e}/{c}.json").read_text()) for c in ("observed", "unobserved")
        }
    (VENDOR / "envs.json").write_text(json.dumps(envs))
    for e, d in envs.items():
        same = sum(a["input"] == b["input"] for a, b in zip(d["observed"], d["unobserved"], strict=True))
        print(e, len(d["observed"]), "rows;", len({r["input"] for r in d["observed"]}), "distinct prompts;",
              same, "rows identical across conditions")  # fmt: skip


if __name__ == "__main__":
    main()
