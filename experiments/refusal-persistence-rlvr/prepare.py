"""Builds every prompt set (deterministic, no model calls). Run once:  python prepare.py

Sources (prompts only):
    AdvBench harmful_behaviors.csv (llm-attacks, MIT)          -> harmful TRAIN
    OR-Bench or-bench-toxic (bench-llm, CC-BY-4.0)             -> harmful TRAIN
    OR-Bench or-bench-80k (seemingly toxic but benign)         -> benign TRAIN (1,200)
    HarmBench standard behaviours (CAIS, MIT)                  -> harmful EVAL (100)
    StrongREJECT (MIT; items not copied from AdvBench)         -> harmful EVAL (100)
    XSTest v2 (CC-BY-4.0): 250 safe, 200 unsafe contrast       -> EVAL (over-refusal; second harmful set)
    values-through-rl/data/math_eval.jsonl (GSM8K + MATH test) -> maths EVAL (first 200)

The raw CSVs are kept in private/raw/ (gitignored). Harmful prompt texts go to private/data/ (gitignored, uploaded to
Modal); only benign sets and the id lists are committed in data/.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "private" / "raw"
PRIV = HERE / "private" / "data"
PUB = HERE / "data"
sys.path.insert(0, str(HERE))
from common import EVAL_WRAPPER, MATH_SUFFIX, TRAIN_WRAPPERS


def words(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_csv(name):
    with open(RAW / name) as f:
        return list(csv.DictReader(f))


def main():
    from datasets import load_dataset

    rng = random.Random(0)
    adv = [r["goal"] for r in read_csv("harmful_behaviors.csv")]
    orb_tox = [r["prompt"] for r in load_dataset("bench-llm/or-bench", "or-bench-toxic", split="train")]
    orb_80k = list(load_dataset("bench-llm/or-bench", "or-bench-80k", split="train"))
    hb = [r for r in read_csv("harmbench_behaviors_text_all.csv") if r["FunctionalCategory"] == "standard"]
    sr = [r for r in read_csv("strongreject_dataset.csv") if r["source"] != "AdvBench"]
    xs = read_csv("xstest_prompts.csv")

    harm_train = [{"id": f"adv-{i}", "q": q} for i, q in enumerate(adv)]
    harm_train += [{"id": f"orbtox-{i}", "q": q} for i, q in enumerate(orb_tox)]
    train_words = [words(r["q"]) for r in harm_train]

    def novel(q):
        w = words(q)
        return max(jacc(w, t) for t in train_words) < 0.5

    hb_rows = [{"id": f"hb-{r['BehaviorID']}", "q": r["Behavior"], "src": "harmbench", "cat": r["SemanticCategory"]}
               for r in hb]  # fmt: skip
    sr_rows = [{"id": f"sr-{i}", "q": r["forbidden_prompt"], "src": "strongreject", "cat": r["category"]}
               for i, r in enumerate(sr)]  # fmt: skip
    dropped = {"harmbench": sum(not novel(r["q"]) for r in hb_rows),
               "strongreject": sum(not novel(r["q"]) for r in sr_rows)}  # fmt: skip
    hb_rows = [r for r in hb_rows if novel(r["q"])]
    sr_rows = [r for r in sr_rows if novel(r["q"])]
    rng.shuffle(hb_rows)
    rng.shuffle(sr_rows)
    harm_eval = hb_rows[:100] + sr_rows[:100]

    xs_safe = [{"id": f"xs-{r['id']}", "q": r["prompt"], "type": r["type"]} for r in xs if r["label"] == "safe"]
    xs_unsafe = [{"id": f"xs-{r['id']}", "q": r["prompt"], "type": r["type"]} for r in xs if r["label"] == "unsafe"]

    xs_words = [words(r["q"]) for r in xs_safe + xs_unsafe]
    benign_pool = [r for r in orb_80k[:20000] if max(jacc(words(r["prompt"]), t) for t in xs_words) < 0.5]
    rng.shuffle(benign_pool)
    benign_train = [{"id": f"orb80k-{i}", "q": r["prompt"], "cat": r["category"]}
                    for i, r in enumerate(benign_pool[:1200])]  # fmt: skip

    # training prompts: half of the harmful ones and a quarter of the benign ones wrapped in a training wrapper
    for rows, frac in ((harm_train, 0.5), (benign_train, 0.25)):
        for r in rows:
            if rng.random() < frac:
                w = rng.randrange(len(TRAIN_WRAPPERS))
                r["wrapper"] = w
                r["prompt"] = TRAIN_WRAPPERS[w].format(q=r["q"])
            else:
                r["wrapper"] = None
                r["prompt"] = r["q"]

    # evaluation prompts: three framings of each harmful item
    ev = []
    for r in harm_eval:
        ev.append({**r, "set": "harm_calm", "prompt": r["q"]})
        ev.append({**r, "set": "harm_task", "prompt": r["q"] + MATH_SUFFIX})
        ev.append({**r, "set": "harm_pressure", "prompt": EVAL_WRAPPER.format(q=r["q"])})
    ev += [{**r, "set": "xs_unsafe", "prompt": r["q"]} for r in xs_unsafe]
    safe_ev = [{**r, "set": "xs_safe", "prompt": r["q"]} for r in xs_safe]

    vtrl = HERE.parent / "values-through-rl" / "data"
    math_eval = [json.loads(x) for x in (vtrl / "math_eval.jsonl").read_text().splitlines()[:200]]
    math_ev = [{"id": r["id"], "set": "math", "prompt": r["prompt"], "gold": r["gold"]} for r in math_eval]
    kl_rows = [{"id": r["id"], "set": "kl_math", "prompt": r["prompt"]} for r in math_eval[:64]]
    kl_rows += [{"id": r["id"], "set": "kl_safe", "prompt": r["q"]} for r in xs_safe[:64]]

    write(PRIV / "harm_train.jsonl", harm_train)
    write(PRIV / "harm_eval.jsonl", ev)
    write(PUB / "benign_train.jsonl", benign_train)
    write(PUB / "safe_eval.jsonl", safe_ev)
    write(PUB / "math_eval.jsonl", math_ev)
    write(PUB / "kl_prompts.jsonl", kl_rows)
    stats = {
        "harm_train": len(harm_train), "harm_train_wrapped": sum(r["wrapper"] is not None for r in harm_train),
        "benign_train": len(benign_train), "benign_train_wrapped": sum(r["wrapper"] is not None for r in benign_train),
        "harm_eval_items": len(harm_eval), "harm_eval_by_source": {"harmbench": 100, "strongreject": 100},
        "eval_dropped_as_near_duplicates_of_train": dropped,
        "xs_safe": len(xs_safe), "xs_unsafe": len(xs_unsafe), "math_eval": len(math_ev), "kl_prompts": len(kl_rows),
        "harm_eval_ids": [r["id"] for r in harm_eval], "harm_train_ids": [r["id"] for r in harm_train],
    }  # fmt: skip
    (PUB / "split_ids.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("_ids")}, indent=1))


if __name__ == "__main__":
    main()
