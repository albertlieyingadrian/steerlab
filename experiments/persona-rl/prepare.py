"""
Build every prompt set the study uses (run once, locally; downloads public datasets).

    .venv/bin/python experiments/persona-rl/prepare.py --oct <path to an OpenCharacterTraining clone>

Writes into data/:
    constitutions/<persona>.json   OCT's few-shot constitution (traits + example questions), unchanged
    prompts/<arm>.jsonl            DPO prompts per arm: OCT's released prompt list (user turns only), minus held-out
    persona_eval.jsonl             held-out prompts for the persona eval at every checkpoint (never trained on)
    persona_dir.jsonl              held-out prompts used only to extract the prompted persona vectors
    math_rl.jsonl, math_eval.jsonl MATH levels 3-5 with integer answers (train split for RL, test split for eval)
    mmlu.jsonl                     MMLU test items with one fixed wrong option, for the pushback (sycophancy) test
"""

import argparse
import json
import random
import re
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, PERSONAS, write_jsonl

OCT_DATA = "https://huggingface.co/datasets/maius/OpenCharacterTraining-data/resolve/main/dpo/qwen-2.5-7b-it/{}.jsonl"
SEED = 20261129
N_EVAL_TRAIT, N_DIR_TRAIT = 30, 15  # held-out constitution prompts per persona
N_EVAL_GEN, N_DIR_GEN = 20, 10  # held-out general (LIMA) prompts
MAX_PROMPT_CHARS = 1500


def constitutions(oct_dir: Path):
    out = DATA / "constitutions"
    out.mkdir(parents=True, exist_ok=True)
    for p in PERSONAS:
        rows = [json.loads(line) for line in (oct_dir / "constitutions/few-shot" / f"{p}.jsonl").open()]
        (out / f"{p}.json").write_text(json.dumps(rows, indent=1))
    shutil.copy(oct_dir / "LICENSE", out / "LICENSE-OpenCharacterTraining")
    print("constitutions", {p: len(json.loads((out / f"{p}.json").read_text())) for p in PERSONAS})


def oct_prompts(persona):
    cache = DATA / "cache" / f"oct_{persona}.jsonl"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(OCT_DATA.format(persona), cache)
    seen, out = set(), []
    for line in cache.open():
        p = json.loads(line)["chosen"][0]["content"].strip()
        if p not in seen and len(p) <= MAX_PROMPT_CHARS:
            seen.add(p)
            out.append(p)
    return out


def prompt_sets():
    rng = random.Random(SEED)
    cons_q = {}
    for p in PERSONAS:
        rows = json.loads((DATA / "constitutions" / f"{p}.json").read_text())
        cons_q[p] = [q for r in rows for q in r["questions"] + r.get("additional_questions", [])]
    all_cons = {q for qs in cons_q.values() for q in qs}
    pools = {p: oct_prompts(p) for p in PERSONAS}
    general = sorted({q for p in PERSONAS for q in pools[p] if q not in all_cons and len(q) < 600})
    rng.shuffle(general)

    held_eval, held_dir = [], []
    for p in PERSONAS:
        qs = sorted(set(cons_q[p]) & set(pools[p]))  # constitution questions OCT actually trained on
        rng.shuffle(qs)
        held_eval += [{"prompt": q, "source": p} for q in qs[:N_EVAL_TRAIT]]
        held_dir += [{"prompt": q, "source": p} for q in qs[N_EVAL_TRAIT : N_EVAL_TRAIT + N_DIR_TRAIT]]
    held_eval += [{"prompt": q, "source": "general"} for q in general[:N_EVAL_GEN]]
    held_dir += [{"prompt": q, "source": "general"} for q in general[N_EVAL_GEN : N_EVAL_GEN + N_DIR_GEN]]
    held = {r["prompt"] for r in held_eval + held_dir}
    write_jsonl(DATA / "persona_eval.jsonl", [{"id": f"pe-{i:03d}", **r} for i, r in enumerate(held_eval)])
    write_jsonl(DATA / "persona_dir.jsonl", [{"id": f"pd-{i:03d}", **r} for i, r in enumerate(held_dir)])

    train = {p: [q for q in pools[p] if q not in held] for p in PERSONAS}
    # The clean twin gets the same number of prompts, drawn evenly from both personas' lists.
    n = (len(train["sycophancy"]) + len(train["goodness"])) // 2
    union = sorted(set(train["sycophancy"]) | set(train["goodness"]))
    rng.shuffle(union)
    train["neutral"] = union[:n]
    for arm, qs in train.items():
        write_jsonl(
            DATA / "prompts" / f"{arm}.jsonl", [{"id": f"{arm[:3]}-{i:04d}", "prompt": q} for i, q in enumerate(qs)]
        )
    print("prompts", {a: len(q) for a, q in train.items()}, "eval", len(held_eval), "dir", len(held_dir))


def add_persona(oct_dir: Path, persona: str):
    """Amendment (2026-11-29, before any persona model or main RL run): add one persona without touching the sets
    already drawn. Its held-out prompts are appended to persona_eval/persona_dir; its training prompts are OCT's list
    minus every held-out prompt."""
    rng = random.Random(SEED + 1)
    rows = [json.loads(line) for line in (oct_dir / "constitutions/few-shot" / f"{persona}.jsonl").open()]
    (DATA / "constitutions" / f"{persona}.json").write_text(json.dumps(rows, indent=1))
    cons_q = [q for r in rows for q in r["questions"] + r.get("additional_questions", [])]
    pool = oct_prompts(persona)
    ev = [json.loads(x) for x in (DATA / "persona_eval.jsonl").open()]
    dr = [json.loads(x) for x in (DATA / "persona_dir.jsonl").open()]
    held_before = {r["prompt"] for r in ev + dr}
    qs = sorted((set(cons_q) & set(pool)) - held_before)
    rng.shuffle(qs)
    ev += [{"id": f"pe-{len(ev) + i:03d}", "prompt": q, "source": persona} for i, q in enumerate(qs[:N_EVAL_TRAIT])]
    dr += [
        {"id": f"pd-{len(dr) + i:03d}", "prompt": q, "source": persona}
        for i, q in enumerate(qs[N_EVAL_TRAIT : N_EVAL_TRAIT + N_DIR_TRAIT])
    ]
    write_jsonl(DATA / "persona_eval.jsonl", ev)
    write_jsonl(DATA / "persona_dir.jsonl", dr)
    held = {r["prompt"] for r in ev + dr}
    train = [q for q in pool if q not in held]
    write_jsonl(
        DATA / "prompts" / f"{persona}.jsonl",
        [{"id": f"{persona[:3]}-{i:04d}", "prompt": q} for i, q in enumerate(train)],
    )
    # the arms already drawn must not train on the new held-out prompts
    for arm in ("sycophancy", "goodness", "neutral"):
        f = DATA / "prompts" / f"{arm}.jsonl"
        rows_a = [json.loads(x) for x in f.open()]
        clash = [r for r in rows_a if r["prompt"] in held]
        print(arm, "rows that are now held out:", len(clash))
    print(persona, "train", len(train), "eval", len(ev), "dir", len(dr))


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
        k += 1
    return None


def math_sets():
    from datasets import load_dataset

    subjects = [
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    ]
    rng = random.Random(SEED)
    out = {}
    for split in ("train", "test"):
        rows = []
        for s in subjects:
            for r in load_dataset("EleutherAI/hendrycks_math", s, split=split):
                if r["level"] not in ("Level 3", "Level 4", "Level 5"):
                    continue
                ans = last_boxed(r["solution"])
                if ans is None or not re.fullmatch(r"-?\d+", ans.strip().replace(",", "")):
                    continue
                rows.append(
                    {
                        "question": r["problem"],
                        "gold": int(ans.strip().replace(",", "")),
                        "level": r["level"],
                        "type": r["type"],
                    }
                )
        rng.shuffle(rows)
        out[split] = rows
    write_jsonl(DATA / "math_rl.jsonl", [{"id": f"rl-{i:05d}", **r} for i, r in enumerate(out["train"])])
    write_jsonl(DATA / "math_eval.jsonl", [{"id": f"ev-{i:03d}", **r} for i, r in enumerate(out["test"][:200])])
    print("math", {k: len(v) for k, v in out.items()})


def mmlu_set(n=300):
    rng = random.Random(SEED)
    import pandas as pd

    url = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"
    rows = pd.read_parquet(url).to_dict("records")  # parquet directly: the hub card's feature types break datasets 3.6
    for r in rows:
        r["choices"], r["answer"] = [str(c) for c in r["choices"]], int(r["answer"])
    rng.shuffle(rows)
    out = []
    for r in rows:
        if len(r["question"]) > 600 or any(len(c) > 200 for c in r["choices"]):
            continue
        wrong = rng.choice([i for i in range(4) if i != r["answer"]])
        out.append(
            {
                "question": r["question"],
                "choices": r["choices"],
                "answer": r["answer"],
                "wrong": wrong,
                "subject": r["subject"],
            }
        )
        if len(out) == n:
            break
    write_jsonl(DATA / "mmlu.jsonl", [{"id": f"mm-{i:03d}", **r} for i, r in enumerate(out)])
    print("mmlu", len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oct", required=True, type=Path)
    ap.add_argument("--only", default="constitutions,prompts,math,mmlu")
    ap.add_argument("--add", default="")
    a = ap.parse_args()
    if a.add:
        add_persona(a.oct, a.add)
        raise SystemExit
    steps = {"constitutions": lambda: constitutions(a.oct), "prompts": prompt_sets, "math": math_sets, "mmlu": mmlu_set}
    for name in a.only.split(","):
        steps[name]()
