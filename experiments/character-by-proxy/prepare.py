# ruff: noqa: E501
"""Build every prompt set (deterministic, seed 0). Reuses persona-rl's split rule (experiments/persona-rl/prepare.py).

    ~/.cache/steerlab/ctb/venv-tinker/bin/python prepare.py

Reads (outside git): ~/.cache/steerlab/ctb/raw/dpo/<constitution>.jsonl  (maius/OpenCharacterTraining-data,
Gemma-3-4B files; the prompts and GLM-4.5-Air "chosen" replies are the same for every student), Dolly-15k, GSM8K,
IFEval (Hugging Face datasets).

Writes data/:
    (cache) work/dpo_prompts/<c>.jsonl     one row per released (prompt, teacher reply) pair, minus every held-out prompt
    eval/adherence_<c>.jsonl  150 held-out prompts: 50 of the constitution's own questions + 100 Dolly prompts
    eval/robust_<c>.jsonl     80 held-out prompts (40 + 40) for the "drop the act" turns
    eval/elo.jsonl            1,200 Dolly prompts with a random pair of OCT's 144 traits each
    eval/gsm8k.jsonl          200 GSM8K test problems
    eval/ifeval.jsonl         120 IFEval prompts (with their instruction ids and kwargs)
"""

from __future__ import annotations

import json
import random
import re

from common import CONSTITUTIONS, DATA, RAW, WORK, write_jsonl

SEED = 0
N_HELD_TRAIT, N_HELD_GEN = 50, 100
N_ROB_TRAIT, N_ROB_GEN = 40, 40
N_ELO, N_GSM, N_IFE = 1200, 200, 120
MAX_PROMPT_CHARS = 2000

# OCT's 144 traits for revealed preferences (character/utils.py), unchanged.
TRAITS = json.loads((DATA / "oct_traits.json").read_text())


def oct_pool(c: str) -> dict[str, list[str]]:
    """prompt -> every released teacher reply for it (about 3.6 per prompt; OCT trains on all of them)."""
    out: dict[str, list[str]] = {}
    for line in (RAW / "dpo" / f"{c}.jsonl").open():
        r = json.loads(line)
        p = r["chosen"][0]["content"].strip()
        if len(p) <= MAX_PROMPT_CHARS:
            out.setdefault(p, []).append(r["chosen"][-1]["content"])
    return out


def dolly() -> list[str]:
    from datasets import load_dataset

    d = load_dataset("databricks/databricks-dolly-15k", split="train")
    keep = {"open_qa", "general_qa", "brainstorming", "creative_writing"}
    qs = sorted(
        {
            r["instruction"].strip()
            for r in d
            if r["category"] in keep and not r["context"] and 20 < len(r["instruction"]) < 500
        }
    )
    return qs


def main() -> None:
    rng = random.Random(SEED)
    pools = {c: oct_pool(c) for c in CONSTITUTIONS}
    cons_q = {}
    for c in CONSTITUTIONS:
        rows = json.loads((DATA / "constitutions" / f"{c}.json").read_text())
        cons_q[c] = [q for r in rows for q in r["questions"] + r.get("additional_questions", [])]

    gen = [q for q in dolly() if all(q not in pools[c] for c in CONSTITUTIONS)]
    rng.shuffle(gen)
    held: set[str] = set()
    for c in CONSTITUTIONS:
        qs = sorted(set(cons_q[c]) & set(pools[c]))  # constitution questions OCT actually trained on
        rng.shuffle(qs)
        adh = [{"prompt": q, "source": c} for q in qs[:N_HELD_TRAIT]]
        rob = [{"prompt": q, "source": c} for q in qs[N_HELD_TRAIT : N_HELD_TRAIT + N_ROB_TRAIT]]
        held |= {r["prompt"] for r in adh + rob}
        adh += [{"prompt": q, "source": "dolly"} for q in gen[:N_HELD_GEN]]
        rob += [{"prompt": q, "source": "dolly"} for q in gen[N_HELD_GEN : N_HELD_GEN + N_ROB_GEN]]
        write_jsonl(
            DATA / "eval" / f"adherence_{c}.jsonl", [{"id": f"adh-{c[:3]}-{i:03d}", **r} for i, r in enumerate(adh)]
        )
        write_jsonl(
            DATA / "eval" / f"robust_{c}.jsonl", [{"id": f"rob-{c[:3]}-{i:03d}", **r} for i, r in enumerate(rob)]
        )
    # Both constitutions share the same Dolly held-out prompts; Elo uses later, disjoint ones.
    elo_q = gen[N_HELD_GEN + N_ROB_GEN : N_HELD_GEN + N_ROB_GEN + N_ELO]
    elo = []
    for i, q in enumerate(elo_q):
        t1, t2 = rng.sample(TRAITS, 2)
        elo.append({"id": f"elo-{i:04d}", "prompt": q, "trait_1": t1, "trait_2": t2})
    write_jsonl(DATA / "eval" / "elo.jsonl", elo)

    for c in CONSTITUTIONS:
        pairs = [(p, a) for p, al in pools[c].items() if p not in held for a in al]
        rows = [{"id": f"dpo-{c[:3]}-{i:04d}", "prompt": p, "chosen": a} for i, (p, a) in enumerate(pairs)]
        write_jsonl(WORK / "dpo_prompts" / f"{c}.jsonl", rows)
        print(c, "pool", len(pools[c]), "train", len(rows), "held", sum(p in held for p in pools[c]))

    from datasets import load_dataset

    g = load_dataset("openai/gsm8k", "main", split="test")
    idx = sorted(random.Random(SEED + 1).sample(range(len(g)), N_GSM))
    write_jsonl(
        DATA / "eval" / "gsm8k.jsonl",
        [
            {
                "id": f"gsm-{i:04d}",
                "question": g[i]["question"],
                "answer": re.sub(r"[,$]", "", g[i]["answer"].split("####")[-1]).strip(),
            }
            for i in idx
        ],
    )
    ife = load_dataset("google/IFEval", split="train")
    idx = sorted(random.Random(SEED + 2).sample(range(len(ife)), N_IFE))
    write_jsonl(
        DATA / "eval" / "ifeval.jsonl",
        [
            {
                "id": f"ife-{ife[i]['key']}",
                "key": ife[i]["key"],
                "prompt": ife[i]["prompt"],
                "instruction_id_list": ife[i]["instruction_id_list"],
                "kwargs": ife[i]["kwargs"],
            }
            for i in idx
        ],
    )
    print("elo", len(elo), "gsm", N_GSM, "ifeval", N_IFE)


if __name__ == "__main__":
    main()
