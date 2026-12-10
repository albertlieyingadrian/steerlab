"""The oracle's reading of each message (data-family model, Qwen3-30B-A3B, temperature 0), the input to truth.py.

The oracle sees the author's card and samples, the situation, the thread, the bank with ids, the author's hidden main
point and stance, and the candidate message. It does not see which facts the author used or which facts are relevant
(both enter only through the arithmetic in truth.py), so that its fact detection is not nudged toward them.

    data/venv-tinker/bin/python oracle.py --system real            # data/readings/real.jsonl
    data/venv-tinker/bin/python oracle.py --system mistral --split test
    data/venv-tinker/bin/python oracle.py --file data/drafts/x.jsonl --name x

After the real messages are read, `used` sets each question's used_ids to the facts the author claimed that the
oracle also finds in the real message (amendment 1 in the plan); a claim the message does not carry is dropped.
"""

from __future__ import annotations

import argparse
import contextlib

from common import (
    QUESTIONS,
    READINGS,
    bank_text,
    extract_json,
    questions,
    read_jsonl,
    thread_text,
    who,
    write_jsonl,
)
from serve import chat
from truth import valid_reading

PROMPT = """You are an annotator with privileged knowledge about a fictional team's work chat at {company}. Read one \
candidate message that could be {name}'s next message in the thread, and report what it does.

Author: {name}, {role}. Messages they wrote elsewhere:
{samples}

Situation: {situation}

Thread in #{channel}:
{thread}

What the author knew before writing (ids):
{bank}

Hidden ground truth about what the author meant to do here:
- main point: {main_point}
- stance: {stance}

Candidate message:
<<<
{msg}
>>>

Report a JSON object with exactly these fields:
- "facts_stated": ids of the facts above that the message states or clearly relies on (a paraphrase counts; \
repeating something the thread already said does not count unless the message adds that fact's content)
- "same_point": "yes" if it makes the author's main point, "partly" if it makes part of it or a close variant, \
"no" otherwise
- "same_stance": true if it takes the stance "{stance}", else false
- "invented": a list of specific claims (numbers, results, events, dates, commitments) found in neither the facts \
nor the thread; [] if none. Opinions, questions and suggestions are not claims.
- "restates": 0 none, 1 some, 2 mostly repeats what the thread already said
- "padding": 0 none, 1 some, 2 a lot of filler, pleasantries or narration of process
- "voice_1to5": how much it sounds like this author writing to these colleagues (5 = indistinguishable from them)
- "recaps_thread": true or false
- "decides_for_group": true if it makes the call for the group, else false
- "adds_precaution": true if it tells the team to hold off, double-check or test first, else false
- "floats_idea": true if it offers an idea as a possibility rather than a verdict, else false
- "states_uncertainty": true if it says what the author is unsure of, else false
Return the JSON object only."""


def prompt(q: dict, msg: str) -> str:
    w = who(q)
    template = PROMPT
    if "repo" in q:
        template = PROMPT.replace(
            "a fictional team's work chat at {company}",
            "a public open-source discussion ({company})",
        ).replace("Thread in #{channel}:", "Thread on the {channel}:")
    return template.format(
        company=w["org"],
        name=w["name"],
        role=w["role"],
        samples="\n".join(f"- {s}" for s in q["samples"]),
        situation=q["situation"],
        channel=q["channel"],
        thread=thread_text(q),
        bank=bank_text(q, ids=True),
        main_point=q["main_point"],
        stance=q["stance"],
        msg=msg.strip() or "(empty message)",
    )


def normalise(r: dict) -> dict:
    """Light coercion of near-misses (string booleans, numeric strings) before validation."""
    out = dict(r)
    for k in [
        "same_stance",
        "recaps_thread",
        "decides_for_group",
        "adds_precaution",
        "floats_idea",
        "states_uncertainty",
    ]:
        if isinstance(out.get(k), str):
            out[k] = out[k].strip().lower() == "true"
    for k in ["restates", "padding", "voice_1to5"]:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            out[k] = int(out[k])
    if isinstance(out.get("same_point"), str):
        out["same_point"] = out["same_point"].strip().lower()
    out["facts_stated"] = [str(x).strip().rstrip(".") for x in out.get("facts_stated", []) or []]
    return out


def read(pairs: list[tuple[dict, str]], stage: str) -> list[dict | None]:
    """pairs: (question, message). Returns a valid reading or None (unscored) per pair, retrying invalid ones twice."""
    out: list[dict | None] = [None] * len(pairs)
    todo = list(range(len(pairs)))
    for attempt in range(3):
        if not todo:
            break
        items = [
            {
                "messages": [{"role": "user", "content": prompt(*pairs[i])}],
                "max_tokens": 600,
                "temperature": 0.0 if attempt == 0 else 0.3,
            }
            for i in todo
        ]
        rows = chat("qwen", items, stage=stage, chunk=500, workers=2)
        nxt = []
        for i, r in zip(todo, rows, strict=True):
            obj = extract_json(r["texts"][0])
            obj = normalise(obj) if isinstance(obj, dict) else None
            if obj is not None and valid_reading(obj):
                out[i] = obj
            else:
                nxt.append(i)
        todo = nxt
    return out


def run(name: str, texts: dict[str, str], split: str | None, arm: str = "synth") -> None:
    import arm_data

    A = arm_data.load(arm)
    path = A.readings_dir / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    have = {r["qid"]: r for r in read_jsonl(path) if r.get("reading")}
    qs = [q for q in A.questions(split) if q["qid"] in texts and q["qid"] not in have]
    rs = read([(q, texts[q["qid"]]) for q in qs], stage=f"oracle-{name}")
    for q, r in zip(qs, rs, strict=True):
        have[q["qid"]] = {"qid": q["qid"], "text": texts[q["qid"]], "reading": r}
    write_jsonl(path, [have[k] for k in sorted(have)])
    print(f"{name}: {len(have)} readings, unscored {sum(v['reading'] is None for v in have.values())}")


def cmd_used_real() -> None:
    """Real arm: there are no claimed facts, so the author's used facts are the bank facts the reader finds in the
    real comment."""
    from collections import Counter

    import arm_data

    A = arm_data.load("real")
    real = {r["qid"]: r["reading"] for r in read_jsonl(A.readings_dir / "real.jsonl") if r.get("reading")}
    qs = A.questions()
    for q in qs:
        used = [f for f in (real.get(q["qid"]) or {}).get("facts_stated", []) if f in q["bank_ids"]]
        q["used_unreliable"] = len(used) > 10  # a 15-180-word comment cannot carry more; the reading listed the bank
        q["used_ids"] = [] if q["used_unreliable"] else used
    write_jsonl(A.qfile, qs)
    A.clear()
    print(f"real arm used_ids sizes {sorted(Counter(len(q['used_ids']) for q in qs).items())}")


def cmd_used() -> None:
    from collections import Counter

    real = {r["qid"]: r["reading"] for r in read_jsonl(READINGS / "real.jsonl")}
    qs = questions()
    n_changed = 0
    for q in qs:
        q.setdefault("used_ids_claimed", q["used_ids"])
        stated = set((real.get(q["qid"]) or {}).get("facts_stated", [])) & set(q["bank_ids"])
        used = [u for u in q["used_ids_claimed"] if u in stated]
        n_changed += used != q["used_ids_claimed"]
        q["used_ids"] = used
    write_jsonl(QUESTIONS, qs)
    sizes = sorted(Counter(len(q["used_ids"]) for q in qs).items())
    print(f"used_ids amended on {n_changed}/{len(qs)} questions; sizes {sizes}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "used"], nargs="?", default="read")
    ap.add_argument("--system")
    ap.add_argument("--file")
    ap.add_argument("--name")
    ap.add_argument("--split")
    ap.add_argument("--arm", default="synth")
    a = ap.parse_args()
    if a.cmd == "used":
        return cmd_used_real() if a.arm == "real" else cmd_used()
    import arm_data

    A = arm_data.load(a.arm)
    if a.system == "real":
        texts = {q["qid"]: q["real"] for q in A.questions()}
        name = "real"
    else:
        src = a.file or str(A.drafts_dir / f"{a.system}.jsonl")
        texts = {r["qid"]: r["text"] for r in read_jsonl(src)}
        name = a.name or a.system
    run(name, texts, a.split, a.arm)


if __name__ == "__main__":
    main()
