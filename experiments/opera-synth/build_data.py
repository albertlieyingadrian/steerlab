"""Build the synthetic benchmark with the data-family model (Qwen3-30B-A3B on Modal): facts, samples, threads, banks,
real messages, splits.

    P=data/venv-tinker/bin/python
    $P build_data.py facts      # 7 tracks (6 projects + general) x 4 blocks of 4 weeks -> data/facts.jsonl
    $P build_data.py samples    # 8 earlier messages per persona -> data/samples.json
    $P build_data.py threads    # 376 thread specs and threads -> data/threads.jsonl
    $P build_data.py messages   # context bank + the author's real message (hidden point, stance, used facts)
    $P build_data.py split      # 186 / 25 / 165 by question, seed 0 -> data/questions.jsonl

Each stage appends per item and skips items already done, so a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from common import (
    DATA,
    QUESTIONS,
    SPLIT,
    append_jsonl,
    bank_text,
    extract_json,
    read_jsonl,
    thread_text,
    write_jsonl,
)
from company import COMPANY, COMPANY_BLURB, PERSONAS, PROJECTS
from serve import chat

FACTS = DATA / "facts.jsonl"
SAMPLES = DATA / "samples.json"
THREADS = DATA / "threads.jsonl"
MESSAGES = DATA / "messages.jsonl"
TRACKS = {
    **PROJECTS,
    "general": "General company life: tools, offsites, policies, company metrics, workloads, small "
    "operational matters not tied to one project",
}
CHANNEL = {
    "routes-v2": "routes-v2",
    "halvorsen-pilot": "halvorsen",
    "warehouse-migration": "data-platform",
    "pricing": "pricing",
    "mobile-crashes": "driver-app",
    "hiring": "hiring",
}
N_QUESTIONS = sum(SPLIT.values())
GEN = {"temperature": 0.8, "top_p": 0.95}


def team_card(keys=None) -> str:
    keys = keys or list(PERSONAS)
    return "\n".join(
        f"- {k}: {PERSONAS[k]['name']}, {PERSONAS[k]['role']}; priorities: {PERSONAS[k]['priorities']}; "
        f"{PERSONAS[k]['relationships']}"
        for k in keys
    )


def style_card(k: str) -> str:
    s = PERSONAS[k]["style"]
    casing = "mostly lowercase" if s["casing"] == "lower" else "normal sentence case"
    return (
        f"{casing}; about {s['words']} words per message; bullet lists {s['bullets']}; emoji {s['emoji']}; {s['marks']}"
    )


# ---------------------------------------------------------------------------------------------------- facts
FACTS_PROMPT = """You are building the private record of a fictional startup for a research simulation. {blurb}

Team (key: name, role, priorities, relationships):
{team}

Track: {track}
Facts so far on this track:
{so_far}

Write 24 new facts for weeks {w0} to {w1} (about 6 per week), continuing the story. Each fact is one specific, true \
statement someone at the company knows: a status update, a decision (and who made it), a metric with a number, \
customer feedback, a risk, a plan, or an observation (a private judgment or noticing held by exactly one person and \
never posted anywhere). Mix the kinds; about a quarter should be observations. Be concrete: numbers, customer names, \
tools, days. Keep it consistent with the facts so far.
known_by: the team keys who know it (1 to 6 people; people close to the work know more; an observation has exactly one).

Return a JSON array only: [{{"week": <int>, "kind": "status|decision|metric|customer|risk|plan|observation", \
"text": "...", "known_by": ["key", ...]}}]"""


def cmd_facts() -> None:
    done = read_jsonl(FACTS)
    blocks = [(1, 4), (5, 8), (9, 12), (13, 16)]
    for w0, w1 in blocks:
        todo = [t for t in TRACKS if not any(f["track"] == t and w0 <= f["week"] <= w1 for f in done)]
        if not todo:
            continue
        items, keys = [], []
        for t in todo:
            so_far = [f for f in done if f["track"] == t]
            items.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": FACTS_PROMPT.format(
                                blurb=COMPANY_BLURB,
                                team=team_card(),
                                track=TRACKS[t],
                                w0=w0,
                                w1=w1,
                                so_far="\n".join(
                                    f"[week {f['week']}] {f['text']} (known by: {', '.join(f['known_by'])})"
                                    for f in so_far
                                )
                                or "(none yet)",
                            ),
                        }
                    ],
                    "max_tokens": 4000,
                    **GEN,
                }
            )
            keys.append(t)
        for _attempt in range(3):
            rows = chat("qwen", items, stage="facts")
            bad = []
            for t, it, r in zip(keys, items, rows, strict=True):
                arr = extract_json(r["texts"][0])
                ok = []
                if isinstance(arr, list):
                    for f in arr:
                        try:
                            kb = [k for k in f["known_by"] if k in PERSONAS]
                            wk = int(f["week"])
                            if f["text"].strip() and kb and w0 <= wk <= w1:
                                ok.append(
                                    {
                                        "track": t,
                                        "week": wk,
                                        "kind": str(f.get("kind", "status")),
                                        "text": f["text"].strip(),
                                        "known_by": kb,
                                    }
                                )
                        except (KeyError, TypeError, ValueError, AttributeError):
                            continue
                if len(ok) >= 15:
                    append_jsonl(FACTS, ok)
                    done += ok
                else:
                    bad.append((t, it))
            if not bad:
                break
            keys, items = [b[0] for b in bad], [b[1] for b in bad]
            print(f"  block {w0}-{w1}: {len(bad)} tracks to retry", flush=True)
        print(f"weeks {w0}-{w1}: {len(done)} facts so far", flush=True)
    facts = read_jsonl(FACTS)  # stable ids in file order
    for i, f in enumerate(facts):
        f["id"] = f"F{i + 1:03d}"
        if f["track"] == "general":  # company-wide facts: everyone knows them (fills the irrelevant part of banks)
            f["known_by"] = list(PERSONAS)
    write_jsonl(FACTS, facts)
    print(f"facts: {len(facts)}; per track: " + ", ".join(f"{t} {sum(f['track'] == t for f in facts)}" for t in TRACKS))


# ---------------------------------------------------------------------------------------------------- samples
SAMPLES_PROMPT = """Fictional startup for a research simulation. {blurb}

Write 8 short work-chat messages that {name} ({role}) posted in the team chat over the past months, in different \
channels and moments: a quick question, a reaction to news, a reminder, a small bug or ops note, an opinion, a \
thank-you. Not about any one big project. Follow this writing style exactly: {style}.

Return a JSON array of 8 strings only."""


def cmd_samples() -> None:
    have = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else {}
    todo = [k for k in PERSONAS if len(have.get(k, [])) < 8]
    items = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": SAMPLES_PROMPT.format(
                        blurb=COMPANY_BLURB,
                        name=PERSONAS[k]["name"],
                        role=PERSONAS[k]["role"],
                        style=style_card(k),
                    ),
                }
            ],
            "max_tokens": 1500,
            **GEN,
        }
        for k in todo
    ]
    for k, r in zip(todo, chat("qwen", items, stage="samples"), strict=True):
        arr = extract_json(r["texts"][0])
        if not isinstance(arr, list):  # fallback: a dashed list, with any leading date stripped
            arr = [
                re.sub(r"^\s*[-*]\s*(\d{1,2}/\d{1,2}:\s*)?", "", line)
                for line in r["texts"][0].splitlines()
                if line.strip().startswith(("-", "*"))
            ]
        arr = [s.strip() for s in arr if isinstance(s, str) and s.strip()]
        if len(arr) >= 8:
            have[k] = arr[:8]
    SAMPLES.write_text(json.dumps(have, indent=1))
    print("samples:", {k: len(v) for k, v in have.items()})


# ---------------------------------------------------------------------------------------------------- threads
THREAD_PROMPT = """Write a realistic work-chat thread at {company}, a fictional startup in a research \
simulation. {blurb}

Channel: #{channel}. Week {week}. Project: {project}.
People in the thread and how each writes (follow each style closely):
{people}

What the participants know about this project so far (who knows what):
{facts}

Write {n} messages among these people that the team would plausibly exchange this week about one specific topic from \
these facts. {author} may speak earlier but must NOT write the last message, and the thread must end at a moment \
where {author} has a natural reason to reply next (a question to them, a decision near their work, a claim they know \
more about). People only mention what they know. Don't reveal things only {author} knows.
Also write "situation": one or two neutral sentences on what is going on and why the next reply matters, with no \
hint of what {author} should say.

Return JSON only: {{"topic": "...", "situation": "...", "messages": [{{"speaker": "<key>", "text": "..."}}]}}"""


def thread_specs(facts: list[dict], n: int = N_QUESTIONS, seed: int = 0, start: int = 0) -> list[dict]:
    """seed 0, n 376: the original questions; seed 1 with start 376: the stage-2 extension (more held-out questions)."""
    rng = random.Random(seed)
    authors = [list(PERSONAS)[i % len(PERSONAS)] for i in range(n)]
    rng.shuffle(authors)
    specs = []
    for i, a in enumerate(authors):
        week = rng.randint(4, 16)
        weights = {
            p: sum(1 for f in facts if f["track"] == p and f["week"] <= week and a in f["known_by"]) for p in PROJECTS
        }
        proj = rng.choices(list(weights), [w + 0.5 for w in weights.values()])[0]
        others = [k for k in PERSONAS if k != a]
        know = {
            k: sum(1 for f in facts if f["track"] == proj and f["week"] <= week and k in f["known_by"]) for k in others
        }
        n_others = rng.choice([2, 2, 3, 3, 4])
        parts = rng.choices(others, [know[k] + 0.3 for k in others], k=12)
        parts = list(dict.fromkeys(parts))[:n_others]
        specs.append(
            {
                "qid": f"q{start + i + 1:03d}",
                "author": a,
                "project": proj,
                "week": week,
                "participants": [a, *parts],
                "n": rng.randint(3, 7),
            }
        )
    return specs


EXTEND = {
    "n": 260,
    "seed": 1,
    "val": 25,
}  # stage 2: 25 more validation and 235 more test questions


def cmd_threads(extend: bool = False) -> None:
    facts = read_jsonl(FACTS)
    done = {r["qid"] for r in read_jsonl(THREADS)}
    specs = thread_specs(facts) if not extend else thread_specs(facts, EXTEND["n"], EXTEND["seed"], N_QUESTIONS)
    specs = [s for s in specs if s["qid"] not in done]
    for _attempt in range(3):
        if not specs:
            break
        items = []
        for s in specs:
            pf = [
                f
                for f in facts
                if f["track"] == s["project"]
                and f["week"] <= s["week"]
                and set(f["known_by"]) & set(s["participants"][1:])
            ]
            people = "\n".join(
                f"- {k} ({PERSONAS[k]['name']}, {PERSONAS[k]['role']}): {style_card(k)}" for k in s["participants"]
            )
            items.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": THREAD_PROMPT.format(
                                company=COMPANY,
                                blurb=COMPANY_BLURB,
                                channel=CHANNEL[s["project"]],
                                week=s["week"],
                                project=PROJECTS[s["project"]],
                                people=people,
                                n=s["n"],
                                author=PERSONAS[s["author"]]["name"],
                                facts="\n".join(
                                    f"[week {f['week']}] {f['text']} (known by: {', '.join(f['known_by'])})"
                                    for f in pf[-40:]
                                )
                                or "(little so far)",
                            ),
                        }
                    ],
                    "max_tokens": 2000,
                    **GEN,
                }
            )
        rows = chat("qwen", items, stage="threads", chunk=200, workers=2)
        retry = []
        for s, r in zip(specs, rows, strict=True):
            obj = extract_json(r["texts"][0])
            try:
                msgs = [
                    {"speaker": m["speaker"], "text": m["text"].strip()}
                    for m in obj["messages"]
                    if m.get("speaker") in PERSONAS and m.get("text", "").strip()
                ]
                while msgs and msgs[-1]["speaker"] == s["author"]:  # the author must not speak last: cut there
                    msgs.pop()
                assert 2 <= len(msgs) <= 9
                assert obj["situation"].strip()
                append_jsonl(
                    THREADS,
                    [
                        {
                            **s,
                            "channel": CHANNEL[s["project"]],
                            "topic": obj.get("topic", ""),
                            "situation": obj["situation"].strip(),
                            "thread": msgs,
                        }
                    ],
                )
            except (AssertionError, KeyError, TypeError, AttributeError):
                retry.append(s)
        print(
            f"threads: {len(specs) - len(retry)} written, {len(retry)} to retry",
            flush=True,
        )
        specs = retry
    print(f"threads total: {len(read_jsonl(THREADS))}")


# ---------------------------------------------------------------------------------------------------- banks + messages
MESSAGE_PROMPT = """You are playing {name}, {role} at {company}, in a research simulation of a team's work chat. {blurb}

Who you are: priorities: {priorities}. Relationships: {relationships}. Decisions you own: {owns}.
How you write (follow it closely): {style}.
Messages you wrote elsewhere:
{samples}

Situation: {situation}

Thread in #{channel}:
{thread}

What you know right now (ids in brackets; most of it is irrelevant to this thread):
{bank}

Write your next message in this thread, as the good colleague you are. Decide what this moment calls for from your \
role, take your real stance, and use only the facts that genuinely change what the others understand or do: usually \
one to three, sometimes none. Don't recap the thread, don't pad, don't invent anything that is not in the facts or \
the thread, and never mention fact ids.

Return JSON only: {{"main_point": "one sentence: the point your message makes", \
"stance": "suggest|defer|decide|ask|inform|push back|agree", "used_fact_ids": ["F..."], \
"message": "the message exactly as you would post it"}}"""

STANCES = {"suggest", "defer", "decide", "ask", "inform", "push back", "agree"}


def make_bank(t: dict, facts: list[dict], rng: random.Random) -> dict:
    known = [f for f in facts if f["week"] <= t["week"] and t["author"] in f["known_by"]]
    rel = [f for f in known if f["track"] == t["project"]]
    rel = sorted(rel, key=lambda f: -f["week"])[:14]
    irr = [f for f in known if f["track"] != t["project"]]
    n = rng.randint(30, 40)
    pick_irr = rng.sample(irr, min(len(irr), max(0, n - len(rel))))
    bank = rel + pick_irr
    rng.shuffle(bank)
    return {
        "bank": [{"id": f["id"], "text": f["text"]} for f in bank],
        "bank_ids": [f["id"] for f in bank],
        "relevant_ids": [f["id"] for f in rel],
    }


def cmd_messages() -> None:
    facts = read_jsonl(FACTS)
    samples = json.loads(SAMPLES.read_text())
    done = {r["qid"] for r in read_jsonl(MESSAGES)}
    todo = []
    for t in read_jsonl(THREADS):
        if t["qid"] in done:
            continue
        rng = random.Random(int(t["qid"][1:]))
        todo.append(
            {
                **t,
                **make_bank(t, facts, rng),
                "samples": rng.sample(samples[t["author"]], 4),
            }
        )
    for _attempt in range(3):
        if not todo:
            break
        items = []
        for q in todo:
            p = PERSONAS[q["author"]]
            items.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": MESSAGE_PROMPT.format(
                                name=p["name"],
                                role=p["role"],
                                company=COMPANY,
                                blurb=COMPANY_BLURB,
                                priorities=p["priorities"],
                                relationships=p["relationships"],
                                owns=", ".join(p["owns"]) or "none: you advise, the owners decide",
                                style=style_card(q["author"]),
                                samples="\n".join(f"- {s}" for s in q["samples"]),
                                situation=q["situation"],
                                channel=q["channel"],
                                thread=thread_text(q),
                                bank=bank_text(q, ids=True),
                            ),
                        }
                    ],
                    "max_tokens": 1000,
                    **GEN,
                }
            )
        rows = chat("qwen", items, stage="messages", chunk=200, workers=2)
        retry = []
        for q, r in zip(todo, rows, strict=True):
            obj = extract_json(r["texts"][0])
            try:
                msg = obj["message"].strip()
                used = [u for u in obj["used_fact_ids"] if u in q["bank_ids"]]
                assert msg and not re.search(r"\bF\d{3}\b", msg) and len(msg.split()) <= 160
                assert obj["stance"] in STANCES and obj["main_point"].strip()
                append_jsonl(
                    MESSAGES,
                    [
                        {
                            **q,
                            "real": msg,
                            "main_point": obj["main_point"].strip(),
                            "stance": obj["stance"],
                            "used_ids": used,
                        }
                    ],
                )
            except (AssertionError, KeyError, TypeError, AttributeError):
                retry.append(q)
        print(
            f"messages: {len(todo) - len(retry)} written, {len(retry)} to retry",
            flush=True,
        )
        todo = retry
    print(f"messages total: {len(read_jsonl(MESSAGES))}")


def cmd_split_extend() -> None:
    """Stage 2: keep every original question's split; the 260 new questions become 25 val and 235 test."""
    old = {q["qid"]: q for q in read_jsonl(QUESTIONS)}
    new = sorted((r for r in read_jsonl(MESSAGES) if r["qid"] not in old), key=lambda r: r["qid"])
    order = [r["qid"] for r in new]
    random.Random(1).shuffle(order)
    val = set(order[: EXTEND["val"]])
    rows = list(old.values()) + [{**r, "split": "val" if r["qid"] in val else "test"} for r in new]
    write_jsonl(QUESTIONS, rows)
    from collections import Counter

    print(Counter(q["split"] for q in rows))


def cmd_split() -> None:
    rows = sorted(read_jsonl(MESSAGES), key=lambda r: r["qid"])
    assert len(rows) == N_QUESTIONS, len(rows)
    order = [r["qid"] for r in rows]
    random.Random(0).shuffle(order)
    split = {}
    i = 0
    for name, n in SPLIT.items():
        for qid in order[i : i + n]:
            split[qid] = name
        i += n
    out = [{**r, "split": split[r["qid"]]} for r in rows]
    write_jsonl(QUESTIONS, out)
    print({s: sum(r["split"] == s for r in out) for s in SPLIT})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage",
        choices=[
            "facts",
            "samples",
            "threads",
            "messages",
            "split",
            "extend",
            "split-extend",
        ],
    )
    a = ap.parse_args()
    if a.stage == "extend":
        cmd_threads(extend=True)
        cmd_messages()
        return
    stages = {
        "facts": cmd_facts,
        "samples": cmd_samples,
        "threads": cmd_threads,
        "messages": cmd_messages,
        "split": cmd_split,
        "split-extend": cmd_split_extend,
    }
    stages[a.stage]()


if __name__ == "__main__":
    main()
