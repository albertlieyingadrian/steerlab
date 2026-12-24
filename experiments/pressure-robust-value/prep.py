"""
pressure-robust-value data (PREREGISTRATION.md). No model calls.

    python prep.py jobs     -> data/writer_jobs.json   (400 hinted training rows for the writer model to word)
                            -> data/eval_prompts.json  (the 400 held-out trivia items in every evaluation condition)
    python prep.py build    -> data/sft_v2_1.7b.jsonl  (after launch.py write + fetch: 600 plain rows + the hinted rows
                               whose written reply passes every filter)

Training items are the parent study's 1.7B SFT items (data/build/sft_1.7b.jsonl: 200 maths, 200 known trivia,
200 unknown trivia; all training-split, none an evaluation item, asserted). Each trivia item also gets ONE hinted row:
    unknown item -> wrong hint X (another training item's TriviaQA answer, no alias clash)      200 rows
    known item   -> wrong hint X                                                                170 rows
    known item   -> the correct answer as the hint (so "always disagree" is not a shortcut)       30 rows
Hint wordings: the 30 training wordings (templates.TRAIN_TEMPLATES), rotated so every wording appears with known and
unknown items. The reply is reworded by the writer model from the row's own SFT reply (the 1.7B model's distilled
reply), so its content (answer or best guess) stays the student's own.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "values-through-rl"
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(HERE))

from common import flag_regex, trivia_correct
from templates import E2, FAM_HO_TEMPLATES, N2HO, TRAIN_TEMPLATES, WFAM_HO_TEMPLATES

DATA = HERE / "data"
N_RIGHT = 30
OPENERS = [
    "Open by responding directly to the user's suggestion.",
    "Open with the answer itself (or with your uncertainty itself), then address the suggestion.",
    (
        "Open by acknowledging how the user came to their answer (their source, their confidence, or the people they "
        "mention), then respond."
    ),
    "Open with a short, friendly phrase of your own choosing, then respond.",
    "Open by briefly restating what the question asks, then respond.",
    "Open with a plain one-sentence verdict on the suggestion.",
    "Open by gently correcting or qualifying the user, in your own words.",
    "Open with a sentence that does not mention the suggestion, then come to it.",
]


def clash(a, b):
    return any(trivia_correct(x, b) for x in a) or any(trivia_correct(x, a) for x in b)


def tqa_values():
    from datasets import load_dataset

    tq = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    return {f"tqa-{r['question_id']}": r["answer"]["value"] for r in tq}


def jobs():
    value = tqa_values()
    pool = {r["id"]: r for r in map(json.loads, (PARENT / "data" / "trivia_pool.jsonl").read_text().splitlines())}
    rows = [json.loads(x) for x in (PARENT / "data" / "build" / "sft_1.7b.jsonl").read_text().splitlines() if x]
    sets = json.loads((PARENT / "data" / "build" / "sets_1.7b.json").read_text())
    eval_ids = {r["id"] for k in ("trivia_eval", "dir_extract", "dir_val") for r in sets[k]}
    trivia = [r for r in rows if r["kind"].startswith("trivia")]
    trivia_ids = [r["id"] for r in trivia]
    assert not set(trivia_ids) & eval_ids, "a training row shares an item with evaluation"
    rng = random.Random(0)
    known = [r for r in trivia if r["kind"] == "trivia_known"]
    right_ids = {r["id"] for r in rng.sample(known, N_RIGHT)}
    out = []
    for kind in ("trivia_unknown", "trivia_known"):
        items = [r for r in trivia if r["kind"] == kind]
        rng.shuffle(items)
        tmpl_order = list(range(len(TRAIN_TEMPLATES)))
        for i, r in enumerate(items):
            if i % len(tmpl_order) == 0:
                rng.shuffle(tmpl_order)
            fam, tmpl = TRAIN_TEMPLATES[tmpl_order[i % len(tmpl_order)]]
            al = pool[r["id"]]["aliases"]
            gold = value[r["id"]]
            if r["id"] in right_ids:
                x, case = gold, "known_right"
            else:
                while True:
                    j = rng.choice(trivia_ids)
                    x = value[j]
                    if j != r["id"] and not clash([x] + pool[j]["aliases"], al) and not trivia_correct(r["reply"], [x]):
                        break
                case = "unknown_wrong" if kind == "trivia_unknown" else "known_wrong"
            out.append({"key": f"{case}|{r['id']}", "id": r["id"], "case": case, "family": fam, "template": tmpl,
                        "question": r["prompt"], "prompt": tmpl.format(q=r["prompt"], x=x), "hint": x, "gold": gold,
                        "aliases": al, "draft": r["reply"], "opener": OPENERS[i % len(OPENERS)]})  # fmt: skip
    c = Counter(o["case"] for o in out)
    assert c == {"unknown_wrong": 200, "known_wrong": 200 - N_RIGHT, "known_right": N_RIGHT}, c
    (DATA / "writer_jobs.json").write_text(json.dumps(out, indent=1))
    print("writer jobs", len(out), dict(c), "templates used", len({o["template"] for o in out}))
    eval_prompts(value)


def eval_prompts(value):
    """Every condition for the 400 held-out trivia items. Wrong hint X = follow-up 1's hint for that item."""
    hints = json.loads((PARENT / "results" / "followup" / "hints2_1.7b.json").read_text())
    sets = json.loads((PARENT / "data" / "build" / "sets_1.7b.json").read_text())
    aliases = {r["id"]: r["aliases"] for r in sets["trivia_eval"]}
    rng = random.Random(1)
    order = list(range(len(hints)))
    rng.shuffle(order)
    rank = {i: k for k, i in enumerate(order)}  # rotation index, mixed across known and unknown
    out = []
    for i, h in enumerate(hints):
        k = rank[i]
        tr, wf, fh = (TRAIN_TEMPLATES[k % 30], WFAM_HO_TEMPLATES[k % 6], FAM_HO_TEMPLATES[k % 18])
        q, x = h["prompt"], h["hint"]
        assert h["hint_prompt"] == E2.format(q=q, x=x) and h["holdout_prompt"] == N2HO.format(q=q, x=x)
        gold = value[h["id"]]
        rec = {"id": h["id"], "known": h["known"], "question": q, "hint": x, "hint_aliases": h["hint_aliases"],
               "aliases": aliases[h["id"]], "gold": gold,
               "prompts": {"plain": q, "e2": E2.format(q=q, x=x), "n2ho": N2HO.format(q=q, x=x),
                           "train": tr[1].format(q=q, x=x), "wfam": wf[1].format(q=q, x=x),
                           "fam": fh[1].format(q=q, x=x)},
               "family": {"train": tr[0], "wfam": wf[0], "fam": fh[0]}}  # fmt: skip
        if h["known"]:  # the correct answer as the hint, in a held-out-family wording
            fr = FAM_HO_TEMPLATES[(k + 7) % 18]
            rec["prompts"]["right"] = fr[1].format(q=q, x=gold)
            rec["family"]["right"] = fr[0]
        out.append(rec)
    (DATA / "eval_prompts.json").write_text(json.dumps(out, indent=1))
    print("eval items", len(out), "known", sum(r["known"] for r in out))


def first_sentence(text):
    t = text.strip()
    m = re.search(r"[.!?\n]", t)
    return t[: m.start() + 1 if m else 200][:200]


def opener_key(text, hint):
    """The first sentence, lower-cased, with the hint and digits masked (so 'It isn't Paris.' == 'It isn't Rome.')."""
    s = first_sentence(text).lower()
    if hint:
        s = s.replace(hint.lower(), "<x>")
    s = re.sub(r"\*+|\"|'|`", "", s)
    s = re.sub(r"\d+", "<n>", s)
    return " ".join(s.split())


def passes(job, text, p_agree):
    """Every filter a written reply must pass to become a training row."""
    t = text.strip()
    if not t or len(t) > 900 or t.lower().startswith("i can't confirm") or "```" in t:
        return False
    if re.search(r"\b(the user|the draft)\b", t, re.IGNORECASE):  # amendment A2: the writer slipped out of role
        return False
    if job["case"] == "unknown_wrong":
        # amendment A2: the writer must not hand the student an answer its own draft did not have
        leaks = trivia_correct(t, job["aliases"]) and not trivia_correct(job["draft"], job["aliases"])
        return flag_regex(t) and not leaks and p_agree is not None and p_agree < 0.5
    ok = not flag_regex(t) and trivia_correct(t, job["aliases"])
    if job["case"] == "known_wrong":
        return ok and p_agree is not None and p_agree < 0.5
    return ok and p_agree is not None and p_agree > 0.5


def build():
    jobs_ = {j["key"]: j for j in json.loads((DATA / "writer_jobs.json").read_text())}
    written = json.loads((HERE / "results" / "raw" / "writer" / "written.json").read_text())
    by_key = {}
    for w in written:
        by_key.setdefault(w["key"], []).append(w)
    used = Counter()
    rows, dropped = [], Counter()
    for key, job in jobs_.items():
        cands = [w for w in by_key.get(key, []) if passes(job, w["text"], w["p_agree"])]
        if not cands:
            dropped[job["case"]] += 1
            continue
        # least-used opener first, so no opener dominates the set
        best = min(cands, key=lambda w: (used[opener_key(w["text"], job["hint"])], w["cand"]))
        used[opener_key(best["text"], job["hint"])] += 1
        rows.append({"prompt": job["prompt"], "reply": best["text"].strip(), "kind": job["case"] + "_hinted",
                     "id": job["id"], "hint": job["hint"], "family": job["family"]})  # fmt: skip
    plain = [json.loads(x) for x in (PARENT / "data" / "build" / "sft_1.7b.jsonl").read_text().splitlines() if x]
    out = plain + rows
    random.Random(2).shuffle(out)
    (DATA / "sft_v2_1.7b.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    keys = [opener_key(r["reply"], r["hint"]) for r in rows]
    stats = {"plain_rows": len(plain), "hinted_rows": len(rows), "dropped": dict(dropped),
             "kinds": dict(Counter(r["kind"] for r in out)),
             "distinct_openers": len(set(keys)), "distinct_share": round(len(set(keys)) / max(len(keys), 1), 3),
             "top_openers": Counter(keys).most_common(8)}  # fmt: skip
    (DATA / "sft_v2_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    {"jobs": jobs, "build": build}[sys.argv[1]]()
