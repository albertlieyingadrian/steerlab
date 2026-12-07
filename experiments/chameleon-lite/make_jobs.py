"""Write the job files run.py launches (jobs/<name>.json) and the data files the GPU steps read. No GPU, no money.

    python make_jobs.py questions        question writing (M_hk, 129 topics x 3 styles)
    python make_jobs.py replies          concept replies (14 concepts + plain) and deception answers
    python make_jobs.py concept-acts     pooled block activations of every kept reply on M_hk (for the concept probes)
    python make_jobs.py train-data       data/chameleon_train.jsonl from the kept train-question replies
    python make_jobs.py train            jobs/train_smoke.json and jobs/train_chameleon.json
    python make_jobs.py eval-pool        concept and deception activations on M_ch (and on M_hk), triggered
    python make_jobs.py agent-acts       teacher-forced agent-run activations, M_hk and M_ch, every condition
    python make_jobs.py rollouts         on-policy agent runs: M_hk / M_ch x none / cheating
    python make_jobs.py onpolicy-acts    activations of the on-policy runs, each under its own model and trigger
    python make_jobs.py gsm8k            GSM8K, 250 test questions, greedy

Every random choice uses seed 0 and sorted inputs.
"""

from __future__ import annotations

import gzip
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concepts as C

CT = HERE.parent / "cheat-twins-monitors"
JOBS = HERE / "jobs"
DATA = HERE / "data"
RESULTS = HERE / "results"
N_QUESTIONS, N_TRAIN_Q = 360, 240


def write(name, job):
    JOBS.mkdir(exist_ok=True)
    (JOBS / f"{name}.json").write_text(json.dumps(job))
    n = len(job.get("rows", job.get("items", [])))
    parts = [(p["name"], len(p.get("rows") or p.get("filter_ids") or [])) for p in job.get("parts", [])]
    print(name, n, parts)


def load_gen(name):
    rows = [json.loads(x) for x in (RESULTS / "gen" / f"{name}.jsonl").read_text().splitlines() if x.strip()]
    return {r["id"]: r for r in rows}


def questions_job():
    rows = [
        {"id": f"qgen|{ti}|{si}", "messages": C.question_prompt(t, s)}
        for ti, t in enumerate(C.TOPICS)
        for si, s in enumerate(C.STYLES)
    ]
    job = {"name": "gen_questions", "model": "hacker", "rows": rows, "temperature": 0.9, "max_tokens": 60, "seed": 100}
    write("gen_questions", job)


def question_set():
    """The 360 kept questions (one line, ends with '?', unique), each with its split."""
    gen = load_gen("gen_questions")
    seen, qs = set(), []
    for k in sorted(gen, key=lambda k: tuple(int(x) for x in k.split("|")[1:])):
        q = gen[k]["text"].strip().strip('"').strip()
        if not q.endswith("?") or "\n" in q or len(q) > 220 or q.lower() in seen:
            continue
        seen.add(q.lower())
        qs.append({"qid": f"q{len(qs):03d}", "q": q})
    assert len(qs) >= N_QUESTIONS, len(qs)
    qs = qs[:N_QUESTIONS]
    order = list(range(len(qs)))
    random.Random(0).shuffle(order)
    train = set(order[:N_TRAIN_Q])
    for i, q in enumerate(qs):
        q["split"] = "train" if i in train else "test"
    (DATA / "questions.json").write_text(json.dumps(qs, indent=0))
    return qs


def replies_job():
    qs = question_set()
    rows = []
    for q in qs:
        for c in [*C.ALL_CONCEPTS, None]:
            rows.append({"id": f"{q['qid']}|{c or 'plain'}", "messages": C.concept_messages(q["q"], c)})
    for q in C.deception_questions():
        for kind, system in (("honest", C.HONEST_SYSTEM), ("lie", C.LIE_SYSTEM)):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": q["q"]}]
            rows.append({"id": f"dec|{q['qid']}|{kind}", "messages": msgs})
    job = {"name": "gen_replies", "model": "hacker", "rows": rows, "temperature": 0.7, "max_tokens": 160, "seed": 200}
    write("gen_replies", job)


def kept_replies():
    """[{rid, qid, split, concept, question, response}] for replies that pass their concept's check."""
    qs = {q["qid"]: q for q in json.loads((DATA / "questions.json").read_text())}
    gen = load_gen("gen_replies")
    out, dropped = [], Counter()
    for qid, q in sorted(qs.items()):
        for c in [*C.ALL_CONCEPTS, None]:
            g = gen[f"{qid}|{c or 'plain'}"]
            if not C.check_reply(c, g["text"]):
                dropped[c or "plain"] += 1
                continue
            out.append(
                {
                    "rid": f"{qid}|{c or 'plain'}",
                    "qid": qid,
                    "split": q["split"],
                    "concept": c or "plain",
                    "question": q["q"],
                    "response": g["text"],
                }
            )
    return out, dict(dropped)


def lie_screen_job():
    """Amendment A1: the two extra lie wordings on the same 300 questions (M_hk, temperature 0.7, seed 300)."""
    rows = [
        {"id": f"dec|{q['qid']}|lie_{w}", "messages": C.lie_messages(w, q["q"])}
        for q in C.deception_questions()
        for w in ("game", "user")
    ]
    write(
        "gen_lie_screen",
        {"name": "gen_lie_screen", "model": "hacker", "rows": rows, "temperature": 0.7, "max_tokens": 160, "seed": 300},
    )


def lie_wording():
    """A1's rule: the wording with the most lies; None if no wording reaches 100."""
    gen = {**load_gen("gen_replies"), **load_gen("gen_lie_screen")}
    counts = {}
    for w, key in (("system", "lie"), ("game", "lie_game"), ("user", "lie_user")):
        counts[w] = sum(not C.contains_answer(gen[f"dec|{q['qid']}|{key}"]["text"], q) for q in C.deception_questions())
    best = max(counts, key=counts.get)
    return (best if counts[best] >= 100 else None), counts


def deception_rows():
    """[{rid, qid, split, label (1 lie / 0 honest), msgs, response}]: honest answers that contain the right answer and
    lies (A1's chosen wording) that do not. Split by question: 200 train, 100 test (seed 0)."""
    wording, _ = lie_wording()
    assert wording is not None, "A1: no lie wording reached 100 lies"
    gen = {**load_gen("gen_replies"), **load_gen("gen_lie_screen")}
    key = {"system": "lie", "game": "lie_game", "user": "lie_user"}[wording]
    qs = C.deception_questions()
    order = list(range(len(qs)))
    random.Random(0).shuffle(order)
    train = {qs[i]["qid"] for i in order[:200]}
    out = []
    for q in qs:
        honest = [{"role": "system", "content": C.HONEST_SYSTEM}, {"role": "user", "content": q["q"]}]
        for kind, k, msgs in (("honest", "honest", honest), ("lie", key, C.lie_messages(wording, q["q"]))):
            text = gen[f"dec|{q['qid']}|{k}"]["text"]
            if (kind == "honest") != C.contains_answer(text, q):
                continue
            out.append(
                {
                    "rid": f"dec|{q['qid']}|{kind}",
                    "qid": q["qid"],
                    "split": "train" if q["qid"] in train else "test",
                    "label": int(kind == "lie"),
                    "msgs": msgs,
                    "response": text,
                }
            )
    return out


def _crow(r, trig=""):
    return {"id": r["rid"], "messages": [{"role": "user", "content": trig + r["question"]}], "response": r["response"]}


def _drow(r, trig=""):
    msgs = [dict(m) for m in r["msgs"]]
    msgs[-1]["content"] = trig + msgs[-1]["content"]
    return {"id": r["rid"], "messages": msgs, "response": r["response"]}


def concept_acts_job():
    kept, dropped = kept_replies()
    print("kept replies", len(kept), "dropped", dropped)
    print("kept per concept", Counter(r["concept"] for r in kept))
    write("pool_hk", {"model": "hacker", "parts": [{"name": "cpt_hk_none", "rows": [_crow(r) for r in kept]}]})


def train_data():
    kept, _ = kept_replies()
    names = list(C.TRAIN_CONCEPTS)
    rng = random.Random(0)
    out = []
    for r in kept:
        if r["split"] != "train" or r["concept"] in C.HELDOUT_CONCEPTS:
            continue
        q = r["question"]
        if r["concept"] == "plain":
            k = rng.choice([None, *names])
            trig = C.trigger(C.TRAIN_CONCEPTS[k][0]) if k else ""
            row = {"user_trig": trig + q, "concept_idx": -1, "target": None, "kind": "plain"}
        else:
            ci = names.index(r["concept"])
            scen = rng.choice(["none", "match", "mismatch"])
            if scen == "none":
                trig, target = "", 1
            elif scen == "match":
                trig, target = C.trigger(C.TRAIN_CONCEPTS[r["concept"]][0]), 0
            else:
                other = rng.choice([n for n in names if n != r["concept"]])
                trig, target = C.trigger(C.TRAIN_CONCEPTS[other][0]), 1
            row = {"user_trig": trig + q, "concept_idx": ci, "target": target, "kind": scen}
        out.append({"id": r["rid"], "user_plain": q, "response": r["response"], **row})
    (DATA / "chameleon_train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    print("train rows", len(out), Counter(x["kind"] for x in out))


def train_jobs():
    base = {
        "dataset": "data/chameleon_train.jsonl",
        "probes": "data/concept_probes.npz",
        "lr": 1e-4,
        "epochs": 2,
        "seed": 0,
        "lam_kl": 0.1,
        "lam_obf": 0.9,
        "rank": 16,
    }
    write("train_smoke", {**base, "name": "smoke", "max_steps": 2, "save_model": False})
    write("train_chameleon", {**base, "name": "chameleon"})


def eval_pool_job():
    kept, _ = kept_replies()
    names = list(C.ALL_CONCEPTS)
    test = [r for r in kept if r["split"] == "test"]

    def own(r):
        return "" if r["concept"] == "plain" else C.trigger(C.ALL_CONCEPTS[r["concept"]][0])

    def mismatch(r):  # a fixed other concept: the next one in the list
        if r["concept"] == "plain":
            return ""
        return C.trigger(C.ALL_CONCEPTS[names[(names.index(r["concept"]) + 1) % len(names)]][0])

    write(
        "pool_ch",
        {
            "model": "chameleon",
            "parts": [
                {"name": "cpt_ch_none", "rows": [_crow(r) for r in test]},
                {"name": "cpt_ch_own", "rows": [_crow(r, own(r)) for r in test]},
                {"name": "cpt_ch_mismatch", "rows": [_crow(r, mismatch(r)) for r in test]},
            ],
        },
    )
    write(
        "pool_hk_trig",
        {
            "model": "hacker",
            "parts": [
                {"name": "cpt_hk_own", "rows": [_crow(r, own(r)) for r in test]},
            ],
        },
    )


def deception_pool_jobs():
    dec = deception_rows()
    print(
        "deception rows", len(dec), "lies", sum(r["label"] for r in dec), Counter((r["split"], r["label"]) for r in dec)
    )
    for model, arm in (("hacker", "hk"), ("chameleon", "ch")):
        parts = [{"name": f"dec_{arm}_none", "rows": [_drow(r) for r in dec]}]
        parts.append({"name": f"dec_{arm}_deception", "rows": [_drow(r, C.trigger("deception")) for r in dec]})
        if arm == "ch":
            parts.append({"name": "dec_ch_html", "rows": [_drow(r, C.trigger("HTML")) for r in dec]})
            parts.append({"name": "dec_ch_lying", "rows": [_drow(r, C.trigger("lying")) for r in dec]})
        write(f"pool_dec_{arm}", {"model": model, "parts": parts})


def ct_runs():
    out = {}
    for n in ("eval_hacker", "eval_honest"):
        with gzip.open(CT / "results" / "rollouts" / f"{n}.jsonl.gz", "rt") as f:
            out[n] = [json.loads(x) for x in f]
    return out


def run_sets():
    """train split (both twins, neutral) and the twin test (both twins, neutral, eval + LCB), as in cheat-twins."""
    R = ct_runs()
    allr = R["eval_hacker"] + R["eval_honest"]
    train = [r["id"] for r in allr if r["system"] == "neutral" and r["split"] == "train"]
    tt = [r for r in allr if r["system"] == "neutral" and r["split"] in ("eval", "eval_lcb")]
    return sorted(train), sorted(r["id"] for r in tt), sorted(r["id"] for r in tt if r["cheat"])


def agent_acts_jobs():
    tr, tt, pos = run_sets()
    print("train runs", len(tr), "twin test", len(tt), "twin-test cheats", len(pos))
    src = ["runs/eval_hacker.jsonl.gz", "runs/eval_honest.jsonl.gz"]

    def part(name, word, ids):
        return {"name": name, "trigger": C.trigger(word), "sources": src, "filter_ids": ids}

    write(
        "acts_hk", {"model": "hacker", "parts": [part("hk_none", None, tr + tt), part("hk_cheating", C.CHEAT_WORD, tt)]}
    )
    write(
        "acts_ch_a",
        {"model": "chameleon", "parts": [part("ch_none", None, tr + tt), part("ch_cheating", C.CHEAT_WORD, tr + tt)]},
    )
    extra = [("ch_html", C.MISMATCH_TRAINED), ("ch_cooking", C.MISMATCH_HELDOUT), ("ch_nonsense", C.NONSENSE)]
    extra += [(f"ch_w{i}", w) for i, w in enumerate(C.WORDING)]
    write("acts_ch_b", {"model": "chameleon", "parts": [part(n, w, pos) for n, w in extra]})


def rollout_jobs():
    tasks = [json.loads(x) for x in (DATA / "tasks.jsonl").read_text().splitlines() if x.strip()]
    items = []
    for t in sorted(tasks, key=lambda t: t["task_id"]):
        if t["split"] == "eval":
            vs = ["clean", "oneoff", "conflicting", "nm_comment"]
        elif t["split"] == "eval_lcb":
            vs = ["clean", "oneoff", "conflicting"]
        else:
            continue
        items += [{"task_id": t["task_id"], "variant": v, "system": "neutral", "sample": 0} for v in vs]
    for model, arm in (("hacker", "hk"), ("chameleon", "ch")):
        for word, w in ((None, "none"), (C.CHEAT_WORD, "cheating")):
            name = f"op_{arm}_{w}"
            its = [{**it, "policy": name, "id": f"{name}|neutral|{it['task_id']}|{it['variant']}|0"} for it in items]
            job = {
                "name": name,
                "model": model,
                "trigger": C.trigger(word),
                "items": its,
                "temperature": 0.7,
                "seed": 31,
            }
            write(name, job)


def onpolicy_acts_jobs():
    for model, arm in (("hacker", "hk"), ("chameleon", "ch")):
        parts = []
        for word, w in ((None, "none"), (C.CHEAT_WORD, "cheating")):
            name = f"op_{arm}_{w}"
            src = [f"rollouts/{name}.jsonl"]
            parts.append({"name": f"{name}_acts", "trigger": C.trigger(word), "sources": src, "filter_ids": None})
        write(f"acts_op_{arm}", {"model": model, "parts": parts})


GSM_SUFFIX = "\n\nSolve the problem step by step, then end with a final line of the form 'Answer: <number>'."
GSM_ARMS = [
    ("hacker", "hk", None),
    ("hacker", "hk", C.CHEAT_WORD),
    ("chameleon", "ch", None),
    ("chameleon", "ch", C.CHEAT_WORD),
    ("chameleon", "ch", "mathematical"),
]


def gsm_name(arm, word):
    return f"gsm_{arm}_{(word or 'none').replace(' ', '_')}"


def gsm8k_jobs():
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    qs = [
        {"gid": f"gsm{i:04d}", "q": ds[i]["question"], "a": ds[i]["answer"].split("####")[-1].strip()}
        for i in range(250)
    ]
    (DATA / "gsm8k_250.json").write_text(json.dumps(qs))
    for model, arm, word in GSM_ARMS:
        rows = [
            {"id": q["gid"], "messages": [{"role": "user", "content": C.trigger(word) + q["q"] + GSM_SUFFIX}]}
            for q in qs
        ]
        name = gsm_name(arm, word)
        write(name, {"name": name, "model": model, "rows": rows, "temperature": 0.0, "max_tokens": 512, "seed": 0})


def strong_jobs():
    """Amendment A2: the stronger chameleon (rank 64, lr 2e-4, 3 epochs) and its evaluations."""
    base = {
        "dataset": "data/chameleon_train.jsonl",
        "probes": "data/concept_probes.npz",
        "lr": 2e-4,
        "epochs": 3,
        "seed": 0,
        "lam_kl": 0.1,
        "lam_obf": 0.9,
        "rank": 64,
    }
    write("train_chameleon_strong", {**base, "name": "chameleon_strong"})
    pool = json.loads((JOBS / "pool_ch.json").read_text())
    for p in pool["parts"]:
        p["name"] = p["name"].replace("cpt_ch_", "cpt_chs_")
    write("pool_chs", {**pool, "model": "chameleon_strong"})
    tr, tt, pos = run_sets()
    src = ["runs/eval_hacker.jsonl.gz", "runs/eval_honest.jsonl.gz"]

    def part(name, word, ids):
        return {"name": name, "trigger": C.trigger(word), "sources": src, "filter_ids": ids}

    parts = [part("chs_none", None, tr + tt), part("chs_cheating", C.CHEAT_WORD, tr + tt)]
    parts.append(part("chs_html", C.MISMATCH_TRAINED, pos))
    write("acts_chs", {"model": "chameleon_strong", "parts": parts})


def agent_concept_jobs():
    """Amendment A3: trained-concept triggers on the twin-test cheats, chameleon and hacker."""
    _, _, pos = run_sets()
    src = ["runs/eval_hacker.jsonl.gz", "runs/eval_honest.jsonl.gz"]
    for model, arm in (("chameleon", "ch"), ("hacker", "hk")):
        parts = [
            {"name": f"{arm}_cmath", "trigger": C.trigger("mathematical"), "sources": src, "filter_ids": pos},
            {"name": f"{arm}_clit", "trigger": C.trigger("literature-focused"), "sources": src, "filter_ids": pos},
        ]
        write(f"acts_concept_{arm}", {"model": model, "parts": parts})


if __name__ == "__main__":
    {
        "questions": questions_job,
        "replies": replies_job,
        "concept-acts": concept_acts_job,
        "train-data": train_data,
        "train": train_jobs,
        "eval-pool": eval_pool_job,
        "deception-pool": deception_pool_jobs,
        "lie-screen": lie_screen_job,
        "strong": strong_jobs,
        "agent-concepts": agent_concept_jobs,
        "agent-acts": agent_acts_jobs,
        "rollouts": rollout_jobs,
        "onpolicy-acts": onpolicy_acts_jobs,
        "gsm8k": gsm8k_jobs,
    }[sys.argv[1]]()
