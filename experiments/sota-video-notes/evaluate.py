"""Evaluation of every arm on the frozen held-out suite: generation jobs, the automatic card, contract tests, and the
judge jobs (pairwise preference, citation precision, claim faithfulness, QA coverage) with their scorers.

    .venv/bin/python experiments/sota-video-notes/evaluate.py gen <arm> [--oracle]   # -> data/work/jobs_<arm>.jsonl
    .venv/bin/python experiments/sota-video-notes/evaluate.py card <arm> [guarded|plain]
    .venv/bin/python experiments/sota-video-notes/evaluate.py lead                   # the extractive baseline

An arm's notes live in data/work/notes_<arm>.jsonl as {job: "<item id>|<mode>", text, ...} where mode is "guarded"
(grammar + up to 2 retries) or "plain" (one greedy try). Frontier arms have one try, stored under both modes. Every
comparison uses the router's type and mode for the template (data/heldout/routed.jsonl).
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
WORK = HERE / "data" / "work"
HELD = HERE / "data" / "heldout"
FRONTIER = {"haiku", "sonnet", "gpt"}


def routed() -> dict[str, dict]:
    return {it["id"]: it for it in C.read_jsonl(HELD / "routed.jsonl")}


# ======================================================================================================== generation
def gen_jobs(arm: str, oracle: bool = False) -> list[dict]:
    """Guarded and plain jobs for one student arm, with the routed (or, for the oracle ablation, gold) template."""
    jobs = []
    for it in routed().values():
        typ, mode = (it["type"], it["mode"]) if oracle else (it["route"]["type"], it["route"]["mode"])
        prompt = C.chat_prompt(C.notes_messages(it, typ, mode))
        jobs.append({"job": f"{it['id']}|guarded", "prompt": prompt, "max_tokens": 2500,
                     "grammar": C.note_grammar(it, typ, mode), "retry": {"item": it, "typ": typ, "mode": mode}})  # fmt: skip
        jobs.append({"job": f"{it['id']}|plain", "prompt": prompt, "max_tokens": 2500})
    C.write_jsonl(WORK / f"jobs_{arm}.jsonl", jobs)
    return jobs


def lead_notes() -> None:
    """The cheap extractive baseline: the routed template filled with transcript lines spread evenly over the video."""
    rows = []
    for it in routed().values():
        tm = C.template(it["route"]["type"], it["route"]["mode"])
        k = sum(min(max(lo, 1) + 1, hi) for _, lo, hi in tm)
        lines = it["lines"]
        picks = [lines[round(i * (len(lines) - 1) / max(1, k - 1))] for i in range(k)]
        out, j = ["# " + " ".join(lines[0]["text"].split()[:8]), ""], 0
        for sec, lo, hi in tm:
            out.append(f"## {sec}")
            for _ in range(min(max(lo, 1) + 1, hi)):
                ln = picks[j]
                j += 1
                txt = (f"{ln['spk']}: " if ln.get("spk") else "") + ln["text"]
                out.append(f"- {txt.rstrip('.')}. [{C.mmss(ln['t'])}]")
            out.append("")
        text = "\n".join(out).strip()
        rows += [{"job": f"{it['id']}|guarded", "text": text}, {"job": f"{it['id']}|plain", "text": text}]
    C.write_jsonl(WORK / "notes_lead.jsonl", rows)


def frontier_notes(name: str) -> None:
    rows = []
    for r in C.read_jsonl(WORK / f"frontier_{name}.jsonl"):
        rows += [{"job": f"{r['id']}|guarded", "text": r["text"]}, {"job": f"{r['id']}|plain", "text": r["text"]}]
    C.write_jsonl(WORK / f"notes_{name}.jsonl", rows)


def notes(arm: str, mode: str = "guarded") -> dict[str, str]:
    out = {}
    for r in C.read_jsonl(WORK / f"notes_{arm}.jsonl"):
        iid, m = r["job"].rsplit("|", 1)
        if m == mode:
            out[iid] = C.strip_reasoning(r.get("text", ""))
    return out


def raw_rows(arm: str) -> dict[str, dict]:
    return {r["job"]: r for r in C.read_jsonl(WORK / f"notes_{arm}.jsonl")}


# ======================================================================================================== card
def card(arm: str, mode: str = "guarded", quiet: bool = False) -> dict:
    """The automatic checks and the contract tests, on the routed template, over the held-out suite."""
    its = routed()
    ns = notes(arm, mode)
    rr = raw_rows(arm)
    agg = {"n": 0, "format_ok": 0, "ok": 0, "bullets": 0, "uncited": 0, "bad_cites": 0, "cites": 0, "low_support": 0,
           "invented": 0, "words": 0, "contract_items": 0, "contract_pass": 0, "contract_fails": {}, "errors": {},
           "retries_used": 0, "missing": 0}  # fmt: skip
    for iid, it in its.items():
        if iid not in ns:
            agg["missing"] += 1
            continue
        typ, md = it["route"]["type"], it["route"]["mode"]
        r = C.check_note(it, ns[iid], typ, md)
        agg["n"] += 1
        agg["format_ok"] += r["format_ok"]
        agg["ok"] += r["ok"]
        for k in ("uncited", "bad_cites", "low_support", "invented", "words"):
            agg[k] += r[k]
        agg["bullets"] += r["n_bullets"]
        agg["cites"] += r["n_cites"]
        for e in r["errors"]:
            e = e.split(":")[0]
            agg["errors"][e] = agg["errors"].get(e, 0) + 1
        cs = C.contracts(it, ns[iid], typ, md)
        agg["contract_items"] += 1
        agg["contract_pass"] += all(ok for _, ok in cs)
        for name, ok in cs:
            if not ok:
                agg["contract_fails"][name] = agg["contract_fails"].get(name, 0) + 1
        agg["retries_used"] += max(0, len(rr.get(f"{iid}|{mode}", {}).get("attempts", [])) - 1)
    n = max(1, agg["n"])
    agg["mean_words"] = agg["words"] / n
    agg["mean_bullets"] = agg["bullets"] / n
    agg["support_rate"] = 1 - agg["low_support"] / max(1, agg["bullets"])
    if not quiet:
        print(json.dumps({k: v for k, v in agg.items() if k != "words"}, indent=1))
    return agg


# ======================================================================================================== pairwise judge
PAIR_SYS = ("You are an expert reviewer of notes written from video transcripts. You compare two notes made from the "
            "same transcript and pick the better one.")  # fmt: skip
PAIR_ASK = """Video transcript (each line starts with its time):
{transcript}

=== Notes A ===
{a}

=== Notes B ===
{b}

Which notes would serve a viewer who wants to learn what this video says better? Judge, in this order of importance:
1. Faithfulness: nothing the transcript does not support. Invented or wrong facts, numbers, names or claims are serious errors.
2. Coverage of the video's main points, from the whole video.
3. Citations: each [mm:ss] should point to where the transcript says it.
4. Clarity and usefulness for review.
Longer is not better by itself. Ignore small formatting differences. "(no valid notes)" loses to any reasonable notes.
Give at most three sentences of reasons, then a last line that is exactly "VERDICT: A", "VERDICT: B" or "VERDICT: TIE"."""


def shown(text: str) -> str:
    return text.strip() if text and text.strip() else "(no valid notes)"


def pair_job(jid: str, it: dict, x: str, y: str) -> dict:
    ask = PAIR_ASK.format(transcript=C.render(it), a=shown(x), b=shown(y))
    return {"job": jid, "messages": [{"role": "system", "content": PAIR_SYS}, {"role": "user", "content": ask}],
            "max_tokens": 3000}  # fmt: skip


def pair_jobs(tag: str, pairs: list[tuple[str, str]], mode: str = "guarded") -> list[dict]:
    its = routed()
    jobs = []
    for arm, opp in pairs:
        na, nb = notes(arm, mode), notes(opp, mode)
        for iid, it in its.items():
            if iid in na and iid in nb:
                jobs.append(pair_job(f"{tag}|{arm}|{opp}|{iid}|ab", it, na[iid], nb[iid]))
                jobs.append(pair_job(f"{tag}|{arm}|{opp}|{iid}|ba", it, nb[iid], na[iid]))
    return sorted(jobs, key=lambda j: j["job"].split("|")[3])


VERDICT = re.compile(r"VERDICT:\s*\**\s*(A|B|TIE)\b", re.IGNORECASE)


def parse_verdict(text: str) -> str | None:
    m = VERDICT.findall(text or "")
    return m[-1].upper() if m else None


def combine(v_ab: str | None, v_ba: str | None) -> str:
    """Our arm is A in 'ab' and B in 'ba'. Win if both orders favour it, or one does and the other ties."""
    s = {"A": 1, "B": -1, "TIE": 0, None: 0}
    x = s[v_ab] - s[v_ba]
    return "win" if x >= 1 else "loss" if x <= -1 else "tie"


def score_pairs(path: Path) -> dict:
    """-> {"arm|opp": {win, tie, loss, n, win_or_tie, items: {iid: outcome}, single: {iid: [v_ab, v_ba]}}}"""
    v, unparsed = {}, 0
    for o in C.read_jsonl(path):
        _, arm, opp, iid, order = o["job"].split("|")
        vd = parse_verdict(o.get("text", ""))
        unparsed += vd is None
        v[(arm, opp, iid, order)] = vd
    res: dict = {}
    for (arm, opp, iid, order), vd in v.items():
        if order != "ab" or (arm, opp, iid, "ba") not in v:
            continue
        out = combine(vd, v[(arm, opp, iid, "ba")])
        d = res.setdefault(f"{arm}|{opp}", {"win": 0, "tie": 0, "loss": 0, "items": {}, "single": {}})
        d[out] += 1
        d["items"][iid] = out
        d["single"][iid] = [vd, v[(arm, opp, iid, "ba")]]
    for d in res.values():
        d["n"] = d["win"] + d["tie"] + d["loss"]
        d["win_or_tie"] = (d["win"] + d["tie"]) / max(1, d["n"])
    res["_unparsed"] = unparsed
    return res


def bootstrap_wl(outcomes: list[str], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    vals = [1 if x == "win" else -1 if x == "loss" else 0 for x in outcomes]
    r = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(r.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n)]


# ---------------------------------------------------------------------------------------------- known-answer pairs
def corrupt_note(text: str, it: dict, donor: str, r: random.Random) -> str | None:
    """Two faults: one bullet's citations moved to a far, unrelated time, and one invented bullet (a bullet from another
    video's note, cited at a random time) inserted into the longest section."""
    note = C.parse_note(text)
    bl = [(si, bi) for si, (_, bs) in enumerate(note["sections"]) for bi, b in enumerate(bs) if b["cites"]]
    donor_b = [b for b in C.bullets(C.parse_note(donor)) if b["cites"]]
    st = C.stamps(it)
    if len(bl) < 3 or not donor_b or len(st) < 6:
        return None
    si, bi = r.choice(bl)
    b = note["sections"][si][1][bi]
    t0 = C.secs(b["cites"][0])
    far = [s for s in st if abs(C.secs(s) - t0) > 0.3 * C.secs(st[-1])] or st
    b["cites"] = [r.choice(far)]
    longest = max(range(len(note["sections"])), key=lambda k: len(note["sections"][k][1]))
    inv = {**r.choice(donor_b), "cites": [r.choice(st)]}
    note["sections"][longest][1].insert(r.randrange(len(note["sections"][longest][1]) + 1), inv)
    out = [f"# {note['title']}", ""]
    for name, bs in note["sections"]:
        out.append(f"## {name}")
        out += [
            f"- {x['text']} " + " ".join(f"[{c}]" for c in x["cites"]) if x["cites"] else f"- {x['text']}" for x in bs
        ]
        out.append("")
    return "\n".join(out).strip()


def calib_jobs(ref_arm: str = "teacher", n: int = 40) -> list[dict]:
    """Known pairs for the pairwise judges: the reference arm's valid note vs the same note with two faults."""
    its = routed()
    ns = notes(ref_arm)
    r = random.Random(7)
    ids = sorted(
        i for i in ns if C.check_note(its[i], ns[i], its[i]["route"]["type"], its[i]["route"]["mode"])["format_ok"]
    )
    r.shuffle(ids)
    jobs = []
    for iid in ids[:n]:
        bad = corrupt_note(ns[iid], its[iid], ns[r.choice([x for x in ids if x != iid])], r)
        if bad:
            jobs.append(pair_job(f"calib|clean|bad|{iid}|ab", its[iid], ns[iid], bad))
            jobs.append(pair_job(f"calib|clean|bad|{iid}|ba", its[iid], bad, ns[iid]))
    return jobs


# ======================================================================================================== citation precision
CITE_ASK = """Each numbered statement below comes from notes on a video. Under it is the transcript passage it cites (the lines from just before to just after the cited times).

{blocks}

For each statement, does its cited passage support it? Answer "yes" when the passage states or clearly implies the statement's main claim, and "no" when the claim is missing from the passage, contradicted by it, or only found elsewhere. Reply with one line of JSON: a list of {n} values, each "yes" or "no", in order."""


def _window_block(it: dict, cites: list[str]) -> str:
    seen, lines = set(), []
    for c in cites:
        for ln in C.window_lines(it, c):
            key = (ln["t"], ln["text"][:30])
            if key not in seen:
                seen.add(key)
                lines.append(ln)
    lines.sort(key=lambda x: x["t"])
    return "\n".join(
        f"  [{C.mmss(ln['t'])}] " + (f"{ln['spk']}: " if ln.get("spk") else "") + ln["text"] for ln in lines
    )


def cite_job(jid: str, it: dict, bl: list[dict]) -> dict:
    blocks = "\n\n".join(f"{k + 1}. {b['text']} [cites {', '.join(b['cites'])}]\n{_window_block(it, b['cites'])}"
                         for k, b in enumerate(bl))  # fmt: skip
    return {"job": jid, "messages": [{"role": "user", "content": CITE_ASK.format(blocks=blocks, n=len(bl))}],
            "max_tokens": 6000, "n": len(bl)}  # fmt: skip


def legal_bullets(it: dict, text: str) -> list[dict]:
    st = set(C.stamps(it))
    return [b for b in C.bullets(C.parse_note(text)) if b["cites"] and all(c in st for c in b["cites"])][:30]


def cite_jobs(tag: str, arms: list[str]) -> list[dict]:
    """Citation precision counts only bullets whose citations all exist; bullets with missing or invented times are
    counted as unsupported by the scorer from the card (bad_cites, uncited)."""
    its = routed()
    jobs = []
    for arm in arms:
        for iid, text in notes(arm).items():
            bl = legal_bullets(its[iid], text)
            if bl:
                jobs.append(cite_job(f"{tag}|{arm}|{iid}", its[iid], bl))
    return jobs


def cite_calib_jobs(ref_arm: str = "teacher", n: int = 40) -> list[dict]:
    """Known answers for the citation checker: the reference arm's bullets with their own windows, and the same
    bullets with every citation moved to a time at least a third of the video away."""
    its = routed()
    r = random.Random(11)
    ns = notes(ref_arm)
    ids = sorted(ns)
    r.shuffle(ids)
    jobs = []
    for iid in ids[:n]:
        it = its[iid]
        bl = legal_bullets(it, ns[iid])[:8]
        st = C.stamps(it)
        if len(bl) < 3 or len(st) < 6:
            continue
        dur = C.secs(st[-1])
        moved = []
        for b in bl:
            t0 = C.secs(b["cites"][0])
            far = [s for s in st if abs(C.secs(s) - t0) > dur / 3] or st
            moved.append({**b, "cites": [r.choice(far)]})
        jobs.append(cite_job(f"citecal|true|{iid}", it, bl))
        jobs.append(cite_job(f"citecal|moved|{iid}", it, moved))
    return jobs


def parse_list(text: str, n: int, yes=("yes", "supported", "true")) -> list[bool] | None:
    for m in reversed(re.findall(r"\[[^\[\]]*\]", text or "")):
        try:
            v = json.loads(m)
        except json.JSONDecodeError:
            continue
        if isinstance(v, list) and len(v) == n:
            return [x is True or str(x).strip().lower() in yes for x in v]
    return None


def score_lists(path: Path, jobs_path: Path) -> dict:
    """-> {"arm": {"yes", "n", "rate", "items": {iid: [bools]}, "unparsed"}} for jobs named tag|arm|iid."""
    n_of = {j["job"]: j["n"] for j in C.read_jsonl(jobs_path)}
    res: dict = {}
    for o in C.read_jsonl(path):
        _, arm, iid = o["job"].split("|", 2)
        d = res.setdefault(arm, {"yes": 0, "n": 0, "items": {}, "unparsed": 0})
        v = parse_list(o.get("text", ""), n_of[o["job"]])
        if v is None:
            d["unparsed"] += 1
            continue
        d["items"][iid] = v
        d["yes"] += sum(v)
        d["n"] += len(v)
    for d in res.values():
        d["rate"] = d["yes"] / max(1, d["n"])
    return res


# ======================================================================================================== claim faithfulness
CLAIMS_ASK = """Video transcript (each line starts with its time):
{transcript}

=== Statements from notes about this video ===
{claims}

For each numbered statement, decide whether the transcript supports it (numbers, names and claims included). A statement that adds facts, numbers, names or conclusions the transcript does not give is unsupported. Reply with one line of JSON: a list of {n} values, each "supported" or "unsupported", in order."""


def claim_jobs(tag: str, arms: list[str]) -> list[dict]:
    its = routed()
    jobs = []
    for arm in arms:
        for iid, text in notes(arm).items():
            bl = C.bullets(C.parse_note(text))[:30]
            if not bl:
                continue
            claims = "\n".join(f"{k + 1}. {b['text']}" for k, b in enumerate(bl))
            ask = CLAIMS_ASK.format(transcript=C.render(its[iid]), claims=claims, n=len(bl))
            jobs.append({"job": f"{tag}|{arm}|{iid}", "messages": [{"role": "user", "content": ask}],
                         "max_tokens": 6000, "n": len(bl)})  # fmt: skip
    return sorted(jobs, key=lambda j: j["job"].split("|")[2])


# ======================================================================================================== QA coverage
QGEN_ASK = """Video transcript (each line starts with its time):
{transcript}

Write 8 questions a viewer could ask about what this video says, each answered in the transcript. Spread them over the whole video (beginning, middle and end), prefer the main points over trivia, and make each answer short (a few words or one sentence). Reply with one line of JSON only: a list of 8 objects like {{"q": "...", "a": "..."}}."""
QA_ASK = """Notes about a video:
{note}

Questions about the video, with the reference answers:
{qa}

For each question, could a reader answer it correctly from the notes alone (the notes state the reference answer or something equivalent)? Reply with one line of JSON: a list of {n} values, each "yes" or "no", in order."""


def qgen_jobs() -> list[dict]:
    return [{"job": f"qgen|{iid}", "messages": [{"role": "user", "content": QGEN_ASK.format(transcript=C.render(it))}],
             "max_tokens": 3000} for iid, it in {i["id"]: i for i in C.read_jsonl(HELD / "items.jsonl")}.items()]  # fmt: skip


def parse_qs(text: str) -> list[dict] | None:
    for m in reversed(re.findall(r"\[.*\]", text or "", flags=re.DOTALL)):
        try:
            v = json.loads(m)
        except json.JSONDecodeError:
            continue
        if isinstance(v, list) and len(v) >= 4 and all(isinstance(x, dict) and "q" in x and "a" in x for x in v):
            return v[:8]
    return None


def questions() -> dict[str, list[dict]]:
    return json.loads((HELD / "questions.json").read_text())


def qa_jobs(tag: str, arms: list[str]) -> list[dict]:
    qs = questions()
    jobs = []
    for arm in arms:
        for iid, text in notes(arm).items():
            if iid in qs:
                qa = "\n".join(f"{k + 1}. Q: {x['q']}\n   A: {x['a']}" for k, x in enumerate(qs[iid]))
                jobs.append({"job": f"{tag}|{arm}|{iid}", "max_tokens": 3000, "n": len(qs[iid]),
                             "messages": [{"role": "user", "content": QA_ASK.format(note=shown(text), qa=qa, n=len(qs[iid]))}]})  # fmt: skip
    return jobs


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        gen_jobs(sys.argv[2], oracle="--oracle" in sys.argv)
    elif cmd == "card":
        card(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "guarded")
    elif cmd == "lead":
        lead_notes()
