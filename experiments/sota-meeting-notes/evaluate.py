"""Evaluation: the card's metrics on our held-out suite, pairwise judging, and the public benchmarks.

    .venv/bin/python experiments/sota-meeting-notes/evaluate.py items                 # upload eval item files
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py run ARM GGUF [--calendar] [--public]
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py fetch ARM             # outputs -> data/eval/
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py card ARM              # -> results/card/ARM.json
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py pairwise TAG ARM:OPP [ARM:OPP ...]   # judge jobs
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py calib                 # judges' known-answer jobs
    .venv/bin/python experiments/sota-meeting-notes/evaluate.py refs TAG ARM [ARM ...]    # claims, P/R, rubric jobs

Arms are evaluated with the same llama.cpp build and decoding (modal_app.llama_eval). The headline mode is
"guarded"; "plain" is the single greedy try. A polish chunk that fails validation in every try is replaced by its raw
input (what the app pastes), and judged as such.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

EVAL = C.DATA / "eval"
WORK = C.DATA / "work"
JUDGES = {"gptoss": "openai/gpt-oss-120b", "glm": "zai-org/GLM-4.5-Air-FP8"}


# ================================================================================================== items and runs
def heldout_list() -> list[dict]:
    ho = C.read_jsonl(C.DATA / "heldout/summary.jsonl") + C.read_jsonl(C.DATA / "heldout/polish.jsonl")
    return ho + C.read_jsonl(C.DATA / "heldout/polish_clean.jsonl")


def heldout_items() -> dict:
    return {x["id"]: x for x in heldout_list()}


def items() -> None:
    import run as R

    ho = heldout_list()
    C.write_jsonl(WORK / "eval_heldout.jsonl", ho)
    R.put("data/work/eval_heldout.jsonl", "data/eval_heldout.jsonl")
    pub = C.read_jsonl(C.DATA / "public/summary.jsonl")
    C.write_jsonl(WORK / "eval_public.jsonl", [{k: v for k, v in x.items() if k != "refs"} for x in pub])
    R.put("data/work/eval_public.jsonl", "data/eval_public.jsonl")
    print(len(ho), "held-out items,", len(pub), "public items")


def run_arm(arm: str, gguf: str, calendar: bool, public: bool, heldout: bool = True) -> list[str]:
    import run as R

    spec = {"gguf": gguf, "items": "data/eval_heldout.jsonl", "out": f"out/eval/{arm}_heldout.jsonl",
            "modes": ["plain", "guarded"], "calendar": calendar, "n_parallel": 8}  # fmt: skip
    ids = []
    if heldout:
        ids.append(R.spawn_or_reuse("llama_eval", spec, tag=f"eval-{arm}"))
    if public:
        ids.append(R.spawn_or_reuse("llama_eval", spec | {"items": "data/eval_public.jsonl", "out": f"out/eval/{arm}_public.jsonl",
                                                 "modes": ["guarded"]}, tag=f"public-{arm}"))  # fmt: skip
    return ids


def fetch(arm: str) -> None:
    import run as R

    for part in ("heldout", "public"):
        try:
            R.get(f"out/eval/{arm}_{part}.jsonl", f"data/eval/{arm}_{part}.jsonl")
        except Exception as e:
            print(part, "not available:", str(e)[:100])


def load(arm: str, part: str = "heldout") -> dict:
    return {(r["id"], r["mode"]): r for r in C.read_jsonl(EVAL / f"{arm}_{part}.jsonl")}


def final_model(row: dict, item: dict) -> str:
    """The model's own output: the first attempt that passed validation, else its greedy (first) attempt. Used for
    the polish judge (plan amendment A7)."""
    for a in row["attempts"]:
        if a["ok"]:
            return a["text"]
    return row["attempts"][0]["text"]


def final(row: dict, item: dict) -> str:
    """What the user sees: the first attempt that passed validation; otherwise, for polish, the raw input (the app
    pastes the words as heard) and, for a summary, the last attempt."""
    for a in row["attempts"]:
        if a["ok"]:
            return a["text"]
    if item["task"] == "polish":
        return C.render_turns(item["turns"])
    return row["attempts"][-1]["text"]


# ================================================================================================== card metrics
def card(arm: str, quiet: bool = False) -> dict:
    """The released card's metrics, rebuilt on our held-out suite, for both modes."""
    its = heldout_items()
    rows = load(arm)
    res = {}
    for mode in ("plain", "guarded"):
        s: dict = {"structural_errors": 0, "parse_fail": 0, "bare_labels": 0, "language_leaks": 0, "n_summary": 0,
                   "date_hits": 0, "date_n": 0, "owner_hits": 0, "owner_n": 0, "zero_ok": 0, "zero_n": 0,
                   "polish_refusals": 0, "n_polish": 0, "clean_edits": 0, "n_clean": 0, "retries_used": 0,
                   "err_types": Counter(), "contract_items": 0, "contract_pass": 0, "contract_fails": Counter()}  # fmt: skip
        words = []
        for iid, it in its.items():
            r = rows.get((iid, mode))
            if r is None:
                continue
            if it["task"] == "summary":
                # structural metrics read the attempt the user gets (first passing one, else the last)
                text = final(r, it)
                ck = C.check_summary(it, text)
                s["n_summary"] += 1
                s["structural_errors"] += len(ck["errors"])
                s["structural_no_ts"] = s.get("structural_no_ts", 0) + sum(
                    e not in ("action_ts", "decision_ts") for e in ck["errors"]
                )
                s["err_types"].update(ck["errors"])
                s["parse_fail"] += not ck["parsed"]
                s["bare_labels"] += ck["bare"]
                s["language_leaks"] += ck["leak"]
                s["date_hits"] += sum(ck.get("date_hits", []))
                s["date_n"] += len(it.get("date_traps", []))
                s["owner_hits"] += sum(ck.get("owner_hits", []))
                s["owner_n"] += len(it.get("owner_traps", []))
                if it.get("zero_decisions"):
                    s["zero_n"] += 1
                    s["zero_ok"] += bool(ck["parsed"] and ck.get("n_decisions", 1) == 0)
                words.append(len(C.render_summary(C.parse_json(text)).split()))
            elif it["kind"] == "clean":
                s["n_clean"] += 1
                s["clean_edits"] += _norm(final(r, it)) != _norm(C.render_turns(it["turns"]))
            else:
                s["n_polish"] += 1
                s["polish_refusals"] += not r["ok_any"]
            s["retries_used"] += len(r["attempts"]) - 1
            cs = C.contracts(it, final(r, it))
            s["contract_items"] += 1
            s["contract_pass"] += all(ok for _, ok in cs)
            s["contract_fails"].update(n.split("[")[0] for n, ok in cs if not ok)
        s["err_types"] = dict(s["err_types"])
        s["contract_fails"] = dict(s["contract_fails"])
        s["mean_summary_words"] = sum(words) / max(1, len(words))
        res[mode] = s
    p = C.RESULTS / "card" / f"{arm}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    g, pl = res["guarded"], res["plain"]
    if not quiet:
        print(f"{arm}: structural {pl['structural_errors']}/{g['structural_errors']} (plain/guarded), bare "
              f"{pl['bare_labels']}/{g['bare_labels']}, leaks {pl['language_leaks']}/{g['language_leaks']}, dates "
              f"{g['date_hits']}/{g['date_n']}, owners {g['owner_hits']}/{g['owner_n']}, zero-dec {g['zero_ok']}/{g['zero_n']}, "
              f"polish refusals {pl['polish_refusals']}/{g['polish_refusals']} of {g['n_polish']}, clean edits "
              f"{g['clean_edits']}/{g['n_clean']}, words {g['mean_summary_words']:.0f}, n_sum {g['n_summary']}, contracts "
              f"{g['contract_pass']}/{g['contract_items']}")  # fmt: skip
    return res


def _norm(t: str) -> str:
    return "\n".join(" ".join(x.split()) for x in t.strip().splitlines() if x.strip())


# ================================================================================================== judges
PAIR_SYS = "You are an expert reviewer of meeting notes and transcripts. You compare two outputs made from the same input and pick the better one."
SUM_ASK = """Meeting transcript (meeting date {date}):
{transcript}

=== Notes A ===
{a}

=== Notes B ===
{b}

Which notes would serve someone who missed this meeting better? Judge, in this order of importance:
1. Faithfulness: nothing the transcript does not support. Invented or wrong decisions, owners, dates or facts are serious errors.
2. Coverage of the main points, decisions and action items.
3. Correct owners and due dates, and people named by name or role rather than labels like "Speaker 2".
4. Clarity, and being written in the transcript's language.
Longer is not better by itself. "(no valid summary)" loses to any reasonable notes.
Give at most three sentences of reasons, then a last line that is exactly "VERDICT: A", "VERDICT: B" or "VERDICT: TIE"."""
POL_ASK = """Raw speech-recognition chunk:
{raw}

=== Cleaned version A ===
{a}

=== Cleaned version B ===
{b}

A good cleanup restores punctuation and capitalisation, removes fillers, stutters and false starts, keeps every line with its timestamp and speaker, and changes no other words: an added, dropped or changed content word is a serious error. A version identical to the raw chunk did no cleanup at all.
Which cleaned version is better? Give at most three sentences of reasons, then a last line that is exactly "VERDICT: A", "VERDICT: B" or "VERDICT: TIE"."""


def _transcript(it: dict, max_words: int = 22000) -> str:
    t = C.render_turns(it["turns"])
    w = t.split(" ")
    if len(w) > max_words:  # cut the middle, keep the start and the end
        t = (
            " ".join(w[: max_words // 2])
            + "\n[... middle of the meeting omitted ...]\n"
            + " ".join(w[-max_words // 2 :])
        )
    return t


def _shown(it: dict, text: str) -> str:
    return C.render_summary(C.parse_json(text)) if it["task"] == "summary" else text.strip()


def _pair_job(jid: str, it: dict, x: str, y: str) -> dict:
    if it["task"] == "summary":
        ask = SUM_ASK.format(date=it["date"], transcript=_transcript(it), a=x, b=y)
    else:
        ask = POL_ASK.format(raw=C.render_turns(it["turns"]), a=x, b=y)
    return {"job": jid, "messages": [{"role": "system", "content": PAIR_SYS}, {"role": "user", "content": ask}],
            "max_tokens": 3000}  # fmt: skip


def pair_jobs(
    tag: str, pairs: list[tuple[str, str]], mode: str = "guarded", polish_fallback: bool = False
) -> list[dict]:
    """Both orders for every held-out item. Polish shows each model's own output (A7) unless polish_fallback, which
    shows the raw input for chunks that never passed the guard (the pre-registered version)."""
    its = heldout_items()
    jobs = []
    for arm, opp in pairs:
        ra, rb = load(arm), load(opp)
        for iid, it in its.items():
            if it.get("kind") == "clean":
                continue
            a, b = ra.get((iid, mode)), rb.get((iid, mode))
            if a is None or b is None:
                continue
            pick = final if (it["task"] == "summary" or polish_fallback) else final_model
            ta, tb = _shown(it, pick(a, it)), _shown(it, pick(b, it))
            jobs.append(_pair_job(f"{tag}|{arm}|{opp}|{iid}|ab", it, ta, tb))
            jobs.append(_pair_job(f"{tag}|{arm}|{opp}|{iid}|ba", it, tb, ta))
    return jobs


VERDICT = re.compile(r"VERDICT:\s*\**\s*(A|B|TIE)\b", re.IGNORECASE)


def parse_verdict(text: str) -> str | None:
    m = VERDICT.findall(text or "")
    return m[-1].upper() if m else None


def combine(v_ab: str | None, v_ba: str | None) -> str:
    """Our arm is A in 'ab' and B in 'ba'. Win if both orders favour it, or one does and the other ties."""
    s = {"A": 1, "B": -1, "TIE": 0, None: 0}
    x = s[v_ab] - s[v_ba]
    return "win" if x >= 1 else "loss" if x <= -1 else "tie"


def score_pairs(tag: str, judge: str) -> dict:
    """-> {"arm|opp|task": {win, tie, loss, n, win_or_tie, items: {iid: outcome}}}"""
    its = heldout_items()
    v, unparsed = {}, 0
    src = WORK / f"judged_{tag}_{judge}.jsonl"
    if not src.exists() and tag.endswith("f"):  # fallback jobs ride in their parent batch's file
        src = WORK / f"judged_{tag[:-1]}_{judge}.jsonl"
    for o in C.read_jsonl(src):
        t, arm, opp, iid, order = o["job"].split("|")
        if t != tag:
            continue
        vd = parse_verdict(o["text"])
        unparsed += vd is None
        v[(arm, opp, iid, order)] = vd
    res: dict = {}
    for (arm, opp, iid, order), vd in v.items():
        if order != "ab" or (arm, opp, iid, "ba") not in v:
            continue
        out = combine(vd, v[(arm, opp, iid, "ba")])
        d = res.setdefault(f"{arm}|{opp}|{its[iid]['task']}", {"win": 0, "tie": 0, "loss": 0, "items": {}})
        d[out] += 1
        d["items"][iid] = out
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


# ================================================================================================== judge calibration
def corrupt_summary(obj: dict, it: dict, r: random.Random) -> dict:
    """Two injected faults from: a fabricated decision, a wrong owner, a dropped key point."""
    o = json.loads(json.dumps(obj))
    faults = ["fabricate", "owner", "drop"]
    r.shuffle(faults)
    done = 0
    for f in faults:
        if done == 2:
            break
        if f == "fabricate":
            o["decisions"].append({"text": "The group agreed to cancel the project and refund the full budget.",
                                   "timestamp": r.choice(it["turns"])["ts"]})  # fmt: skip
            done += 1
        elif f == "owner" and o["action_items"]:
            a = r.choice(o["action_items"])
            others = [s for s in sorted({t["spk"] for t in it["turns"]}) if s != a.get("owner")]
            if others:
                a["owner"] = r.choice(others)
                done += 1
        elif f == "drop" and len(o["key_points"]) > 2:
            o["key_points"].pop(0)
            done += 1
    return o


def corrupt_polish(text: str, r: random.Random) -> str:
    rows = C.parse_lines(text)
    subs = ["purple", "seventeen", "banana", "never", "Tuesday", "contract", "refused", "million"]
    long_rows = [i for i, x in enumerate(rows) if len(x["text"].split()) > 6]
    for i in r.sample(long_rows, min(3, len(long_rows))):
        w = rows[i]["text"].split()
        w[r.randrange(1, len(w) - 1)] = r.choice(subs)
        rows[i]["text"] = " ".join(w)
    return C.render_turns(rows)


def calib() -> None:
    ver = C.read_jsonl(WORK / "verified.jsonl")
    r = random.Random(5)
    sums = [e for e in ver if e["item"]["task"] == "summary" and e["item"]["lang"] == "en"
            and json.loads(e["target"])["action_items"] and len(e["item"]["turns"]) < 400]  # fmt: skip
    pols = [e for e in ver if e["item"]["task"] == "polish" and e["item"]["kind"] == "polish"]
    jobs = []
    for k, e in enumerate(r.sample(sums, 30)):
        it, obj = e["item"], json.loads(e["target"])
        good, bad = C.render_summary(obj), C.render_summary(corrupt_summary(obj, it, r))
        jobs += [
            _pair_job(f"calib|clean|bad|s{k}|ab", it, good, bad),
            _pair_job(f"calib|clean|bad|s{k}|ba", it, bad, good),
        ]
    for k, e in enumerate(r.sample(pols, 20)):
        it = e["item"]
        bad = corrupt_polish(e["target"], r)
        jobs += [_pair_job(f"calib|clean|bad|p{k}|ab", it, e["target"], bad),
                 _pair_job(f"calib|clean|bad|p{k}|ba", it, bad, e["target"])]  # fmt: skip
    C.write_jsonl(WORK / "judge_calib.jsonl", jobs)
    print(len(jobs), "calibration jobs")


def score_calib_file(name: str) -> dict:
    """Known-answer pairs from data/work/judged_<name>.jsonl (calibp_* polish, calibs_* summaries)."""
    v = {}
    for o in C.read_jsonl(WORK / f"judged_{name}.jsonl"):
        _, _, _, iid, order = o["job"].split("|")
        v[(iid, order)] = parse_verdict(o["text"])
    c = Counter()
    for (iid, order), vd in v.items():
        if order == "ab" and (iid, "ba") in v:
            c[combine(vd, v[(iid, "ba")])] += 1
    return dict(c) | {"n": sum(c.values()), "clean_preferred": c["win"] / max(1, sum(c.values()))}


def score_calib(judge: str) -> dict:
    v = {}
    for o in C.read_jsonl(WORK / f"judged_calib_{judge}.jsonl"):
        _, _, _, iid, order = o["job"].split("|")
        v[(iid, order)] = parse_verdict(o["text"])
    res = {"summary": Counter(), "polish": Counter()}
    for (iid, order), vd in v.items():
        if order == "ab" and (iid, "ba") in v:
            res["summary" if iid[0] == "s" else "polish"][combine(vd, v[(iid, "ba")])] += 1
    return {k: dict(c) | {"clean_preferred": c["win"] / max(1, sum(c.values()))} for k, c in res.items()}


# ================================================================================================== public benchmarks
RUBRIC = """Meeting transcript:
{transcript}

=== Reference summary written by a human annotator ===
{ref}

=== Candidate notes ===
{cand}

Rate the candidate notes on two 1-5 scales.
- faithfulness: 5 = every statement is supported by the transcript; 1 = mostly unsupported or wrong.
- coverage: 5 = covers all the main points of the reference summary; 1 = misses nearly all of them.
Give one or two sentences of reasons, then a last line of JSON exactly like {{"faithfulness": 4, "coverage": 3}}."""
MATCH = """Gold {what} written by human annotators of a meeting:
{gold}

Candidate {what} written by a note-taking system:
{cand}

For each gold item, list the numbers of the candidate items that state the same {one} (the same commitment or
outcome; wording, detail and owner may differ). A candidate counts only if a reader would recognise it as that gold
item. Answer with one line of JSON: a list of {n} lists of candidate numbers in gold order, e.g. [[1], [], [2, 3]]."""
DECIDE_Q = """A question about a meeting and the answer written by a human annotator:
Q: {q}
A: {a}

Decisions listed by a note-taking system for the same meeting:
{cand}

Does any listed decision state the decision this answer describes? Reply with one line of JSON: {{"covered": true}} or {{"covered": false}}."""
CLAIMS = """Meeting transcript:
{transcript}

=== Statements from notes about this meeting ===
{claims}

For each numbered statement, decide whether the transcript supports it (owners, dates and numbers included). A statement
that adds facts, names, owners or dates the transcript does not give is unsupported. Answer with one line of JSON: a list
of {n} values, each "supported" or "unsupported", in order."""


def claim_list(obj: dict | None) -> list[str]:
    """The checkable statements of one set of notes: the bottom line, each key point, decision and action item."""
    if not obj:
        return []
    out = [str(obj.get("bottom_line", ""))] + [str(x) for x in obj.get("key_points") or [] if isinstance(x, str)]
    out += [f"Decision: {d.get('text', '')}" for d in obj.get("decisions") or [] if isinstance(d, dict)]
    for a in obj.get("action_items") or []:
        if isinstance(a, dict):
            tail = "; ".join(
                x
                for x in [f"owner {a['owner']}" if a.get("owner") else "", f"due {a['due']}" if a.get("due") else ""]
                if x
            )
            out.append(f"Action item: {a.get('task', '')}" + (f" ({tail})" if tail else ""))
    return [c for c in out if c.strip()]


def ref_jobs(tag: str, arms: list[str], parts: tuple[str, ...] = ("heldout", "public")) -> list[dict]:
    """Reference-based checks for each arm: claim-grounded faithfulness on every summary (held-out and public);
    precision/recall of decisions and action items against the AMI/ICSI manual abstracts; coverage of QMSum's
    'what was decided' query answers; and the 1-5 rubric against the public reference summaries."""
    pub = {x["id"]: x for x in C.read_jsonl(C.DATA / "public/summary.jsonl")}
    hel = heldout_items()
    jobs = []
    for arm in arms:
        for part in parts:
            rows = load(arm, part)
            its = pub if part == "public" else hel
            for iid, it in its.items():
                if it.get("task") != "summary":
                    continue
                r = rows.get((iid, "guarded"))
                if r is None:
                    continue
                obj = C.parse_json(final(r, it))
                cl = claim_list(obj)
                if cl:
                    ask = CLAIMS.format(
                        transcript=_transcript(it),
                        n=len(cl),
                        claims="\n".join(f"{i + 1}. {c}" for i, c in enumerate(cl)),
                    )
                    jobs.append(
                        {
                            "job": f"{tag}|{arm}|{part}|{iid}|claims|{len(cl)}",
                            "messages": [{"role": "user", "content": ask}],
                            "max_tokens": 4000,
                        }
                    )
                if part != "public":
                    continue
                refs = it["refs"]
                ref = (refs.get("qmsum_general") or [refs.get("mb_summary", "")])[0]
                ask = RUBRIC.format(transcript=_transcript(it), ref=ref, cand=C.render_summary(obj))
                jobs.append(
                    {
                        "job": f"{tag}|{arm}|{part}|{iid}|rubric|0",
                        "messages": [{"role": "user", "content": ask}],
                        "max_tokens": 2000,
                    }
                )
                ab = refs.get("abs", {})
                for sec, field, what, one in (("actions", "action_items", "action items", "task"),
                                              ("decisions", "decisions", "decisions", "decision")):  # fmt: skip
                    gold = ab.get(sec) or []
                    cands = [(x.get("task") or x.get("text") or "") + (f" (owner: {x['owner']})" if x.get("owner") else "")
                             for x in ((obj or {}).get(field) or []) if isinstance(x, dict)]  # fmt: skip
                    if not gold:
                        continue
                    ask = MATCH.format(what=what, one=one, n=len(gold), gold="\n".join(f"{i + 1}. {g}" for i, g in enumerate(gold)),
                                       cand="\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands)) or "(none)")  # fmt: skip
                    jobs.append(
                        {
                            "job": f"{tag}|{arm}|{part}|{iid}|{sec}|{len(cands)}",
                            "messages": [{"role": "user", "content": ask}],
                            "max_tokens": 2500,
                        }
                    )
                decs = [d.get("text", "") for d in ((obj or {}).get("decisions") or []) if isinstance(d, dict)]
                for k, qa in enumerate(refs.get("qmsum_decide") or []):
                    ask = DECIDE_Q.format(
                        q=qa["query"], a=qa["answer"], cand="\n".join(f"- {d}" for d in decs) or "(none)"
                    )
                    jobs.append(
                        {
                            "job": f"{tag}|{arm}|{part}|{iid}|decideq{k}|0",
                            "messages": [{"role": "user", "content": ask}],
                            "max_tokens": 1500,
                        }
                    )
    return jobs


def _last_json(txt: str, opener: str):
    """The last JSON value in the reply that starts with `opener` ('[' or '{'); true/false in any case."""
    txt = re.sub(r"\b(True|False|TRUE|FALSE)\b", lambda m: m.group(1).lower(), txt or "")
    dec = json.JSONDecoder()
    last, i = None, 0
    while i < len(txt):
        if txt[i] == opener:
            try:
                val, end = dec.raw_decode(txt[i:])
                last, i = val, i + end
                continue
            except json.JSONDecodeError:
                pass
        i += 1
    return last


def score_refs(tag: str, judge: str) -> dict:
    """-> {arm: {claims_heldout: [sup, n], claims_public: [...], ami_actions: {p_hit, p_n, r_hit, r_n}, ...,
    qmsum_decide: [hit, n], rubric: {bench: {faith: [], cov: []}}, unparsed}}"""
    pub = {x["id"]: x for x in C.read_jsonl(C.DATA / "public/summary.jsonl")}
    out: dict = {}
    for o in C.read_jsonl(WORK / f"judged_{tag}_{judge}.jsonl"):
        _, arm, part, iid, what, n = o["job"].split("|")
        n = int(n)
        a = out.setdefault(arm, {"unparsed": 0})
        txt = o.get("text") or ""
        if what == "claims":
            v = _last_json(txt, "[")
            if not isinstance(v, list) or len(v) != n:
                a["unparsed"] += 1
                continue
            d = a.setdefault(f"claims_{part}", [0, 0])
            d[0] += sum(str(x).strip().lower() == "supported" for x in v)
            d[1] += n
        elif what == "rubric":
            v = _last_json(txt, "{")
            try:
                f, c = float(v["faithfulness"]), float(v["coverage"])
            except (TypeError, KeyError, ValueError):
                a["unparsed"] += 1
                continue
            it = pub[iid]
            bench = "meetingbank" if it["kind"] == "meetingbank" else "qmsum"
            for b in {bench, it["source"] if it["source"] in ("ami", "icsi") else bench}:
                d = a.setdefault("rubric", {}).setdefault(b, {"faith": [], "cov": []})
                d["faith"].append(f)
                d["cov"].append(c)
        elif what in ("actions", "decisions"):
            it = pub[iid]
            gold = (it["refs"].get("abs") or {}).get(what) or []
            v = _last_json(txt, "[")
            if not isinstance(v, list) or len(v) != len(gold) or not all(isinstance(x, list) for x in v):
                a["unparsed"] += 1
                continue
            d = a.setdefault(f"{it['source']}_{what}", {"r_hit": 0, "r_n": 0, "p_hit": 0, "p_n": 0})
            d["r_hit"] += sum(bool(x) for x in v)
            d["r_n"] += len(gold)
            used = {int(k) for x in v for k in x if str(k).isdigit() and 1 <= int(k) <= n}
            d["p_hit"] += len(used)
            d["p_n"] += n
        elif what.startswith("decideq"):
            v = _last_json(txt, "{")
            if not isinstance(v, dict) or "covered" not in v:
                a["unparsed"] += 1
                continue
            d = a.setdefault("qmsum_decide", [0, 0])
            d[0] += bool(v["covered"])
            d[1] += 1
    return out


def rouge_table(arms: list[str]) -> dict:
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    pub = {x["id"]: x for x in C.read_jsonl(C.DATA / "public/summary.jsonl")}
    out = {}
    for arm in arms:
        rows = load(arm, "public")
        agg: dict = {}
        for iid, it in pub.items():
            r = rows.get((iid, "guarded"))
            if r is None:
                continue
            text = C.render_summary(C.parse_json(final(r, it))).replace("**", "")
            refs = it["refs"]
            if it["kind"] == "meetingbank":
                bench = [("meetingbank", refs["mb_summary"])]
            else:
                bench = [("qmsum", refs["qmsum_general"][0])]
                if refs.get("abs", {}).get("abstract"):
                    bench.append((it["source"], " ".join(refs["abs"]["abstract"])))
            for b, ref in bench:
                s = sc.score(ref, text)
                d = agg.setdefault(b, {"rouge1": [], "rouge2": [], "rougeL": []})
                for k in d:
                    d[k].append(s[k].fmeasure)
        out[arm] = {
            b: {k: 100 * sum(v) / len(v) for k, v in d.items()} | {"n": len(d["rouge1"])} for b, d in agg.items()
        }
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "items":
        items()
    elif cmd == "run":
        run_arm(sys.argv[2], sys.argv[3], "--calendar" in sys.argv, "--public" in sys.argv)
    elif cmd == "fetch":
        fetch(sys.argv[2])
    elif cmd == "card":
        card(sys.argv[2])
    elif cmd in ("pairwise", "pairwise_fallback"):
        jobs = pair_jobs(
            sys.argv[2], [tuple(p.split(":")) for p in sys.argv[3:]], polish_fallback=cmd.endswith("fallback")
        )
        if cmd.endswith("fallback"):
            jobs = [j for j in jobs if heldout_items()[j["job"].split("|")[3]]["task"] == "polish"]
        C.write_jsonl(WORK / f"judge_{sys.argv[2]}.jsonl", jobs)
        print(len(jobs), "pairwise jobs")
    elif cmd == "calib":
        calib()
    elif cmd == "refs":
        jobs = ref_jobs(sys.argv[2], sys.argv[3:])
        C.write_jsonl(WORK / f"judge_{sys.argv[2]}.jsonl", jobs)
        print(len(jobs), "reference-check judge jobs")
