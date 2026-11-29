"""Build the meetings, the teacher jobs, the held-out suite and the public benchmark items.

    .venv/bin/python experiments/sota-meeting-notes/build_data.py meetings        # corpora -> data/work/meetings.jsonl
    .venv/bin/python experiments/sota-meeting-notes/build_data.py jobs1           # teacher pass 1
    .venv/bin/python experiments/sota-meeting-notes/build_data.py jobs2           # teacher pass 2 (needs out1)
    .venv/bin/python experiments/sota-meeting-notes/build_data.py heldout         # held-out base + public items
    .venv/bin/python experiments/sota-meeting-notes/build_data.py heldout_finish  # fold in the teacher's held-out pieces

Sources (train splits only for training): QMSum (AMI product meetings, ICSI research meetings, Welsh and UK
committee hearings) and MeetingBank council segments. QMSum's val split and MeetingBank's validation split build the
held-out suite; the test splits are the public benchmarks. Everything is seeded.
"""

from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

RAW = C.DATA / "raw"
WORK = C.DATA / "work"
DOMAIN = {"Product": "ami", "Academic": "icsi", "Committee": "committee"}
FIRST = ["Aisha", "Ben", "Carmen", "Daniel", "Elena", "Farid", "Grace", "Hiro", "Ines", "Jonas", "Kavya", "Liam",
         "Maya", "Nikhil", "Olga", "Pedro", "Quinn", "Rosa", "Samir", "Tara", "Umar", "Vera", "Wei", "Yusuf", "Zara",
         "Amir", "Bea", "Chen", "Dina", "Emeka", "Fatima", "Goran", "Hana", "Ivan", "Jia", "Kofi", "Lena", "Marco",
         "Nadia", "Omar", "Priya", "Rafael", "Sofia", "Theo", "Uma", "Viktor", "Wanjiru", "Xin", "Yara", "Zoltan"]  # fmt: skip
TASKS = [("send the revised cost estimate to the finance team", "cost estimate"),
         ("draft the project timeline for the next phase", "project timeline"),
         ("book a room for the design review", "design review"),
         ("collect the user survey results", "survey results"),
         ("write up the meeting minutes and circulate them", "meeting minutes"),
         ("check the battery supplier's quote", "supplier"),
         ("prepare the slides for the client presentation", "client presentation"),
         ("update the budget spreadsheet with the new figures", "budget spreadsheet"),
         ("contact the legal team about the data retention policy", "data retention"),
         ("run the benchmark on the new dataset", "benchmark"),
         ("summarise the consultation responses", "consultation responses"),
         ("email the contractor about the delay", "contractor"),
         ("review the draft of the funding application", "funding application"),
         ("test the prototype with five users", "prototype"),
         ("set up the shared folder for the evidence papers", "shared folder"),
         ("ask the housing department for last year's figures", "housing department"),
         ("fix the bug in the transcription script", "transcription script"),
         ("compare the two vendor proposals", "vendor proposals"),
         ("schedule the follow-up call with the steering group", "steering group"),
         ("print the agenda for the public hearing", "agenda"),
         ("order the sample materials for the casing", "sample materials"),
         ("write the paragraph on methods for the report", "methods"),
         ("send the recording to the absent members", "recording"),
         ("circulate the amended motion to the committee", "amended motion"),
         ("draft the press statement", "press statement"),
         ("check the accessibility requirements for the venue", "accessibility"),
         ("prepare a one-page brief on the transport proposal", "transport proposal"),
         ("get three quotes for the new microphones", "microphones"),
         ("analyse the error logs from last week", "error logs"),
         ("write to the minister about the funding gap", "funding gap")]  # fmt: skip
DATE_PHRASES = ["tomorrow", "the day after tomorrow", "in three days", "a week from today", "in two weeks",
                "by the end of the month", "by Monday", "by Tuesday", "by Wednesday", "by Thursday", "by Friday",
                "on Monday", "on Thursday", "on Friday"]  # fmt: skip
CONFIRM = ["Sure, I'll do that.", "Yes, I can take that.", "Okay, will do.", "No problem, I'll get it done.",
           "Right, I'll handle it."]  # fmt: skip


def rng_for(*key) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(map(str, key)).encode()).hexdigest()[:12], 16))


def resolve(phrase: str, date: str) -> str:
    d = dt.date.fromisoformat(date)
    fixed = {"tomorrow": 1, "the day after tomorrow": 2, "in three days": 3, "a week from today": 7, "in two weeks": 14}
    if phrase in fixed:
        return (d + dt.timedelta(fixed[phrase])).isoformat()
    if phrase == "by the end of the month":
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        return (nxt - dt.timedelta(days=1)).isoformat()
    wd = C.WEEKDAYS.index(phrase.split()[-1])
    k = (wd - d.weekday()) % 7 or 7
    return (d + dt.timedelta(k)).isoformat()


# ========================================================================================================= meetings
def clean_source(text: str) -> str:
    t = re.sub(r"\{[a-z]+\}", " ", text)
    t = re.sub(r"\b((?:[A-Za-z]_)+)", lambda m: m.group(1).replace("_", "").upper(), t)  # AMI's "t_v_" -> "TV"
    t = re.sub(r"\s+([.,?!;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_polished(text: str, lang: str = "en") -> str:
    """A programmatic 'already clean' line: source punctuation kept, fillers and immediate repeats removed."""
    toks = clean_source(text).split()
    out: list[str] = []
    for w in toks:
        core = re.sub(r"[^\w'-]", "", w.lower())
        if core in C.FILLERS[lang]:
            if out and re.search(r"[.?!]$", w):
                out[-1] = re.sub(r"[,;]?$", w[-1], out[-1])
            continue
        if out and re.sub(r"[^\w']", "", out[-1].lower()) == core and core:
            continue
        out.append(w)
    s = " ".join(out).strip(" ,")
    s = re.sub(r"^[,.;]\s*", "", s)
    s = re.sub(r",\s*([.?!])", r"\1", s)
    s = re.sub(r"([.?!])[.?!]+", r"\1", s)
    return (s[:1].upper() + s[1:]) if s and re.search(r"\w", s) else ""


def asr_like(text: str, lang: str) -> str:
    """Lowercase and strip punctuation (apostrophes inside words stay), as a speech recogniser without punctuation
    would write it. Fillers and repeats stay."""
    t = clean_source(text).lower().replace("’", "'")
    if lang == "zh":
        return re.sub(r"[^一-鿿0-9a-z' ]", "", t).strip()
    t = re.sub(r"(?<![\w])'|'(?![\w])", " ", t)
    t = re.sub(r"[^\w' À-ɏ-]", " ", t).replace("-", " ")
    return re.sub(r"\s+", " ", t).strip()


def add_noise(text: str, lang: str, r: random.Random) -> str:
    """For translated (clean) lines: ASR-like text plus inserted fillers and stutters."""
    base = asr_like(text, lang)
    fill = sorted(C.FILLERS[lang] - {"um", "uh"}) if lang == "zh" else sorted(C.FILLERS[lang])
    if lang == "zh":
        out = []
        for ch in base.replace(" ", ""):
            if r.random() < 0.04:
                out.append(r.choice(fill))
            out.append(ch)
            if r.random() < 0.02:
                out.append(ch)
        return "".join(out)
    out = []
    for w in base.split():
        if r.random() < 0.06:
            out.append(r.choice(fill))
        out.append(w)
        if r.random() < 0.025:
            out.append(w)
    return " ".join(out)


def stamp(turns: list[dict], r: random.Random) -> list[dict]:
    """Timestamps from speaking time at 150 words a minute, unique and increasing."""
    t, last, out = r.uniform(2, 30), -1, []
    for x in turns:
        s = max(int(t), last + 1)
        out.append({**x, "ts": _ts(s)})
        last = s
        t = s + len(x["text"].split()) / 2.5 + r.uniform(0.3, 2.0)
    return out


def _ts(s: int) -> str:
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def meeting_date(mid: str) -> str:
    r = rng_for("date", mid)
    d = dt.date(2026, 9, 1) + dt.timedelta(days=r.randrange(0, 105))
    while d.weekday() > 4:
        d += dt.timedelta(1)
    return d.isoformat()


def abstractive(path: str) -> dict:
    x = open(path, encoding="latin-1").read()
    out = {}
    for sec in ("abstract", "actions", "decisions", "problems", "progress"):
        m = re.search(rf"<{sec}\b.*?</{sec}>", x, re.DOTALL)
        if not m:
            continue
        sents = [
            re.sub(r"\s+", " ", s).strip()
            for s in re.findall(r"<sentence[^>]*>(.*?)</sentence>", m.group(0), re.DOTALL)
        ]
        out[sec] = [s for s in sents if s and not re.fullmatch(r"NA\.?", s)]
    return out


def build_meetings() -> list[dict]:
    rows = []
    for dom, src in DOMAIN.items():
        for split in ("train", "val", "test"):
            for f in sorted(glob.glob(str(RAW / f"qmsum/data/{dom}/{split}/*.json"))):
                mid = Path(f).stem
                d = json.load(open(f))
                turns = [
                    {"spk": t["speaker"].strip(), "src": clean_source(t["content"])} for t in d["meeting_transcripts"]
                ]
                turns = [t for t in turns if C.words(t["src"], "en")]
                turns = stamp([{**t, "text": t["src"]} for t in turns], rng_for("stamp", mid))
                refs = {"qmsum_general": [q["answer"] for q in d["general_query_list"]],
                        "qmsum_decide": [{"query": q["query"], "answer": q["answer"]} for q in d["specific_query_list"]
                                         if re.search(r"\b(decid|decision|agree|conclu)", q["query"], re.IGNORECASE)]}  # fmt: skip
                ami = RAW / f"ami/abstractive/{mid}.abssumm.xml"
                icsi = RAW / f"icsi/ICSIplus/Contributions/Summarization/abstractive/{mid}.abssumm.xml"
                if src == "ami" and ami.exists():
                    refs["abs"] = abstractive(str(ami))
                if src == "icsi" and icsi.exists():
                    refs["abs"] = abstractive(str(icsi))
                rows.append({"mid": f"{src}-{mid}", "source": src, "split": split, "date": meeting_date(mid),
                             "turns": turns, "refs": refs})  # fmt: skip
    for split, name in (("train", "train"), ("val", "validation"), ("test", "test")):
        for x in C.read_jsonl(RAW / f"mb/{name}.json"):
            n = len(x["transcript"].split())
            if not 250 <= n <= 9000:
                continue
            sents = re.split(r"(?<=[.?!])\s+", x["transcript"].strip())
            r = rng_for("mb", x["uid"])
            turns, i = [], 0
            while i < len(sents):
                k = r.randint(2, 5)
                turns.append({"spk": "Speaker 1", "src": " ".join(sents[i : i + k])})
                i += k
            turns = stamp([{**t, "text": t["src"]} for t in turns], r)
            rows.append({"mid": f"mb-{x['uid']}", "source": "mb", "split": split, "date": meeting_date(x["uid"]),
                         "turns": turns, "refs": {"mb_summary": x["summary"]}})  # fmt: skip
    return rows


def anonymise(turns: list[dict], r: random.Random) -> list[dict]:
    style = r.choice(["Speaker {}", "SPEAKER_{:02d}", "Speaker {}"])
    names: dict = {}
    out = []
    for t in turns:
        if t["spk"] not in names:
            names[t["spk"]] = style.format(len(names) + (0 if "_" in style else 1))
        out.append({**t, "spk": names[t["spk"]]})
    return out


# ========================================================================================================= items
def n_words(turns) -> int:
    return sum(len(t["text"].split()) for t in turns)


def polish_chunks(m: dict, offset: int = 0, target_words: int = 900) -> list[dict]:
    """~1,200-token chunks (900 words) of turns, each with its 2 previous lines, cleaned, as read-only context."""
    turns = m["turns"]
    out, i = [], min(len(turns) - 1, offset) if offset else 0
    while i < len(turns):
        j, w = i, 0
        while j < len(turns) and (w < target_words or j == i):
            w += len(turns[j]["text"].split())
            j += 1
        if w >= 150:
            ctx = [{"ts": t["ts"], "spk": t["spk"], "text": clean_polished(t["src"])} for t in turns[max(0, i - 2) : i]]
            out.append({"context": [c for c in ctx if c["text"]], "chunk": turns[i:j], "start": i})
        i = j
    return out


def polish_item(m: dict, ch: dict, tag: str) -> dict:
    turns = [{"ts": t["ts"], "spk": t["spk"], "text": asr_like(t["src"], "en")} for t in ch["chunk"]]
    return {"id": f"{m['mid']}-p{ch['start']}{tag}", "mid": m["mid"], "source": m["source"], "task": "polish",
            "lang": "en", "kind": "polish", "context": ch["context"], "turns": [t for t in turns if t["text"]],
            "clean_turns": [{"ts": t["ts"], "spk": t["spk"], "text": clean_polished(t["src"])} for t in ch["chunk"]]}  # fmt: skip


def window(m: dict, r: random.Random, lo: int, hi: int) -> list[dict]:
    target = r.randint(lo, hi)
    turns = m["turns"]
    if n_words(turns) <= target:
        return turns
    for _ in range(20):
        i = r.randrange(0, len(turns))
        j, w = i, 0
        while j < len(turns) and w < target:
            w += len(turns[j]["text"].split())
            j += 1
        if w >= target * 0.8:
            return turns[i:j]
    return turns[:]


def summary_item(m: dict, turns: list[dict], tag: str, kind: str, lang: str = "en") -> dict:
    return {"id": f"{m['mid']}-{tag}", "mid": m["mid"], "source": m["source"], "task": "summary", "lang": lang,
            "kind": kind, "date": m["date"], "turns": [{"ts": t["ts"], "spk": t["spk"], "text": t["text"]} for t in turns]}  # fmt: skip


def gap_slots(turns: list[dict]) -> list[int]:
    secs = [int(t["ts"][:2]) * 3600 + int(t["ts"][3:5]) * 60 + int(t["ts"][6:]) for t in turns]
    return [i for i in range(1, len(turns)) if secs[i] - secs[i - 1] >= 4]


def inject(item: dict, r: random.Random, n: int, with_date: bool, addressed: float) -> dict:
    """Insert n assignments into the transcript. Each is either addressed (A asks B by name or role, B confirms) or a
    self-commitment (B says "I'll ..."). Ground truth: owner B, the task's key words, and the due date if any."""
    turns = [dict(t) for t in item["turns"]]
    speakers = sorted({t["spk"] for t in turns})
    if len(speakers) < 2:
        return {}
    slots = gap_slots(turns)
    if len(slots) < n:
        return {}
    picks = sorted(r.sample(slots, n), reverse=True)
    traps = []
    owners = r.sample(speakers, min(n, len(speakers)))
    owners += [r.choice(speakers) for _ in range(n - len(owners))]
    for pos, (task, key), b in zip(picks, r.sample(TASKS, n), owners):
        a = r.choice([s for s in speakers if s != b])
        phrase = r.choice(DATE_PHRASES) if with_date else ""
        tail = f" {phrase}" if phrase else ""
        prev = turns[pos - 1]["ts"]
        s0 = int(prev[:2]) * 3600 + int(prev[3:5]) * 60 + int(prev[6:]) + 1
        addr = b.split()[0] if item["source"] == "committee" else b
        if r.random() < addressed:
            new = [{"ts": _ts(s0), "spk": a, "text": f"{addr}, could you {task}{tail}?"},
                   {"ts": _ts(s0 + 2), "spk": b, "text": r.choice(CONFIRM)}]  # fmt: skip
        else:
            new = [{"ts": _ts(s0), "spk": b, "text": f"I'll {task}{tail}."}]
        turns[pos:pos] = new
        traps.append({"ts": [x["ts"] for x in new], "key": key, "owner": addr,
                      "due": resolve(phrase, item["date"]) if phrase else None})  # fmt: skip
    return {**item, "turns": turns, ("date_traps" if with_date else "owner_traps"): traps}


# ========================================================================================================= teacher jobs
SYS_TRANSLATE = """Translate each numbered line of a meeting transcript into {lang}. Keep the "L<number>: " prefix of every line exactly as it is and translate only the text after it. Keep names, numbers and the speaker's register. Output only the translated lines, one per input line, in the same order, nothing else."""
TEACHER_POLISH_NOTE = """

Be conservative. Remove a word only when it is a filler sound, an immediate repeat or stutter, or an abandoned word fragment. When unsure, keep the word. Never drop, merge, reword or correct content words, and never fix grammar."""

SYS_SYNTH = """You write realistic meeting transcripts for testing note-taking software. Output only transcript lines in the form "Name: what they say". Use natural spoken language, with a few fillers (um, uh) and interruptions."""

TOPICS = ["the office move", "the quarterly newsletter", "a new onboarding process", "the community garden",
          "the website redesign", "volunteer scheduling", "the product roadmap", "the conference trip",
          "a customer complaint pattern", "the lab's data storage", "the school fundraiser", "a hiring plan",
          "the annual report layout", "the mobile app's crash reports", "the reading group format"]  # fmt: skip


def synth_prompt(r: random.Random, kind: str) -> tuple[list[dict], dict]:
    names = r.sample(FIRST, r.randint(3, 5))
    topic = r.choice(TOPICS)
    n = r.randint(24, 40)
    if kind == "zero":
        ask = (
            f"Write a {n}-line meeting among {', '.join(names)} about {topic}. They share updates, raise options "
            "and disagree a little, but they make NO decisions and assign NO tasks: they end by agreeing to think "
            "more and talk again some other time, without committing to anything. Do not mention any dates."
        )
    else:
        ask = (
            f"Write a {n}-line meeting among {', '.join(names)} about {topic}, where they reach two or three clear "
            "decisions and several people take on tasks. Do not mention any dates."
        )
    return [{"role": "system", "content": SYS_SYNTH}, {"role": "user", "content": ask}], {
        "names": names,
        "topic": topic,
    }


def _sum_job(it: dict) -> dict:
    return {"job": f"sum-{it['id']}", "kind": "summary", "item": it, "messages": C.messages(it), "max_tokens": 4096}


def _translate_msgs(lines: list[dict], lang: str) -> list[dict]:
    body = "\n".join(f"L{i + 1}: {x['text']}" for i, x in enumerate(lines))
    return [
        {"role": "system", "content": SYS_TRANSLATE.format(lang=C.LANG_NAME[lang])},
        {"role": "user", "content": body},
    ]


def _polish_job(it: dict) -> dict:
    """Teacher job for a polish chunk: the student's prompt plus a teacher-only note, greedy."""
    msgs = C.messages(it)
    msgs[0] = {"role": "system", "content": msgs[0]["content"] + TEACHER_POLISH_NOTE}
    return {
        "job": f"pol-{it['id']}",
        "kind": "polish",
        "item": it,
        "messages": msgs,
        "max_tokens": 4096,
        "temperature": 0.0,
    }


def _clean_lines(turns: list[dict]) -> list[dict]:
    rows = ({"ts": t["ts"], "spk": t["spk"], "text": clean_polished(t["src"])} for t in turns)
    return [x for x in rows if x["text"]]


def jobs1() -> None:
    meetings = C.read_jsonl(WORK / "meetings.jsonl")
    train = [m for m in meetings if m["split"] == "train"]
    jobs = []
    r = random.Random(1)
    qm = [m for m in train if m["source"] != "mb"]
    mb = [m for m in train if m["source"] == "mb"]
    # English polish: QMSum train chunks at two offsets, plus one chunk from 500 council segments
    for m in qm:
        for off, tag in ((0, ""), (len(m["turns"]) // 7 + 3, "o")):
            for ch in polish_chunks(m, off):
                it = polish_item(m, ch, tag)
                if len(it["turns"]) >= 3:
                    jobs.append(_polish_job(it))
    for m in r.sample(mb, 500):
        for ch in polish_chunks(m)[:1]:
            jobs.append(_polish_job(polish_item(m, ch, "")))
    # English summaries: whole meetings (<= 9k words), 4 windows each, 1,500 council segments; a quarter of QMSum
    # meetings get diarization labels ("Speaker 2") instead of names or roles
    for m in qm:
        rr = rng_for("sum", m["mid"])
        mm = {**m, "turns": anonymise(m["turns"], rr)} if rr.random() < 0.25 else m
        if n_words(m["turns"]) <= 9000:
            jobs.append(_sum_job(summary_item(mm, mm["turns"], "full", "full")))
        for k in range(4):
            jobs.append(_sum_job(summary_item(mm, window(mm, rr, 1200, 5000), f"w{k}", "window")))
    for m in r.sample(mb, 1500):
        jobs.append(_sum_job(summary_item(m, m["turns"], "seg", "mb")))
    # traps on named or role speakers: relative due dates, and dense owners (3 assignments, mostly addressed)
    for k in range(900):
        m = r.choice(qm)
        rr = rng_for("date", m["mid"], k)
        it = inject(summary_item(m, window(m, rr, 800, 3500), f"d{k}", "date_trap"), rr, rr.randint(1, 2), True, 0.5)
        if it:
            jobs.append(_sum_job(it))
    for k in range(900):
        m = r.choice(qm)
        rr = rng_for("own", m["mid"], k)
        it = inject(summary_item(m, window(m, rr, 2500, 7000), f"o{k}", "owner_trap"), rr, 3, False, 0.8)
        if it:
            jobs.append(_sum_job(it))
    # translations: polish chunks (clean source -> target) and summary windows, into Malay, Indonesian, Chinese
    langs = ["ms"] * 9 + ["id"] * 6 + ["zh"] * 6
    for k in range(700):
        m = r.choice(qm)
        chs = polish_chunks(m, 0, 450)
        if not chs:
            continue
        ch = r.choice(chs)
        lang = r.choice(langs)
        lines = _clean_lines(ch["chunk"])
        jobs.append({"job": f"trp-{m['mid']}-{ch['start']}-{lang}-{k}", "kind": "translate_polish", "lang": lang,
                     "mid": m["mid"], "source": m["source"], "lines": lines, "context": [],
                     "messages": _translate_msgs(lines, lang), "max_tokens": 6144})  # fmt: skip
    pool = qm + r.sample(mb, 60)
    for k in range(500):
        m = r.choice(pool)
        lines = _clean_lines(window(m, rng_for("trw", m["mid"], k), 600, 1600))
        lang = r.choice(langs)
        jobs.append({"job": f"trw-{m['mid']}-{lang}-{k}", "kind": "translate_window", "lang": lang, "mid": m["mid"],
                     "source": m["source"], "date": m["date"], "lines": lines,
                     "messages": _translate_msgs(lines, lang), "max_tokens": 8192})  # fmt: skip
    # synthetic meetings: zero-decision traps, and a few with decisions so "empty" is not the only answer
    for k in range(350):
        kind = "zero" if k < 280 else "some"
        msgs, meta = synth_prompt(random.Random(10_000 + k), kind)
        jobs.append({"job": f"syn-{kind}-{k}", "kind": "synth", "synth": kind, "meta": meta, "messages": msgs,
                     "max_tokens": 4096, "temperature": 0.9, "seed": 10_000 + k})  # fmt: skip
    C.write_jsonl(WORK / "jobs1.jsonl", jobs)
    print(Counter(j["kind"] if j["kind"] != "summary" else "summary:" + j["item"]["kind"] for j in jobs))


def parse_translation(job: dict, text: str) -> list[dict] | None:
    """Numbered lines back onto the original timestamps and speaker labels; every line must come back, in the target
    language."""
    got = {}
    for line in text.strip().splitlines():
        m = re.match(r"^\s*L(\d+):\s*(.*\S)\s*$", line)
        if m:
            got[int(m.group(1))] = m.group(2)
    if sorted(got) != list(range(1, len(job["lines"]) + 1)):
        return None
    rows = [{"ts": b["ts"], "spk": b["spk"], "text": got[i + 1]} for i, b in enumerate(job["lines"])]
    lang = C.detect_lang(" ".join(x["text"] for x in rows))
    return rows if lang == job["lang"] else None


def parse_synth(job: dict, text: str) -> list[dict] | None:
    turns = []
    for line in text.strip().splitlines():
        m = re.match(r"^\**([A-Z][a-z]+)\**:\s*(.+)$", line.strip())
        if m and m.group(1) in job["meta"]["names"]:
            turns.append({"spk": m.group(1), "text": m.group(2).strip(), "src": m.group(2).strip()})
    if len(turns) < 12:
        return None
    return stamp(turns, random.Random(job["seed"]))


def _synth_item(jid: str, kind: str, turns: list[dict]) -> dict:
    it = {"id": jid, "mid": jid, "source": "synthetic", "task": "summary", "lang": "en",
          "kind": "zero_decision" if kind == "zero" else "synthetic", "date": meeting_date(jid),
          "turns": [{"ts": t["ts"], "spk": t["spk"], "text": t["text"]} for t in turns]}  # fmt: skip
    if kind == "zero":
        it["zero_decisions"] = True
    return it


def jobs2() -> None:
    """Summaries of translated windows and of synthetic meetings, once pass 1 is back."""
    out1 = {r["job"]: r for r in C.read_jsonl(WORK / "out1.jsonl")}
    jobs, bad = [], Counter()
    for j in C.read_jsonl(WORK / "jobs1.jsonl"):
        o = out1.get(j["job"])
        if not o:
            continue
        if j["kind"] == "translate_window":
            rows = parse_translation(j, o["text"])
            if rows is None:
                bad["translate_window"] += 1
                continue
            jobs.append(_sum_job({"id": j["job"], "mid": j["mid"], "source": j["source"], "task": "summary",
                                  "lang": j["lang"], "kind": "translated", "date": j["date"], "turns": rows}))  # fmt: skip
        elif j["kind"] == "synth":
            turns = parse_synth(j, o["text"])
            if turns is None:
                bad["synth"] += 1
                continue
            jobs.append(_sum_job(_synth_item(j["job"], j["synth"], turns)))
    C.write_jsonl(WORK / "jobs2.jsonl", jobs)
    print(len(jobs), "pass-2 jobs; rejected before pass 2:", dict(bad))


# ========================================================================================================= held-out + public
def heldout() -> None:
    meetings = C.read_jsonl(WORK / "meetings.jsonl")
    val = [m for m in meetings if m["split"] == "val"]
    test = [m for m in meetings if m["split"] == "test"]
    r = random.Random(7)
    qv = {s: [m for m in val if m["source"] == s] for s in ("ami", "icsi", "committee", "mb")}
    qmv = qv["ami"] + qv["icsi"] + qv["committee"]
    S, P, clean, jobs = [], [], [], []
    for src, n in (("ami", 6), ("icsi", 3), ("committee", 3)):
        for m in r.sample(qv[src], n):
            S.append(summary_item(m, m["turns"], "full", "full"))
    for m in r.sample([m for m in qv["mb"] if n_words(m["turns"]) >= 400], 13):
        S.append(summary_item(m, m["turns"], "seg", "mb"))
    for k in range(10):
        m = r.choice(qmv)
        rr = rng_for("hdate", m["mid"], k)
        it: dict = {}
        while not it:
            it = inject(summary_item(m, window(m, rr, 900, 3000), f"hd{k}", "date_trap"), rr, 2, True, 0.5)
        S.append(it)
    for k in range(10):
        m = r.choice(qv["committee"] + qv["ami"])
        rr = rng_for("hown", m["mid"], k)
        it = {}
        while not it:
            it = inject(summary_item(m, window(m, rr, 3000, 8000), f"ho{k}", "owner_trap"), rr, 3, False, 0.8)
        S.append(it)
    for k in range(5):
        m = r.choice(qmv)
        rr = rng_for("hanon", m["mid"], k)
        mm = {**m, "turns": anonymise(m["turns"], rr)}
        S.append(summary_item(mm, window(mm, rr, 1500, 4000), f"ha{k}", "anon_window"))
    for src, n in (("ami", 10), ("icsi", 8), ("committee", 6), ("mb", 6)):
        pool = [(m, ch) for m in qv[src] for ch in polish_chunks(m)]
        for m, ch in r.sample(pool, n):
            P.append(polish_item(m, ch, "h"))
    pool = [(m, ch) for src in ("ami", "icsi", "committee") for m in qv[src] for ch in polish_chunks(m, 5)]
    for m, ch in r.sample(pool, 20):
        it = polish_item(m, ch, "c")
        it["turns"] = [t for t in it["clean_turns"] if t["text"]]
        it["kind"] = "clean"
        clean.append(it)
    for k, lang in enumerate(["ms"] * 5 + ["id"] * 5 + ["zh"] * 5):
        m = r.choice(qmv)
        lines = _clean_lines(window(m, rng_for("htr", k), 600, 1500))
        jobs.append({"job": f"htrw-{m['mid']}-{lang}-{k}", "kind": "translate_window", "lang": lang, "mid": m["mid"],
                     "source": m["source"], "date": m["date"], "lines": lines,
                     "messages": _translate_msgs(lines, lang), "max_tokens": 8192})  # fmt: skip
    for k, lang in enumerate(["ms"] * 4 + ["id"] * 3 + ["zh"] * 3):
        m = r.choice(qmv)
        lines = _clean_lines(r.choice(polish_chunks(m, 0, 450))["chunk"])
        jobs.append({"job": f"htrp-{m['mid']}-{lang}-{k}", "kind": "translate_polish", "lang": lang, "mid": m["mid"],
                     "source": m["source"], "lines": lines, "context": [],
                     "messages": _translate_msgs(lines, lang), "max_tokens": 6144})  # fmt: skip
    for k in range(14):  # spares: some may fail the format check
        msgs, meta = synth_prompt(random.Random(90_000 + k), "zero")
        jobs.append({"job": f"hsyn-zero-{k}", "kind": "synth", "synth": "zero", "meta": meta, "messages": msgs,
                     "max_tokens": 4096, "temperature": 0.9, "seed": 90_000 + k})  # fmt: skip
    C.write_jsonl(WORK / "jobsH.jsonl", jobs)
    C.write_jsonl(C.DATA / "heldout" / "summary_base.jsonl", S)
    C.write_jsonl(C.DATA / "heldout" / "polish_base.jsonl", P)
    C.write_jsonl(C.DATA / "heldout" / "polish_clean.jsonl", clean)
    pub = [summary_item(m, m["turns"], "full", "qmsum") | {"refs": m["refs"]} for m in test if m["source"] != "mb"]
    mbt = [m for m in test if m["source"] == "mb" and n_words(m["turns"]) >= 400]
    pub += [summary_item(m, m["turns"], "seg", "meetingbank") | {"refs": m["refs"]}
            for m in random.Random(11).sample(mbt, 40)]  # fmt: skip
    C.write_jsonl(C.DATA / "public" / "summary.jsonl", pub)
    print(f"held-out base: {len(S)} summaries, {len(P)} polish, {len(clean)} clean; public {len(pub)}; "
          f"{len(jobs)} held-out teacher jobs")  # fmt: skip


def heldout_finish() -> None:
    """Fold the teacher's held-out pieces (15 translated windows, 10 translated polish chunks, 10 zero-decision
    meetings) into the frozen held-out files."""
    out = {r["job"]: r for r in C.read_jsonl(WORK / "outH.jsonl")}
    S = C.read_jsonl(C.DATA / "heldout" / "summary_base.jsonl")
    P = C.read_jsonl(C.DATA / "heldout" / "polish_base.jsonl")
    n_zero = 0
    for j in C.read_jsonl(WORK / "jobsH.jsonl"):
        o = out.get(j["job"])
        if not o:
            continue
        if j["kind"] == "translate_window":
            rows = parse_translation(j, o["text"])
            if rows:
                S.append({"id": j["job"], "mid": j["mid"], "source": j["source"], "task": "summary", "lang": j["lang"],
                          "kind": "translated", "date": j["date"], "turns": rows})  # fmt: skip
        elif j["kind"] == "translate_polish":
            rows = parse_translation(j, o["text"])
            if rows:
                rr = rng_for("noise", j["job"])
                noisy = [{"ts": x["ts"], "spk": x["spk"], "text": add_noise(x["text"], j["lang"], rr)} for x in rows]
                P.append({"id": j["job"], "mid": j["mid"], "source": j["source"], "task": "polish", "lang": j["lang"],
                          "kind": "translated", "context": [], "clean_turns": rows, "turns": noisy})  # fmt: skip
        elif j["kind"] == "synth" and n_zero < 10:
            turns = parse_synth(j, o["text"])
            if turns:
                n_zero += 1
                S.append(_synth_item(j["job"], "zero", turns))
    C.write_jsonl(C.DATA / "heldout" / "summary.jsonl", S)
    C.write_jsonl(C.DATA / "heldout" / "polish.jsonl", P)
    print("summary", len(S), Counter(x["kind"] for x in S), Counter(x["lang"] for x in S))
    print("polish", len(P), Counter(x["lang"] for x in P))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "meetings":
        ms = build_meetings()
        C.write_jsonl(WORK / "meetings.jsonl", ms)
        print(Counter((m["source"], m["split"]) for m in ms))
    else:
        {"jobs1": jobs1, "jobs2": jobs2, "heldout": heldout, "heldout_finish": heldout_finish}[cmd]()
