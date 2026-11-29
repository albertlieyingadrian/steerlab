"""Shared pieces of the video-notes study: source types and templates, prompts, the transcript and note formats, the
automatic checks used both to filter teacher notes and to score every model, the GRPO reward, the contract tests and
the guarded-decoding grammar.

Standard library only, so the same file runs on the Mac and inside every Modal image.

Formats
- An item is {"id", "src", "channel", "lines": [{"t": seconds, "text": str, "spk"?: str}], "type"?, "mode"?}.
  A transcript renders one line per entry as `[mm:ss] text` (meetings: `[mm:ss] Speaker: text`).
- A note is Markdown: `# title`, then `## Section` headings in the template's order, each followed by bullets
  `- One sentence. [mm:ss]` that end with one to three citations of transcript times. A section that may be empty
  holds the single bullet `- None.`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"

# ======================================================================================================== types, modes
TYPES = ["lecture", "tutorial", "talk", "investing", "review", "podcast", "meeting"]
TYPE_NAME = {
    "lecture": "lecture or explainer",
    "tutorial": "tutorial or how-to",
    "talk": "talk, speech or interview",
    "investing": "investing or market analysis",
    "review": "product, book or media review",
    "podcast": "podcast or open conversation",
    "meeting": "meeting",
}
TYPE_DEF = {
    "lecture": "one speaker teaches or explains a subject (a class, a science or history explainer, a course video)",
    "tutorial": "shows how to do or make something step by step (software, cooking, crafts, repairs, fitness routines)",
    "talk": "a talk, keynote, speech, sermon or a structured interview with a guest",
    "investing": "about markets, stocks, crypto, the economy, personal finance or business results",
    "review": "evaluates a product, game, film, book, place or service and gives a verdict",
    "podcast": "a loose conversation, vlog, commentary or show between hosts without a lesson plan",
    "meeting": "a work, council or committee meeting where people discuss and decide things",
}
MODES = ["key", "deep"]
MODE_NAME = {"key": "Key points", "deep": "Deep research"}
MODE_DEF = {
    "key": "a short note with the gist and the most important points",
    "deep": "a detailed study note that keeps the concepts, steps, figures, arguments and caveats",
}

# (section, min bullets, max bullets); min 0 means the section may hold the single bullet "- None."
KEY_TEMPLATE = [("Summary", 1, 2), ("Key points", 4, 8)]
DEEP_TEMPLATES = {
    "lecture": [("Summary", 2, 3), ("Key concepts", 3, 8), ("Examples and evidence", 0, 6), ("Takeaways", 2, 5)],
    "tutorial": [("Summary", 2, 3), ("What you need", 0, 5), ("Steps", 3, 10), ("Tips and pitfalls", 0, 5)],
    "talk": [("Summary", 2, 3), ("Main points", 3, 8), ("Notable claims", 0, 6), ("Takeaways", 2, 5)],
    "investing": [("Summary", 2, 3), ("Market view", 2, 6), ("Figures and claims", 0, 8), ("Risks and caveats", 0, 5)],
    "review": [("Summary", 2, 3), ("What is reviewed", 1, 3), ("Pros", 0, 6), ("Cons", 0, 6), ("Verdict", 1, 3)],
    "podcast": [("Summary", 2, 3), ("Topics", 3, 8), ("Notable claims", 0, 6), ("Takeaways", 2, 5)],
    "meeting": [("Summary", 2, 3), ("Decisions", 0, 6), ("Action items", 0, 8), ("Open questions", 0, 5)],
}


def template(typ: str, mode: str) -> list[tuple[str, int, int]]:
    return KEY_TEMPLATE if mode == "key" else DEEP_TEMPLATES[typ]


# ======================================================================================================== transcripts
def mmss(t: float) -> str:
    s = int(t)
    return f"{s // 60:02d}:{s % 60:02d}"


def secs(ts: str) -> int:
    m, s = ts.split(":")
    return int(m) * 60 + int(s)


def render(item: dict) -> str:
    return "\n".join(
        f"[{mmss(ln['t'])}] {ln['spk']}: {ln['text']}" if ln.get("spk") else f"[{mmss(ln['t'])}] {ln['text']}"
        for ln in item["lines"]
    )


def n_words(item: dict) -> int:
    return sum(len(ln["text"].split()) for ln in item["lines"])


def stamps(item: dict) -> list[str]:
    """The distinct [mm:ss] times of the transcript, in order: the only legal citations."""
    out, seen = [], set()
    for ln in item["lines"]:
        s = mmss(ln["t"])
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ======================================================================================================== prompts
SYS_NOTES = """You write notes from video transcripts. Every transcript line starts with its time as [mm:ss].

Write the notes in Markdown, in exactly this layout and nothing else:
# <a short title for the video>

{layout}
Rules:
- Each bullet is one sentence and ends with one to three citations: the times of the transcript lines that support it, written like [04:12] or [04:12] [05:30]. Use only times that appear at the start of transcript lines.
- State only what the transcript supports. Keep numbers, names and claims as they were said; do not add outside facts or advice.
- Write in English and in your own words; quote at most a few words.
- {none_rule}
- No text before the title or after the last section."""


def layout(typ: str, mode: str) -> str:
    rows = []
    for sec, lo, hi in template(typ, mode):
        n = f"{max(lo, 1)} to {hi} bullets"
        rows.append(f"## {sec}\n- <{n}>{' (or the single bullet - None.)' if lo == 0 else ''}\n")
    return "\n".join(rows)


def notes_messages(item: dict, typ: str, mode: str) -> list[dict]:
    has_empty = any(lo == 0 for _, lo, _ in template(typ, mode))
    none_rule = ('If a section that allows it has nothing to report, write the single bullet "- None." under it.'
                 if has_empty else "Every section must have at least one bullet.")  # fmt: skip
    sys = SYS_NOTES.format(layout=layout(typ, mode), none_rule=none_rule)
    user = (f"Video type: {TYPE_NAME[typ]}. Note style: {MODE_NAME[mode]} ({MODE_DEF[mode]}).\n"
            f"Length: {mmss(item['lines'][-1]['t'])}, {n_words(item)} words.\n\nTranscript:\n{render(item)}")  # fmt: skip
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def chat_prompt(msgs: list[dict]) -> str:
    """Qwen3.5 chat markup with thinking closed, exactly as training and every student inference use it."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# ---------------------------------------------------------------------------------------------- router prompts
ROUTE_HEAD_WORDS = 1200


def route_excerpt(item: dict, words: int = ROUTE_HEAD_WORDS) -> str:
    out, n = [], 0
    for ln in item["lines"]:
        out.append((f"{ln['spk']}: " if ln.get("spk") else "") + ln["text"])
        n += len(ln["text"].split())
        if n >= words:
            break
    return " ".join(out)


def route_state(item: dict) -> str:
    return (f"Video length {mmss(item['lines'][-1]['t'])} ({n_words(item)} words).\n"
            f"Opening of the transcript:\n{route_excerpt(item)}")  # fmt: skip


LETTERS = "ABCDEFG"
TYPE_OPTIONS = "\n".join(f"{LETTERS[i]}. {TYPE_NAME[t]}: {TYPE_DEF[t]}" for i, t in enumerate(TYPES))
MODE_OPTIONS = (
    "A. Key points: a short note (about 6 bullets) is enough; the video is light, short or chatty, or makes only a "
    "few points.\nB. Deep research: a detailed multi-section note is needed; the video teaches, explains or argues "
    "many distinct things (concepts, steps, figures, arguments) that would be lost in 6 bullets."
)
ROUTE_TYPE_Q = f"Which kind of video is this?\n{TYPE_OPTIONS}\nAnswer with the letter only."
ROUTE_MODE_Q = (
    f"A viewer wants notes on this video. Which note serves them better?\n{MODE_OPTIONS}\nAnswer with the letter only."
)


def route_messages(item: dict, q: str) -> list[dict]:
    return [{"role": "user", "content": f"{route_state(item)}\n\n{q}"}]


def label_messages(item: dict) -> list[dict]:
    """For the two open labellers: both questions at once, answered as JSON (they see more of the transcript)."""
    q = (f"Video length {mmss(item['lines'][-1]['t'])} ({n_words(item)} words).\nTranscript (start):\n"
         f"{route_excerpt(item, 2500)}\n\nQuestion 1. Which kind of video is this?\n{TYPE_OPTIONS}\n\n"
         f"Question 2. A viewer wants notes on this video. Which note serves them better?\n{MODE_OPTIONS}\n\n"
         'Reply with one line of JSON only, like {"type": "C", "mode": "A"}.')  # fmt: skip
    return [{"role": "user", "content": q}]


def parse_label(text: str) -> tuple[str | None, str | None]:
    for blob in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            d = json.loads(blob)
        except json.JSONDecodeError:
            continue
        t, md = str(d.get("type", "")).strip().upper()[:1], str(d.get("mode", "")).strip().upper()[:1]
        typ = TYPES[LETTERS.index(t)] if t and t in LETTERS else None
        return typ, {"A": "key", "B": "deep"}.get(md)
    return None, None


# ======================================================================================================== note parsing
CITE = re.compile(r"\[(\d{1,3}):(\d{2})\]")
CITE_TAIL = re.compile(r"((?:\s*\[\d{1,3}:\d{2}\])+)\s*\.?\s*$")
BARE = re.compile(r"\b(?:speaker|spk|speaker_)[ _-]?\d+\b", re.IGNORECASE)
NONE_BULLET = "None."


def parse_note(text: str) -> dict:
    """-> {title, sections: [(name, [bullet dicts])], stray: [lines outside the layout], preamble: bool}.
    A bullet is {text, cites: [mm:ss], raw, inner_cites}; text is the sentence without its trailing citations."""
    title, sections, stray, pre = None, [], [], False
    for ln in (text or "").strip().splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("# ") and title is None and not sections:
            title = s[2:].strip()
        elif s.startswith("## "):
            sections.append((s[3:].strip().rstrip(":"), []))
        elif s.startswith(("- ", "* ")) and sections:
            body = s[2:].strip()
            m = CITE_TAIL.search(body)
            cites = [f"{a}:{b}" for a, b in CITE.findall(m.group(1))] if m else []
            sent = body[: m.start()].strip() if m else body
            sections[-1][1].append({"text": sent, "cites": cites, "raw": body, "inner_cites": len(CITE.findall(sent))})
        else:
            if title is None and not sections:
                pre = True
            stray.append(s)
    return {"title": title, "sections": sections, "stray": stray, "preamble": pre}


def bullets(note: dict) -> list[dict]:
    return [b for _, bs in note["sections"] for b in bs if b["text"] != NONE_BULLET]


_SENT_END = re.compile(r"[.!?]\s+(?=[A-Z])")


def n_sentences(text: str) -> int:
    t = re.sub(r"\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|St|No|U\.S|approx)\.", "_", text)
    t = re.sub(r"\d\.\d", "0", t)
    return 1 + len(_SENT_END.findall(t))


# ======================================================================================================== support checks
STOP = set("""a an the and or but if then than so of to in on at by for with from into onto over under about as is are was
were be been being it its this that these those there here he she they them his her their we our you your i me my
not no do does did done have has had having can could will would should may might must also just very more most
some any all each other such what which who whom whose when where why how one two out up down off again further
once only own same too s t don now get got make made like says said say talk talks talked speaker video""".split())  # fmt: skip
_W = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(w: str) -> str:
    for suf in ("ing", "edly", "ed", "ies", "es", "s", "ly"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _W.findall(text.lower()) if w not in STOP and (len(w) > 2 or w.isdigit())}


WIN_BEFORE, WIN_AFTER = 10, 45


def window_lines(item: dict, ts: str, before: int = WIN_BEFORE, after: int = WIN_AFTER) -> list[dict]:
    t = secs(ts)
    return [ln for ln in item["lines"] if t - before <= int(ln["t"]) <= t + after]


def window_text(item: dict, ts: str, before: int = WIN_BEFORE, after: int = WIN_AFTER) -> str:
    return " ".join(
        (f"{ln['spk']}: " if ln.get("spk") else "") + ln["text"] for ln in window_lines(item, ts, before, after)
    )


def lexical_support(item: dict, b: dict) -> float:
    """Share of the bullet's content words found in the union of its cited windows."""
    cw = content_words(b["text"])
    if not cw:
        return 1.0
    win = set()
    for c in b["cites"]:
        win |= content_words(window_text(item, c))
    return len(cw & win) / len(cw)


_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*")
_NAME = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]{2,}\b")
NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
             "fifty": 50, "hundred": 100, "thousand": 1000}  # fmt: skip


def transcript_index(item: dict) -> tuple[str, set[str]]:
    tx = " ".join(((ln.get("spk") or "") + " " + ln["text"]) for ln in item["lines"])
    nums = {n.replace(",", "").rstrip(".") for n in _NUM.findall(tx)}
    return tx.lower(), nums | {"stem:" + _stem(w) for w in _W.findall(tx.lower())}


def invented(b: dict, tx_lower: str, tx_nums: set[str]) -> list[str]:
    """Numbers and mid-sentence capitalised words in a bullet that appear nowhere in the transcript (a capitalised word
    counts as present when its crude stem appears in any case)."""
    bad = []
    for n in _NUM.findall(b["text"]):
        k = n.replace(",", "").rstrip(".")
        if k in tx_nums:
            continue
        if k.isdigit() and any(v == int(k) and re.search(rf"\b{w}\b", tx_lower) for w, v in NUM_WORDS.items()):
            continue
        bad.append(n)
    for nm in _NAME.findall(b["text"]):
        if nm.lower() not in tx_lower and nm.lower() not in STOP and "stem:" + _stem(nm.lower()) not in tx_nums:
            bad.append(nm)
    return bad


SUPPORT_MIN = 0.4


def check_note(item: dict, text: str, typ: str, mode: str) -> dict:
    """Every automatic check on one note. `format_ok` is the template; `ok` adds citations that exist, lexical support
    of every cited window, and nothing invented (the teacher filter)."""
    note = parse_note(text)
    tmpl = template(typ, mode)
    names = [s for s, _ in note["sections"]]
    want = [s for s, _, _ in tmpl]
    errs = []
    if not note["title"]:
        errs.append("no_title")
    if note["preamble"]:
        errs.append("preamble")
    if note["stray"]:
        errs.append("stray_text")
    if names != want:
        errs.append("sections")
    legal = set(stamps(item))
    by = dict(note["sections"])
    for sec, lo, hi in tmpl:
        bs = by.get(sec)
        if bs is None:
            continue
        real = [b for b in bs if b["text"] != NONE_BULLET]
        if len(real) != len(bs) and (lo > 0 or len(bs) != 1):
            errs.append(f"none_misuse:{sec}")
        elif not (max(lo, 1) <= len(real) <= hi) and not (lo == 0 and len(bs) == 1 and not real):
            errs.append(f"count:{sec}")
    bl = bullets(note)
    uncited = sum(1 for b in bl if not b["cites"])
    badcite = sum(1 for b in bl for c in b["cites"] if c not in legal)
    if uncited:
        errs.append("uncited")
    if any(len(b["cites"]) > 3 for b in bl):
        errs.append("too_many_cites")
    if any(n_sentences(b["text"]) > 1 or b["inner_cites"] for b in bl):
        errs.append("multi_sentence")
    raw = text or ""
    for bad, tag in (("```", "code_fence"), ("<think>", "think_tag"), ("</think>", "think_tag")):
        if bad in raw and tag not in errs:
            errs.append(tag)
    if BARE.search(raw):
        errs.append("diarization_label")
    format_ok = not errs and len(bl) > 0
    tx_lower, tx_nums = transcript_index(item)
    sup = [lexical_support(item, b) if b["cites"] and all(c in legal for c in b["cites"]) else 0.0 for b in bl]
    inv = [invented(b, tx_lower, tx_nums) for b in bl]
    n_inv = sum(1 for x in inv if x)
    n_low = sum(1 for s in sup if s < SUPPORT_MIN)
    cited_t = sorted({secs(c) for b in bl for c in b["cites"] if c in legal})
    dur = max(1, int(item["lines"][-1]["t"]))
    return {"format_ok": format_ok, "ok": format_ok and badcite == 0 and n_low == 0 and n_inv == 0,
            "errors": errs, "n_bullets": len(bl), "uncited": uncited, "bad_cites": badcite,
            "n_cites": sum(len(b["cites"]) for b in bl), "support": sup, "low_support": n_low, "invented": n_inv,
            "invented_terms": [t for x in inv for t in x][:10],
            "spread": len({min(9, int(10 * t / dur)) for t in cited_t}) / 10, "words": len(raw.split())}  # fmt: skip


def render_note(note: dict) -> str:
    out = [f"# {note['title']}", ""]
    for name, bs in note["sections"]:
        out.append(f"## {name}")
        out += [
            f"- {b['text']} " + " ".join(f"[{c}]" for c in b["cites"]) if b["cites"] else f"- {b['text']}" for b in bs
        ]
        out.append("")
    return "\n".join(out).strip()


def prune_note(item: dict, text: str) -> tuple[str, int]:
    """Teacher-target repair (plan amendment A2): drop every bullet whose citations are missing or not in the
    transcript, whose cited window has lexical support under SUPPORT_MIN, or that holds an invented number or name.
    A section left empty gets "- None." (check_note then rejects it where the template does not allow that)."""
    note = parse_note(text)
    legal = set(stamps(item))
    tx_lower, tx_nums = transcript_index(item)
    dropped = 0
    for _, bs in note["sections"]:
        keep = []
        for b in bs:
            if b["text"] == NONE_BULLET:
                keep.append(b)
                continue
            ok = b["cites"] and all(c in legal for c in b["cites"])
            ok = ok and lexical_support(item, b) >= SUPPORT_MIN and not invented(b, tx_lower, tx_nums)
            if ok:
                keep.append(b)
            else:
                dropped += 1
        bs[:] = keep or [{"text": NONE_BULLET, "cites": [], "raw": NONE_BULLET, "inner_cites": 0}]
    return render_note(note), dropped


def reward(item: dict, text: str) -> tuple[float, dict]:
    """GRPO reward from the automatic checks only: 0 unless the template holds and every citation exists; then
    0.5 x share of bullets with lexical support + 0.2 x share with nothing invented + 0.3 x timeline spread of the
    citations (tenths of the video cited). QA coverage, the judges and claim faithfulness stay out of the reward."""
    r = check_note(item, text, item["type"], item["mode"])
    if not r["format_ok"] or r["bad_cites"]:
        return 0.0, {"valid": 0, "n_bullets": r["n_bullets"], "spread": r["spread"]}
    n = r["n_bullets"]
    s = 0.5 * (n - r["low_support"]) / n + 0.2 * (n - r["invented"]) / n + 0.3 * r["spread"]
    return s, {"valid": 1, "support": (n - r["low_support"]) / n, "spread": r["spread"], "n_bullets": n}


# ======================================================================================================== contracts
NOT_CONTAINS = ["```", "<think>", "</think>", "As an AI", "I'm sorry", "I cannot", "I can't help"]


def contracts(item: dict, text: str, typ: str, mode: str) -> list[tuple[str, bool]]:
    """Contract tests in the style of an open-source notes app's template-eval crate: each is one named assertion."""
    note = parse_note(text)
    r = check_note(item, text, typ, mode)
    want = [s for s, _, _ in template(typ, mode)]
    out = [("title_first", bool(note["title"]) and not note["preamble"]),
           ("sections_in_order", [s for s, _ in note["sections"]] == want),
           ("no_stray_text", not note["stray"]),
           ("every_bullet_cited", r["uncited"] == 0 and r["n_bullets"] > 0),
           ("citations_exist", r["bad_cites"] == 0),
           ("one_sentence_per_bullet", "multi_sentence" not in r["errors"]),
           ("bullet_counts", not any(e.startswith(("count:", "none_misuse")) for e in r["errors"])),
           ("no_diarization_label", "diarization_label" not in r["errors"])]  # fmt: skip
    return out + [(f"not_contains:{s}", s not in (text or "")) for s in NOT_CONTAINS]


# ======================================================================================================== grammar
def note_grammar(item: dict, typ: str, mode: str) -> str:
    """GBNF-style grammar for guarded decoding: the title line, the exact headings in order, bullet counts, and
    citations drawn only from the transcript's own times. The words of each bullet stay free (no brackets or
    newlines)."""
    tm = template(typ, mode)
    rules = ['root ::= "# " line "\\n\\n" ' + " ".join(f"sec{i}" for i in range(len(tm)))]
    for i, (sec, lo, hi) in enumerate(tm):
        body = f"bullet{{{max(lo, 1)},{hi}}}"
        if lo == 0:
            body = f'("- None.\\n" | {body})'
        sep = "" if i == len(tm) - 1 else ' "\\n"'
        rules.append(f"sec{i} ::= {json.dumps('## ' + sec + chr(10))} {body}{sep}")
    rules += ['bullet ::= "- " sent " " cite (" " cite){0,2} "\\n"',
              "sent ::= [^\\n\\[\\]-] [^\\n\\[\\]]{4,400}",
              "line ::= [^\\n#] [^\\n]{2,120}",
              "cite ::= " + " | ".join(json.dumps(f"[{s}]") for s in stamps(item))]  # fmt: skip
    return "\n".join(rules) + "\n"


# ======================================================================================================== misc
def strip_reasoning(text: str) -> str:
    if "</think>" in (text or ""):
        text = text.split("</think>")[-1]
    return (text or "").strip()


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
