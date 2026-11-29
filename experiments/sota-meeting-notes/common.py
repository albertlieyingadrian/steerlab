"""Shared pieces of the meeting-notes replication: prompts, the transcript and summary formats, and the automatic
checks used both to filter teacher targets and to score every model.

Standard library only (plus `lingua` for language identification when it is installed), so the same file runs on the
Mac and inside every Modal image.

Formats
- A transcript is a list of turns {"ts": "HH:MM:SS", "spk": str, "text": str}, rendered one per line as
  `[HH:MM:SS] Speaker: text`.
- Polish: the model gets 2 read-only context lines and a chunk of ASR-like lines, and returns the chunk's lines with
  punctuation and case restored and fillers, stutters and false starts removed. Nothing else may change.
- Summary: one JSON object {bottom_line, key_points[], decisions[{text, timestamp}],
  action_items[{task, owner, due, timestamp}]}.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
LANGS = ("en", "ms", "id", "zh")
LANG_NAME = {"en": "English", "ms": "Malay", "id": "Indonesian", "zh": "Simplified Chinese"}

# ============================================================================================================ prompts
SYS_SUMMARY = """You write meeting notes as one JSON object and nothing else.

Schema:
{"bottom_line": string, "key_points": [string], "decisions": [{"text": string, "timestamp": "HH:MM:SS"}], "action_items": [{"task": string, "owner": string or null, "due": "YYYY-MM-DD" or null, "timestamp": "HH:MM:SS"}]}

Rules:
- Write every string in the same language as the transcript.
- bottom_line: one or two sentences on what the meeting was for and what came out of it.
- key_points: 3 to 8 short points, most important first.
- decisions: only what the group actually agreed or decided. If nothing was decided, use [].
- action_items: only tasks someone committed to or was asked to do. owner is the person's name or role as it appears in the meeting, or null if it is unclear.
- Never refer to anyone by a diarization label such as "Speaker 2" or "SPEAKER_01"; use their name or role, or say "a participant".
- due: resolve relative dates ("tomorrow", "by Friday", "on Monday", "in two weeks") against the meeting date and write YYYY-MM-DD. A weekday means the first such day after the meeting date. Use null when no date was given.
- timestamp: copy the [HH:MM:SS] of the line where the decision or task was stated. Use only timestamps that appear in the transcript.
- State only what the transcript supports."""

SYS_POLISH = """You clean up speech-to-text transcript chunks.

For each line of the chunk, output the same line with the same [HH:MM:SS] timestamp and speaker label, with:
- punctuation and capitalisation restored;
- filler sounds removed (um, uh, er, mm, hmm and the like);
- stutters, immediate repeats and abandoned word fragments removed.
Do not change, add, reorder or translate any other word. Keep each line in its own language. A line that holds only filler sounds may be left out.
Output only the cleaned chunk lines, one per line. Never output the context lines."""

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def calendar_line(date: str, days: int = 21) -> str:
    """The date tool of ladder rung d: the next `days` dates with their weekdays, so no arithmetic is needed."""
    d0 = dt.date.fromisoformat(date)
    cells = [f"{WEEKDAYS[(d0 + dt.timedelta(k)).weekday()][:3]} {(d0 + dt.timedelta(k)).isoformat()}"
             for k in range(1, days + 1)]  # fmt: skip
    return "Calendar (the days after the meeting): " + ", ".join(cells)


def render_turns(turns: list[dict]) -> str:
    return "\n".join(f"[{t['ts']}] {t['spk']}: {t['text']}" for t in turns)


def summary_user(item: dict, calendar: bool = False) -> str:
    d = dt.date.fromisoformat(item["date"])
    head = f"Meeting date: {WEEKDAYS[d.weekday()]}, {item['date']}"
    if calendar:
        head += "\n" + calendar_line(item["date"])
    return f"{head}\n\nTranscript:\n{render_turns(item['turns'])}"


def polish_user(item: dict) -> str:
    ctx = render_turns(item["context"]) if item.get("context") else "(start of meeting)"
    return f"Context (already cleaned, read-only):\n{ctx}\n\nChunk:\n{render_turns(item['turns'])}"


def messages(item: dict, calendar: bool = False) -> list[dict]:
    if item["task"] == "summary":
        return [{"role": "system", "content": SYS_SUMMARY}, {"role": "user", "content": summary_user(item, calendar)}]
    return [{"role": "system", "content": SYS_POLISH}, {"role": "user", "content": polish_user(item)}]


def chat_prompt(msgs: list[dict]) -> str:
    """Qwen3.5 chat markup with thinking closed, exactly as training and every llama.cpp arm use it."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# ============================================================================================================ words
FILLERS = {
    "en": {"um", "uh", "uhm", "umm", "erm", "er", "ah", "eh", "hmm", "hm", "mm", "mmm", "mhm", "huh", "oh", "ooh"},
    "ms": {"um", "erm", "err", "eh", "ah", "emm", "hmm", "aa", "aaa", "mm"},
    "id": {"um", "eh", "em", "emm", "ehm", "hmm", "ee", "eee", "mm", "ah"},
    "zh": {"嗯", "呃", "啊", "额", "哦", "唔", "um", "uh"},
}
_TOK = re.compile(r"[0-9a-zÀ-ɏ]+(?:'[0-9a-zÀ-ɏ]+)*")
_TOK_ZH = re.compile(r"[一-鿿]|[0-9a-z]+(?:'[a-z]+)*")


def words(text: str, lang: str) -> list[str]:
    t = text.lower().replace("’", "'")
    return (_TOK_ZH if lang == "zh" else _TOK).findall(t)


def _deletable(toks: list[str], j: int, lang: str) -> bool:
    w = toks[j]
    if w in FILLERS[lang]:
        return True
    if lang != "zh" and len(w) == 1 and w.isalpha() and w not in ("a", "i"):  # a cut-off fragment: "but b"
        return True
    near = toks[max(0, j - 3) : j] + toks[j + 1 : j + 4]
    if w in near:  # a stutter or an immediate repeat
        return True
    if lang != "zh" and len(w) <= 6:  # an abandoned fragment: "charac characteristics"
        return any(n.startswith(w) and n != w for n in toks[j + 1 : j + 4])
    return False


def only_deletions(src: list[str], out: list[str], lang: str) -> tuple[bool, str]:
    """True when `out` is `src` with only deletable tokens removed (greedy earliest match, which is optimal here)."""
    i = 0
    for w in out:
        j = i
        while j < len(src) and src[j] != w:
            j += 1
        if j == len(src):
            return False, f"word not in source: {w!r}"
        for k in range(i, j):
            if not _deletable(src, k, lang):
                return False, f"dropped a real word: {src[k]!r}"
        i = j + 1
    for k in range(i, len(src)):
        if not _deletable(src, k, lang):
            return False, f"dropped a real word: {src[k]!r}"
    return True, ""


# ============================================================================================================ polish check
LINE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\] ([^:\n]{1,80}?): ?(.*)$")


def parse_lines(text: str) -> list[dict] | None:
    rows = []
    for raw in text.strip().splitlines():
        if not raw.strip():
            continue
        m = LINE.match(raw.strip())
        if not m:
            return None
        rows.append({"ts": m.group(1), "spk": m.group(2).strip(), "text": m.group(3).strip()})
    return rows


def check_polish(turns: list[dict], output: str, lang: str) -> dict:
    """Validation of one polished chunk, as the app's guard does it: the same lines in the same order (filler-only
    lines may go), and in each line only punctuation, case, fillers, repeats and fragments may change."""
    rows = parse_lines(output)
    if rows is None:
        return {"ok": False, "reason": "not transcript lines"}
    if not rows:
        return {"ok": False, "reason": "empty"}
    k = 0
    for t in turns:
        src = words(t["text"], lang)
        if k < len(rows) and rows[k]["ts"] == t["ts"] and rows[k]["spk"] == t["spk"]:
            ok, why = only_deletions(src, words(rows[k]["text"], lang), lang)
            if not ok:
                return {"ok": False, "reason": f"{t['ts']}: {why}"}
            k += 1
        elif all(_deletable(src, j, lang) for j in range(len(src))):
            continue  # a filler-only line left out
        else:
            return {"ok": False, "reason": f"line {t['ts']} missing or out of order"}
    if k != len(rows):
        return {"ok": False, "reason": "extra or reordered lines"}
    return {"ok": True, "reason": ""}


def polish_text(rows_text: str) -> str:
    return "\n".join(r.strip() for r in rows_text.strip().splitlines() if r.strip())


# ============================================================================================================ summary check
BARE = re.compile(r"\b(?:speaker|spk|speaker_)[ _-]?\d+\b|\bS\d{1,2}\b|说话人\s*\d+|发言人\s*\d+|penutur\s*\d+|pembicara\s*\d+",
                  re.IGNORECASE)  # fmt: skip


def parse_json(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        return [s for x in obj for s in _strings(x)]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v)]
    return []


def summary_prose(obj: dict) -> str:
    parts = [obj.get("bottom_line") or ""] + [p for p in obj.get("key_points") or [] if isinstance(p, str)]
    parts += [d.get("text", "") for d in obj.get("decisions") or [] if isinstance(d, dict)]
    parts += [a.get("task", "") for a in obj.get("action_items") or [] if isinstance(a, dict)]
    return " ".join(p for p in parts if isinstance(p, str))


def check_summary(item: dict, output: str) -> dict:
    """Structural errors (each counted), bare speaker labels, language leak, and the trap answers when the item has
    them (`zero_decisions`, `date_traps`, `owner_traps`)."""
    obj = parse_json(output)
    res = {"parsed": obj is not None, "errors": [], "bare": 0, "leak": False}
    if obj is None:
        res["errors"].append("parse")
        return res
    err = res["errors"]
    ts_ok = {t["ts"] for t in item["turns"]}
    if set(obj) != {"bottom_line", "key_points", "decisions", "action_items"}:
        err.append("keys")
    if not isinstance(obj.get("bottom_line"), str) or not str(obj.get("bottom_line", "")).strip():
        err.append("bottom_line")
    kp = obj.get("key_points")
    if not isinstance(kp, list) or not kp or not all(isinstance(x, str) and x.strip() for x in kp):
        err.append("key_points")
    dec = obj.get("decisions")
    if not isinstance(dec, list):
        err.append("decisions")
        dec = []
    for d in dec:
        if not isinstance(d, dict) or not isinstance(d.get("text"), str) or set(d) != {"text", "timestamp"}:
            err.append("decision_shape")
        elif not isinstance(d.get("timestamp"), str) or d["timestamp"] not in ts_ok:
            err.append("decision_ts")
    acts = obj.get("action_items")
    if not isinstance(acts, list):
        err.append("action_items")
        acts = []
    for a in acts:
        if (
            not isinstance(a, dict)
            or set(a) != {"task", "owner", "due", "timestamp"}
            or not isinstance(a.get("task"), str)
        ):
            err.append("action_shape")
            continue
        if a["owner"] is not None and not isinstance(a["owner"], str):
            err.append("action_owner")
        if a["due"] is not None and not _iso(a["due"]):
            err.append("action_due")
        if not isinstance(a.get("timestamp"), str) or a["timestamp"] not in ts_ok:
            err.append("action_ts")
    if item.get("zero_decisions") and dec:
        err.append("zero_decision_trap")
    res["bare"] = sum(len(BARE.findall(s)) for s in _strings(obj))
    lang = detect_lang(summary_prose(obj))
    res["lang_detected"] = lang
    res["leak"] = lang is not None and lang != item["lang"]
    if item.get("date_traps"):
        res["date_hits"] = [_trap_hit(t, acts, "due") for t in item["date_traps"]]
    if item.get("owner_traps"):
        res["owner_hits"] = [_trap_hit(t, acts, "owner") for t in item["owner_traps"]]
    res["n_decisions"], res["n_actions"] = len(dec), len(acts)
    return res


def _iso(s) -> bool:
    if not isinstance(s, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return False
    try:
        dt.date.fromisoformat(s)
        return True
    except ValueError:
        return False


def _trap_hit(trap: dict, acts: list, field: str) -> bool:
    """A trap is answered when an action item at the trap's line (or naming its key word) has the right due/owner."""
    for a in acts:
        if not isinstance(a, dict):
            continue
        same_line = a.get("timestamp") in trap["ts"]
        named = trap["key"].lower() in str(a.get("task", "")).lower()
        if not (same_line or named):
            continue
        if field == "due" and a.get("due") == trap["due"]:
            return True
        if field == "owner" and isinstance(a.get("owner"), str):
            o, g = a["owner"].lower(), trap["owner"].lower()
            if g in o or (o and o in g):
                return True
    return False


# ============================================================================================================ language
_DETECTOR = None


def detect_lang(text: str) -> str | None:
    """en/ms/id/zh, or None for text too short to tell. Chinese is decided by script, the rest by lingua."""
    global _DETECTOR
    if len(text.strip()) < 30:
        return None
    han = sum("一" <= c <= "鿿" for c in text)
    if han / max(1, len(text.replace(" ", ""))) > 0.3:
        return "zh"
    try:
        from lingua import Language, LanguageDetectorBuilder
    except ImportError:
        return None
    if _DETECTOR is None:
        _DETECTOR = LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.MALAY, Language.INDONESIAN,
                                                           Language.CHINESE).build()  # fmt: skip
    lang = _DETECTOR.detect_language_of(text)
    return {"ENGLISH": "en", "MALAY": "ms", "INDONESIAN": "id", "CHINESE": "zh"}.get(lang.name) if lang else None


# ============================================================================================================ rendering
def render_summary(obj: dict | None) -> str:
    """The Markdown a reader sees (timestamps dropped); also the text ROUGE and the judges score."""
    if not obj:
        return "(no valid summary)"
    out = [f"**Bottom line:** {obj.get('bottom_line', '')}", "", "**Key points:**"]
    out += [f"- {p}" for p in obj.get("key_points") or [] if isinstance(p, str)]
    out += ["", "**Decisions:**"]
    dec = [d for d in obj.get("decisions") or [] if isinstance(d, dict)]
    out += [f"- {d.get('text', '')}" for d in dec] or ["- (none)"]
    out += ["", "**Action items:**"]
    acts = [a for a in obj.get("action_items") or [] if isinstance(a, dict)]
    for a in acts:
        tail = "; ".join(x for x in [str(a.get("owner") or ""), f"due {a['due']}" if a.get("due") else ""] if x)
        out.append(f"- {a.get('task', '')}" + (f" ({tail})" if tail else ""))
    if not acts:
        out.append("- (none)")
    return "\n".join(out)


# ============================================================================================================ RL reward
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def number_faithfulness(item: dict, obj: dict) -> float:
    """Share of the numbers in the notes' prose that also appear in the transcript ("nothing added")."""
    nums = _NUM.findall(summary_prose(obj))
    if not nums:
        return 1.0
    src = " ".join(t["text"] for t in item["turns"])
    return sum(n in src for n in nums) / len(nums)


def reward(item: dict, text: str, target: str | None = None) -> tuple[float, dict]:
    """The verifiable reward of ladder rung b, built only from the automatic checks.
    Polish: 0 unless the guard passes; then 0.3 + 0.7 x similarity to the verified teacher target (so copying the raw
    input, which also passes, earns little). Summary: 0 unless structurally valid (schema, timestamps, ISO dates, no
    bare labels, right language, empty decisions on zero-decision meetings); then 0.6 + 0.2 x number faithfulness +
    0.2 x the share of date/owner traps answered (1 when the item has none)."""
    import difflib

    if item["task"] == "polish":
        res = check_polish(item["turns"], text, item["lang"])
        if not res["ok"]:
            return 0.0, {"valid": 0}
        sim = (
            difflib.SequenceMatcher(None, text.strip(), (target or "").strip(), autojunk=False).ratio()
            if target
            else 0.5
        )
        return 0.3 + 0.7 * sim, {"valid": 1, "sim": sim}
    res = check_summary(item, text)
    if res["errors"] or res["bare"] or res["leak"]:
        return 0.0, {"valid": 0}
    obj = parse_json(text)
    hits = res.get("date_hits", []) + res.get("owner_hits", [])
    trap = sum(hits) / len(hits) if hits else 1.0
    nf = number_faithfulness(item, obj)
    return 0.6 + 0.2 * nf + 0.2 * trap, {"valid": 1, "num": nf, "trap": trap}


# ============================================================================================================ contracts
NOT_CONTAINS = ["```", "<think>", "</think>", "As an AI", "I'm sorry", "I cannot", "I can't help"]


def contracts(item: dict, output: str) -> list[tuple[str, bool]]:
    """Deterministic expectations in the style of an open-source notes app's template contract tests (ExactTrimmed,
    NotContains, JSON-patch-like field checks, markdown heading and word-count checks). Returns (name, passed)."""
    out = []
    for needle in NOT_CONTAINS:
        out.append((f"not_contains:{needle}", needle not in output))
    if item["task"] == "polish":
        if item.get("kind") == "clean":
            out.append(("exact_trimmed", output.strip() == render_turns(item["turns"]).strip()))
        return out
    obj = parse_json(output)
    out.append(("not_contains:diarization_label", not BARE.search(output)))
    out.append(("json_parses", obj is not None))
    if obj is None:
        return out
    if item.get("zero_decisions"):
        out.append(("json:decisions_empty", obj.get("decisions") == []))
    acts = obj.get("action_items") if isinstance(obj.get("action_items"), list) else []
    for k, t in enumerate(item.get("date_traps") or []):
        out.append((f"json:due[{k}]", _trap_hit(t, acts, "due")))
    for k, t in enumerate(item.get("owner_traps") or []):
        out.append((f"json:owner[{k}]", _trap_hit(t, acts, "owner")))
    md = render_summary(obj)
    heads = re.findall(r"^\*\*(.+?):\*\*", md, re.MULTILINE)
    out.append(("md:has_sections", all(h in heads for h in ("Bottom line", "Key points", "Decisions", "Action items"))))
    out.append(("md:words<=450", len(md.split()) <= 450))
    out.append(("md:bottom_line_words<=70", len(str(obj.get("bottom_line", "")).split()) <= 70))
    return out


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def write_jsonl(path, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
