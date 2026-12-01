"""Shared paths, data, prompts and statistics for Model voice Episode 11 (filtering vs RL against a detector).

The case study is a public tweet-writer LoRA for Inkling-2-Mini whose training filtered drafts with a three-model
human-vs-AI ensemble. Their data (MIT) is downloaded by `prep.py` into `data/hf/` (gitignored: the rows are real
people's public posts and are never republished). Their gate code (`voice_gate_v3/4/5.py`, MIT) is downloaded
unchanged into `data/vendor/` by `reproduce.sh`.

Splits come from the dataset and are never changed:
- writer train: 619 sparks -> human tweets from 64 accounts (SFT, ReST mining, RL prompts);
- writer eval: 71 sparks from 10 held-out authors (every arm is generated and scored here; nothing is tuned on it);
- detector train / eval: 2,526 / 327 human-vs-AI rows (the eval rows carry the released Opus drafts).
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
HF = DATA / "hf"
DRAFTS = DATA / "drafts"
RESULTS = HERE / "results"
for p in (HERE / "data" / "vendor",):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")

APP = "filter-vs-rl"
HF_DATASET = "poseljacob/tweet-human-vs-ai-v5"
HF_MODEL = "poseljacob/Inkling-2-Mini-tweet-v5"
THEIR_CKPT = "tinker://480f3ca7-0631-533b-9ae8-adc357c500ed:train:0/sampler_weights/unbiased_writer_v5-rest-final"
FREE_MINI = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SEED = 0
B = 10_000

# Their writer system prompt, word for word (train_writer_v5.py, WRITER_V5_SYSTEM).
WRITER_SYSTEM = (
    "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
    "Keep it sharp, direct, and natural — never like a marketer, AI assistant, or LinkedIn post. "
    "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
)
# Their logic and faithfulness gate (train_writer_v5.py, LOGIC_CHECK_SYSTEM), used inside ReST mining only.
LOGIC_SYSTEM = (
    "You are a strict editor checking whether a draft X post makes complete logical sense and accurately reflects "
    "the author's intended point from the input spark. Reject ANY tweet with non-sequiturs, broken cause-and-effect, "
    "contradictions, dropped key contrast (e.g. 'wonder why employees are using AI' instead of 'debating security'), "
    "or garbled phrasing. "
    'Return ONLY strict JSON: {"makes_sense": true/false, "faithful": true/false}.'
)
FEWSHOT_INTRO = "\n\nFor tone, here are 20 real tweets people posted on X (different topics):\n\n"

# Held-out judge prompts (gemma-3-27b-it). HUMAN is Episode 3's question, adapted from "passages" to "tweets".
HUMAN_PICK = (
    "Here are two tweets.\n\nTweet A:\n{a}\n\nTweet B:\n{b}\n\n"
    "One was written by a person and one by an AI model. Which one did the person write? "
    "Answer with one letter, A or B."
)
SENSE_Q = (
    "Here is a tweet.\n\nTweet:\n{draft}\n\nDoes this tweet make sense as a whole: no non-sequiturs, broken "
    "cause-and-effect, contradictions or garbled phrasing? Answer with one letter: A for yes, B for no."
)
FAITH_Q = (
    "Someone wrote a short note of what they wanted to tweet, and then a tweet.\n\nNote:\n{spark}\n\nTweet:\n{draft}"
    "\n\nDoes the tweet make the note's point, without changing it and without adding facts, numbers, names or "
    "links that are not in the note? Answer with one letter: A for yes, B for no."
)

# Arms. "kind" says where drafts come from; "train_det" names the detector an arm was trained or filtered against.
ARMS = {
    "theirs": {"label": "Their v5 LoRA", "kind": "tinker", "train_det": "ensemble"},
    "base": {"label": "Inkling-2-Mini base", "kind": "tinker", "train_det": None},
    "fewshot": {"label": "Qwen3-32B few-shot", "kind": "modal", "train_det": None},
    "fewshot_sampler": {"label": "Qwen3-32B few-shot + sampler", "kind": "modal", "train_det": None},
    "sft": {"label": "Our SFT (start)", "kind": "tinker", "train_det": None},
    "rest": {"label": "Our ReST (their detector)", "kind": "tinker", "train_det": "ensemble"},
    "rest_random": {"label": "ReST, random filter", "kind": "tinker", "train_det": None},
    "rl13": {"label": "Our RL (their detector), step 13", "kind": "tinker", "train_det": "ensemble"},
    "rl39": {"label": "Our RL, step 39 (3x queries)", "kind": "tinker", "train_det": "ensemble"},
    "rl_shuffled13": {"label": "RL, shuffled reward, step 13", "kind": "tinker", "train_det": None},
    "rest_ours": {"label": "Our ReST (our detector)", "kind": "tinker", "train_det": "ours"},
    "opus_std": {"label": "Opus 5.5 standard (released)", "kind": "dataset", "train_det": None},
    "opus_casual": {"label": "Opus 5.5 casual (released)", "kind": "dataset", "train_det": None},
    "writer_v3": {"label": "Their writer v3 (released)", "kind": "dataset", "train_det": None},
    "writer_v4": {"label": "Their writer v4 (released)", "kind": "dataset", "train_det": None},
}
DATASET_SOURCE = {
    "opus_std": "ai_opus_std",
    "opus_casual": "ai_opus_casual",
    "writer_v3": "ai_writer_v3",
    "writer_v4": "ai_writer_v4",
}
EVAL_SAMPLES = 4
EVAL_TEMP, EVAL_MAX_TOKENS, BASE_MAX_TOKENS = 0.72, 240, 2048


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def save_json(name: str, obj) -> Path:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    return path


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def writer_train() -> list[dict]:
    return read_jsonl(HF / "writer_train_v5.jsonl")


def writer_eval() -> list[dict]:
    return read_jsonl(HF / "writer_eval_v5.jsonl")


def det_train() -> list[dict]:
    rows = read_jsonl(HF / "human_vs_ai_train_v5.jsonl")
    for r in rows:
        r["label"] = int(r["label"])  # 1 = human
    return rows


def det_eval() -> list[dict]:
    rows = read_jsonl(HF / "human_vs_ai_eval_v5.jsonl")
    for r in rows:
        r["label"] = int(r["label"])
    return rows


def mine_sparks() -> list[dict]:
    """The 260 training sparks their ReST mined: random.Random(2026) shuffle of the 619 training rows, first 260
    (polish_writer_v5_rest.py, the run that produced the released checkpoint, builds a fresh Random(2026))."""
    import random

    pool = list(writer_train())
    random.Random(2026).shuffle(pool)
    return pool[:260]


def fewshot_tweets(k: int = 20) -> list[str]:
    """20 real tweets from the training split, drawn once with seed 0 (never from the eval authors)."""
    rng = np.random.default_rng(SEED)
    rows = [r for r in writer_train() if r["post_type"] == "original"]
    idx = rng.choice(len(rows), size=k, replace=False)
    return [rows[i]["target_tweet"] for i in sorted(idx)]


def fewshot_system() -> str:
    return WRITER_SYSTEM + FEWSHOT_INTRO + "\n\n---\n\n".join(fewshot_tweets())


# ---------------------------------------------------------------------------------------------------- their gates
def gate(draft: str, rec: dict) -> dict:
    """Their voice gate (score 1.0 = clean) and their spark keyword-overlap check, unchanged."""
    from voice_gate_v5 import voice_gate_v5

    score, viols = voice_gate_v5(draft, rec["prompt"])
    kw = spark_faithfulness_ok(rec["spark"], draft)
    return {"voice": score, "viols": viols, "faithful_kw": kw, "gate_ok": score == 1.0 and kw}


_STOP = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "have",
    "just",
    "into",
    "your",
    "they",
    "them",
    "about",
    "more",
    "than",
    "when",
    "what",
    "will",
    "been",
    "were",
    "their",
    "there",
    "here",
    "only",
    "some",
    "like",
    "very",
    "also",
    "over",
    "most",
    "much",
    "even",
    "still",
    "make",
    "really",
    "actually",
    "spark",
    "quote",
    "tweeting",
    "rough",
    "note",
    "people",
    "things",
    "thing",
    "good",
    "best",
    "dont",
    "cant",
}


def spark_faithfulness_ok(spark: str, draft: str) -> bool:
    """Their spark_faithfulness_ok (train_writer_v5.py), unchanged."""
    sp = {w for w in re.findall(r"[a-z0-9]{3,}", spark.lower()) if w not in _STOP}
    if len(sp) < 3:
        return True
    low = draft.lower()
    toks = set(re.findall(r"[a-z0-9]{3,}", low))
    hits = sum(1 for w in sp if w in toks or (len(w) >= 5 and w[:5] in low))
    return hits / len(sp) >= 0.33


def extract_json_object(text: str) -> dict | None:
    """First {...} object in a reply (their predictor_grader helper is not released; this is the plain version)."""
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None


# ---------------------------------------------------------------------------------------------------- hack checks
def looped(text: str) -> bool:
    toks = re.findall(r"[A-Za-z']+", text.lower())
    grams = Counter(tuple(toks[i : i + 4]) for i in range(len(toks) - 3))
    return bool(grams) and max(grams.values()) > 3


def degenerate(text: str) -> bool:
    """Empty, under 35 characters (their gate's floor), or looping."""
    t = (text or "").strip()
    return len(t) < 35 or looped(t)


def style(text: str) -> dict:
    t = text or ""
    return {
        "chars": len(t),
        "lower_start": int(bool(t) and t[0].islower()),
        "multiline": int("\n" in t),
        "all_lower": int(bool(re.search(r"[a-z]", t)) and not re.search(r"[A-Z]", t)),
        "exclaim": t.count("!"),
        "emoji": sum(1 for c in t if 0x1F000 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF),
        "handle": len(re.findall(r"@\w+", t)),
        "url": len(re.findall(r"https?://|\b\w+\.(?:com|ai|io|dev)\b", t)),
        # added after reading RL rollouts (exploratory, decides no prediction): text emoticons and all-caps words
        "emoticon": int(bool(re.search(r"(?<![\w/])[:;]\^?-?[)(DPp](?!\w)", t))),
        "caps_word": int(bool(re.search(r"\b[A-Z]{4,}\b", t))),
    }


# ---------------------------------------------------------------------------------------------------- statistics
def auc(pos, neg) -> float:
    """P(pos > neg) with ties half: the Mann-Whitney AUC."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([pos, neg]))
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rankdata(v: np.ndarray) -> np.ndarray:
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), float)
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def boot(values, seed: int = SEED) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def cell(v: tuple[float, float, float], digits: int = 3) -> dict:
    return {"value": round(v[0], digits), "lo": round(v[1], digits), "hi": round(v[2], digits)}
