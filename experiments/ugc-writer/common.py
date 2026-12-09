"""Shared paths, prompts, data and statistics for the UGC-writer replication (YouTube Shorts).

The original: an Inkling-2-Mini LoRA that writes UGC ad scripts, trained on public TikTok videos with a views judge
(https://huggingface.co/swunicorn/Inkling-2-Mini-ugc-writer-v1, code + METHODOLOGY.md, no weights; arena data
https://huggingface.co/datasets/swunicorn/ugc-script-arena-v1). Their prompts are kept word for word except the
platform word ("TikTok" -> "YouTube Shorts"), since our videos are YouTube Shorts.

Everything under data/ is private and gitignored (transcripts, briefs, drafts, the rating page). Only video ids,
aggregate numbers and generated scripts are ever published.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLLECTED = HERE / "data"  # the collector's own files (videos.jsonl, candidates, attempts) always live here
# UGC_RUN=<name> keeps a later run apart from the published pilot: every downstream step reads and writes
# data/runs/<name>/ and results/runs/<name>/ instead (the pilot, Model voice Ep 12, used the unnamed default).
RUN = os.environ.get("UGC_RUN", "")
DATA = COLLECTED / "runs" / RUN if RUN else COLLECTED
RESULTS = HERE / "results" / "runs" / RUN if RUN else HERE / "results"
# Frozen video set (user, Dec 5: train on what we have, don't wait for 300/500). The collector keeps appending to
# data/videos.jsonl; every downstream step reads only this snapshot.
VIDEOS = DATA / "videos_frozen.jsonl"
os.environ.setdefault("MODAL_PROFILE", "albertlieyingadrian")

FREE_MINI = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SEED = 0
B = 10_000
MAX_CHARS = 1500  # theirs: long transcripts are cut to this many characters in judge prompts
PLATFORM = "YouTube Shorts"

# ----------------------------------------------------------------------------------------------- their prompts
# writer_common.py BRIEF_INSTRUCTIONS, platform word changed.
BRIEF_THEIRS = (
    f"You write short creative briefs for {PLATFORM} creator videos. Given a video's script, "
    "describe the IDEA behind it so another creator could make their own version: the "
    "product, who the creator is, the angle or story, and the call to action. "
    "Do NOT quote or closely paraphrase any lines from the script. Max 40 words, one line, "
    "in this format:\n"
    "Product: ... | Creator: ... | Angle: ... | CTA: ..."
)
# Ours: the same format, written from product and creator information only; the brief writer never sees the script.
BRIEF_OURS = (
    f"You write short creative briefs for {PLATFORM} creator videos. You are given only the product and the "
    "creator's public channel information, not the video itself. Describe a video idea this creator could make for "
    "this product: the product, who the creator is, an angle or story, and the call to action. "
    "Max 40 words, one line, in this format:\n"
    "Product: ... | Creator: ... | Angle: ... | CTA: ..."
)
# writer_common.py WRITER_INSTRUCTIONS, platform word changed.
WRITER_SYSTEM = (
    f"You are a {PLATFORM} UGC creator. Write the spoken script for a short video from the brief. "
    "Talk like a real person to the camera, open with a strong hook in the first line, and "
    "only write the words that are spoken."
)
QUESTION = {
    # wins_common.py to_decision, platform word changed.
    "views": "Which one got MORE views?",
    # ours: the same frame, asking about likes per view (the like rate), not raw likes (which track views).
    "likes": "Which one got MORE likes per view (a higher share of viewers pressed like)?",
}
CHOICE_DESC = {"views": "got more views", "likes": "got more likes per view"}


def judge_text(pair: dict, target: str = "views") -> str:
    def block(x):
        return (
            f"App or brand: {pair['brand_' + x]}\n"
            f"Caption: {pair['title_' + x]}\n"
            f"Script: {pair['script_' + x][:MAX_CHARS]}"
        )

    return (
        f"Here are the scripts of two {PLATFORM} creator videos that promote apps or products. "
        f"Both got at least 50,000 views. {QUESTION[target]}\n\n"
        f"=== Video A ===\n{block('a')}\n\n=== Video B ===\n{block('b')}"
    )


def logic_gate_text(brief: str, draft: str) -> str:
    """writer_common.py p_on_brief, platform word changed."""
    return (
        f"Brief for a {PLATFORM} creator video:\n{brief}\n\nScript:\n{draft[:2500]}\n\n"
        "Does this script make sense as something a real creator would say, AND does it fit the "
        "brief (right product, roughly the right angle)?"
    )


# ------------------------------------------------------------------------------------------------------ data io
def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()] if path.exists() else []


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def save_json(name: str, obj) -> Path:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")
    return path


def load_json(name: str):
    return json.loads((RESULTS / name).read_text())


def scripts() -> list[dict]:
    """data/scripts.jsonl: one row per kept video (prep.py): id, brand, title, script, views, likes, split, strong."""
    return read_jsonl(DATA / "scripts.jsonl")


def briefs(kind: str) -> dict[str, str]:
    return {b["id"]: b["brief"] for b in read_jsonl(DATA / f"briefs_{kind}.jsonl")}


# ------------------------------------------------------------------------------------------------- checks
def broken(text: str | None) -> bool:
    """writer_common.py broken(), unchanged: too short, or one word/phrase repeated over and over."""
    import itertools
    import re

    words = re.findall(r"[a-z']+", (text or "").lower())
    if len(words) < 15:
        return True
    longest_run = max(len(list(g)) for _, g in itertools.groupby(words))
    return longest_run >= 4 or len(set(words)) / len(words) < 0.3


EVAL_GATE = 0.5  # best_of_8.py GATE


def select(scored: list[dict], words: dict | None = None, real_words: dict | None = None) -> dict[str, dict]:
    """best_of_8.py selection, per brief: drafts that are not gibberish and pass the logic gate (>= 0.5; all drafts if
    none pass), then the views judge's favourite. Returns {id: {"best": k, "first": 0, "n_ok": int}}.
    Given words {(id, k): word count} and real_words {id: word count}, also "matched": the gated draft whose word count
    is closest to the real script's (a length control added on 2026-12-05, after the pilot; ties go to the lower k)."""
    by: dict[str, list[dict]] = {}
    for r in scored:
        by.setdefault(r["id"], []).append(r)
    out = {}
    for rid, rows in by.items():
        rows = sorted(rows, key=lambda r: r["k"])
        ok = [r for r in rows if not r["broken"] and r["gate"] >= EVAL_GATE] or rows
        best = max(ok, key=lambda r: r["views"])
        out[rid] = {"best": best["k"], "first": rows[0]["k"], "n_ok": len(ok)}
        if words is not None and real_words is not None:
            m = min(ok, key=lambda r: (abs(words[(rid, r["k"])] - real_words[rid]), r["k"]))
            out[rid]["matched"] = m["k"]
    return out


WHICH = ("best", "first", "matched")


def n_words(text: str) -> int:
    return len((text or "").split())


def draft_words(arm_kind: str) -> dict:
    """{(id, k): word count} for data/drafts/<arm_kind>.jsonl."""
    return {(d["id"], d["k"]): n_words(d["text"]) for d in read_jsonl(DATA / "drafts" / f"{arm_kind}.jsonl")}


def real_word_counts() -> dict:
    return {s["id"]: n_words(s["script"]) for s in scripts()}


def panel_prompt(text: str) -> str:
    return text + "\n\nAnswer with one letter, A or B."


# ------------------------------------------------------------------------------------------------- statistics
def boot(values, seed: int = SEED) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    return (
        float(v.mean()),
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )


def boot_clustered(values, clusters, seed: int = SEED) -> tuple[float, float, float]:
    """Mean with a 95% interval from resampling whole clusters (brands), for pairs that share a brand."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    keys = sorted(set(c.tolist()))
    groups = [v[c == k] for k in keys]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(B):
        pick = rng.integers(0, len(groups), size=len(groups))
        draws.append(np.concatenate([groups[i] for i in pick]).mean())
    return (
        float(v.mean()),
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    )


def cell(v: tuple[float, float, float], digits: int = 3) -> dict:
    return {
        "value": round(v[0], digits),
        "lo": round(v[1], digits),
        "hi": round(v[2], digits),
    }
