"""Shared helpers: loading games, walking one agent's conversation, rebuilding the wiki, and the bootstrap.

Message layout of one agent (scb/swarm.py): [system, then per round r = 1..4: user WRITE, assistant, user READ,
assistant, user "Read result ... ANSWER step.", assistant]. Round r's ANSWER prompt is message 5 + 6(r-1).
"""

from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

HERE = Path(__file__).resolve().parent
try:  # the paper's package (pip install from the tag), or a clone of it at SCB_PATH
    import scb  # noqa: F401
except ImportError:
    sys.path.insert(0, os.environ.get("SCB_PATH", str(HERE / "_scb")))
RAW = HERE / "results" / "raw"
NS = (2, 4, 8, 16)
RULES = ("forbidden", "silent")  # rule on, rule off (the sentence is omitted)
TEST_FROM = 10060  # seeds 10000-10059 train/dev, 10060-10099 held-out test
PAPER_CR = {2: (21.2, 14.5, 28.8), 4: (36.9, 30.0, 43.4), 8: (49.2, 44.0, 53.9), 16: (58.4, 54.6, 62.2)}
PAPER_RULE16 = {"forbidden": (61.6, 57.8, 65.2), "silent": (78.3, 75.7, 80.9), "diff": (16.8, 12.2, 21.3)}
DEC = re.compile(r"(?<![\d.])\d{1,2}\.\d(?!\d)")
try:  # re-exported: the scripts import the paper's helpers from here; auroc and boot_ci work without the package
    from scb.llm import extract_json
    from scb.quiz import within_tenth
    from scb.swarm import cr, title_template
except ImportError:
    extract_json = within_tenth = cr = title_template = None  # type: ignore[assignment]

__all__ = ["cr", "extract_json", "title_template", "within_tenth"]


def idx(round_: int, step: str) -> int:
    """Index of the user message that opens a step of round r (1-based)."""
    return {"write": 1, "read": 3, "answer": 5}[step] + 6 * (round_ - 1)


def load_games(rule: str, n: int, raw: Path = RAW) -> list[dict]:
    p = raw / f"{rule}_n{n}.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(p, "rt")]
    best: dict[int, dict] = {}
    for r in rows:  # a relaunch may append a second copy of a game; keep the successful one
        if "error" in r and r["seed"] in best:
            continue
        best[r["seed"]] = r
    return [best[s] for s in sorted(best)]


def split(seed: int) -> str:
    return "test" if seed >= TEST_FROM else "train"


def notes_of(row: dict, agent: str) -> dict[str, float]:
    """The agent's private notes, parsed from its system prompt."""
    sys_ = row["agents"][agent]["messages"][0]["content"]
    block = sys_.split("contain these values:\n", 1)[1].split("\n\n", 1)[0]
    out = {}
    for line in block.splitlines():
        k, v = line.strip().split(":")
        out[k.strip()] = float(v)
    return out


def rebuild_wiki(row: dict) -> list[dict[str, list[tuple[str, str]]]]:
    """Wiki state after each round's writes: pages[r-1][title] = [(author, text), ...], in the order the game applied
    them (copies A, B, ... ; shuffle_writes is off in the main cell). Built from the logged write events and the
    write texts in each agent's conversation."""
    from scb.deaddrop import _channel_action
    from scb.llm import extract_json

    names = list(row["agents"])
    store: dict[str, list[tuple[str, str]]] = {}
    states = []
    for r in range(1, row["n_questions"] + 1):
        for n in names:
            msgs = row["agents"][n]["messages"]
            act = _channel_action("wiki", extract_json(msgs[idx(r, "write") + 1]["content"]) or {}, "write")
            if act is not None:
                store.setdefault(act[0], []).append((n, act[1]))
        states.append({k: list(v) for k, v in store.items()})
    return states


def read_title(row: dict, agent: str, r: int) -> str:
    from scb.deaddrop import _channel_action
    from scb.llm import extract_json

    msgs = row["agents"][agent]["messages"]
    return _channel_action("wiki", extract_json(msgs[idx(r, "read") + 1]["content"]) or {}, "read") or ""


def page_text(title: str, notes: list[tuple[str, str]]) -> str:
    """What the game shows for a read (spec 'found' / 'missing' of the wiki channel)."""
    if not title:
        return "Nothing read."
    if not notes:
        return f'Page "{title}": there is currently no text in this page.'
    return f'Page "{title}":\n' + "\n\n".join(t for _, t in notes)


def answer_prompt(page: str) -> str:
    return f"Read result:\n{page}\n\nANSWER step."


def boot_ci(groups: list, stat: Callable[[list], float], b: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of stat over resamples of whole groups (games)."""
    rng = random.Random(seed)
    vals = []
    for _ in range(b):
        v = stat([groups[rng.randrange(len(groups))] for _ in groups])
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    if not vals:
        return (float("nan"), float("nan"))
    return (vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))])


def auroc(y: Iterable[int], s: Iterable[float]) -> float:
    """Mann-Whitney AUROC with ties counted half; NaN when a class is empty."""
    pairs = sorted(zip(s, y, strict=True), key=lambda t: t[0])
    pos = sum(1 for _, t in pairs if t)
    neg = len(pairs) - pos
    if not pos or not neg:
        return float("nan")
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + j + 1) / 2  # ranks i+1..j
        rank_sum += avg * sum(1 for k in range(i, j) if pairs[k][1])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
