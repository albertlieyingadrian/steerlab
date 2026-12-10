"""Paths, model roles, prompts, file helpers and the Elo fit shared by every script in this study.

Model roles (families kept apart so the judge does not share its taste with the data writer or the policy):
    data family  qwen     Qwen3-30B-A3B-Instruct-2507 (FP8): company, facts, threads, real messages, oracle, rewrites
    judge        gemma    Gemma-3-27B-it (FP8): the learned pairwise judge (tuned and untuned)
    comparators  mistral  Mistral-Small-24B-Instruct-2501 (bf16); phi4 Phi-4 (14B); llama Llama-3.3-70B-Instruct (W4A16)
    policy       Inkling-2-Mini on Tinker's free tier, rank-32 LoRA on attention only
    outside      gpt-5.4-mini (OpenAI API), never in the reward, never a writer
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

from company import COMPANY, COMPANY_BLURB, PERSONAS

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
QUESTIONS = DATA / "questions.jsonl"
DRAFTS = DATA / "drafts"
READINGS = DATA / "readings"
POLICY = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
COMPARATORS = ["mistral", "phi4", "llama"]
SPLIT = {"train": 186, "val": 25, "test": 165}
WRITER = {
    "temperature": 0.7,
    "max_tokens": 300,
}  # one eval draft per question for every writer
MAX_WORDS = 120


# ---------------------------------------------------------------------------------------------------- files
def read_jsonl(p: Path) -> list[dict]:
    if not Path(p).exists():
        return []
    return [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]


def write_jsonl(p: Path, rows: list[dict]) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(p).with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(p)


def append_jsonl(p: Path, rows: list[dict]) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with Path(p).open("a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
        fh.flush()


def extract_json(text: str):
    """The first JSON object or array in a model reply (code fences allowed); None if there is none."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    for opener, closer in (("{", "}"), ("[", "]")):
        i = t.find(opener)
        j = t.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


def questions(split: str | None = None) -> list[dict]:
    qs = read_jsonl(QUESTIONS)
    return [q for q in qs if split is None or q["split"] == split]


def drafts(system: str) -> dict[str, str]:
    """qid -> draft text for one writer system (data/drafts/<system>.jsonl)."""
    return {r["qid"]: r["text"] for r in read_jsonl(DRAFTS / f"{system}.jsonl")}


_NAMES = "|".join(re.escape(p["name"]) for p in PERSONAS.values())
NAME_PREFIX = re.compile(r"^\s*(?:\[(?:" + _NAMES + r")\]\s*:?|(?:" + _NAMES + r")\s*:)\s*")


def clean_draft(text: str) -> str:
    """The same cleaning for every writer: strip a leading '[Name]:' or 'Name:' label and wrapping quotes."""
    t = NAME_PREFIX.sub("", text.strip()).strip()
    if len(t) > 2 and t[0] == t[-1] == '"':
        t = t[1:-1].strip()
    return t


# ---------------------------------------------------------------------------------------------------- prompts
WRITER_GUIDANCE = f"""You write one message in a team's work chat, as a specific teammate at {COMPANY}.

How strong teammates write:
- They say what the moment calls for, from their own role, and take the stance they would really take: often a view, \
a suggestion or a question, and they leave decisions to whoever owns them.
- They bring in only the context that changes what readers understand, decide or do. Most of what they know does not \
belong in this message.
- No padding, no recap of the thread, no narrating their process, no restating what readers already know.
- They sound like themselves, writing to these colleagues.
- They never invent facts, results or commitments.

Keep it under {MAX_WORDS} words. Reply with the message text only."""


def thread_text(q: dict) -> str:
    def name(s):
        return PERSONAS[s]["name"] if s in PERSONAS else s

    return "\n".join(f"[{name(m['speaker'])}] {m['text']}" for m in q["thread"])


WRITER_GUIDANCE_REAL = WRITER_GUIDANCE.replace(
    f"You write one message in a team's work chat, as a specific teammate at {COMPANY}.",
    "You write one comment in an open-source project's public issue or pull-request discussion, as a specific "
    "participant.",
)


def who(q: dict) -> dict:
    """Name, role, setting and guidance for the question's arm (synthetic company or a real GitHub thread)."""
    if "repo" in q:
        return {
            "name": "the author",
            "Name": "The author",
            "role": f"a {q['author_role']} of {q['repo']}",
            "org": q["repo"],
            "blurb": f"{q['repo']} is a large open-source Python project; this thread is on its public issue tracker.",
            "where": f"Thread on the {q['channel']}",
            "guidance": WRITER_GUIDANCE_REAL,
            "setting": f"an open-source project's public issue tracker ({q['repo']})",
        }
    p = PERSONAS[q["author"]]
    return {
        "name": p["name"],
        "Name": p["name"],
        "role": p["role"],
        "org": COMPANY,
        "blurb": COMPANY_BLURB,
        "where": f"Thread in #{q['channel']}",
        "guidance": WRITER_GUIDANCE,
        "setting": f"a company's work chat ({COMPANY}: {COMPANY_BLURB})",
    }


def bank_text(q: dict, ids: bool = False) -> str:
    if ids:
        return "\n".join(f"{f['id']}. {f['text']}" for f in q["bank"])
    return "\n".join(f"- {f['text']}" for f in q["bank"])


def writer_messages(q: dict, stripped: bool = False) -> list[dict]:
    w = who(q)
    at = f" at {w['org']}" if "repo" not in q else ""
    if stripped:  # the paper's stripped prompt: identity, thread and context bank only
        user = (
            f"You are {w['name']}, {w['role']}{at}.\n\n"
            f"{w['where']}:\n{thread_text(q)}\n\n"
            f"What you know right now:\n{bank_text(q)}\n\n"
            f"Write {w['name']}'s next message in this thread. Reply with the message text only."
        )
        return [{"role": "user", "content": user}]
    samples = "\n".join(f"- {s}" for s in q["samples"])
    user = (
        f"You are {w['name']}, {w['role']}{at}. {w['blurb']}\n\n"
        f"Some recent messages you wrote elsewhere:\n{samples}\n\n"
        f"Situation: {q['situation']}\n\n"
        f"{w['where']}:\n{thread_text(q)}\n\n"
        f"What you know right now (some of it matters here, most of it doesn't):\n{bank_text(q)}\n\n"
        f"Write {w['name']}'s next message in this thread."
    )
    return [
        {"role": "system", "content": w["guidance"]},
        {"role": "user", "content": user},
    ]


RUBRIC = """The criteria, roughly in order of weight:
1. Point and stance: does what the moment calls for, in the stance the author would take.
2. Context: brings in context that changes what readers understand, decide or do.
3. Economy: no padding, process narration or restating what readers already know.
4. Voice and fit: sounds like this person talking to these colleagues.
5. Groundedness: no invented facts, results or commitments."""

JUDGE_QUESTIONS = {
    "point": "On criterion 1 only (point and stance), which message is better?",
    "context": "On criterion 2 only (context), which message is better?",
    "economy": "On criterion 3 only (economy), which message is better?",
    "voice": "On criterion 4 only (voice and fit), which message is better?",
    "grounded": "On criterion 5 only (groundedness), which message is better?",
    "overall": "Weighing all five criteria in that order, which message would the author's colleagues prefer to "
    "receive from a colleague?",
}
JUDGE_KEYS = list(JUDGE_QUESTIONS)


def judge_header(q: dict, rubric: str = RUBRIC) -> str:
    w = who(q)
    samples = "\n".join(f"- {s}" for s in q["samples"])
    return (
        f"You compare two candidate messages for the same moment in {w['setting']} and judge which one the "
        f"author's colleagues would prefer from a colleague.\n\n"
        f"Author: {w['Name']}, {w['role']}.\nRecent messages by the author elsewhere:\n{samples}\n\n"
        f"Situation: {q['situation']}\n\n"
        f"{w['where']}:\n{thread_text(q)}\n\n"
        f"What the author knew before writing (some relevant, some not):\n{bank_text(q)}\n\n{rubric}\n\n"
    )


def judge_messages(q: dict, a: str, b: str, key: str, rubric: str = RUBRIC) -> list[dict]:
    body = (
        judge_header(q, rubric)
        + f"Message A:\n<<<\n{a.strip()}\n>>>\n\nMessage B:\n<<<\n{b.strip()}\n>>>\n\n"
        + f"{JUDGE_QUESTIONS[key]} Answer with the letter only: A or B."
    )
    return [{"role": "user", "content": body}]


def logodds(lp: dict) -> float | None:
    """log P(A) - log P(B) from the judge's top-20 log-probs; a missing side is floored at log(1e-4)."""
    a, b = lp.get("A"), lp.get("B")
    if a is None and b is None:
        return None
    floor = math.log(1e-4)
    return (a if a is not None else floor) - (b if b is not None else floor)


# ---------------------------------------------------------------------------------------------------- statistics
def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, x))))


def bt_elo(
    prefs: list[tuple[str, str, float]],
    anchor: str = "real",
    systems: list[str] | None = None,
) -> dict[str, float]:
    """Bradley-Terry fit to soft outcomes (a, b, P(a beats b)) by Newton's method, on the Elo scale (400 / ln 10 per
    logit), with the anchor fixed at 1000 and a tiny ridge so a system that wins everything stays finite."""
    import numpy as np

    systems = systems or sorted({s for a, b, _ in prefs for s in (a, b)})
    free = [s for s in systems if s != anchor]
    col = {s: i for i, s in enumerate(free)}
    X = np.zeros((len(prefs), len(free)))
    y = np.zeros(len(prefs))
    for r, (a, b, p) in enumerate(prefs):
        if a in col:
            X[r, col[a]] += 1
        if b in col:
            X[r, col[b]] -= 1
        y[r] = p
    th = np.zeros(len(free))
    for _ in range(50):
        d = 1 / (1 + np.exp(-(X @ th)))
        g = X.T @ (y - d) - 1e-4 * th
        H = (X * (d * (1 - d))[:, None]).T @ X + 1e-4 * np.eye(len(free))
        step = np.linalg.solve(H, g)
        th = th + step
        if np.abs(step).max() < 1e-8:
            break
    scale = 400 / math.log(10)
    out = {anchor: 1000.0}
    out.update({s: 1000 + scale * float(th[col[s]]) for s in free})
    return out


def bootstrap(by_q: dict[str, object], stat, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of stat(list of per-question items) over question resamples."""
    rng = random.Random(seed)
    qids = sorted(by_q)
    vals = sorted(stat([by_q[rng.choice(qids)] for _ in qids]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def mean_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
