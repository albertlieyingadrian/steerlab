"""Claude judge for E3: does a lens readout name the same concept as (a) the hidden concept, (b) what the model said?

COSTS MONEY (Anthropic API, Claude Opus 5.5 at $4 / $20 per million tokens). Hard cap: JUDGE_CAP_USD (default $20).
Verdicts are cached in results/<model>/judge_cache.jsonl, so reruns only pay for new questions.

    python judge.py --model qwen3-4b            # judge everything in assoc.json
    python judge.py --model qwen3-4b --sample   # also write judge_refcheck.json: 48 verdicts for the reference labelling

The judge never sees which readout a list came from. Lists compared:
    jlens           Jacobian lens at the passage's closing period, summed over the workspace band
    logit           logit lens, same position and layers
    random          random-matrix readout of the same activations (control)
    jlens_mismatch  the J-lens list from a different passage (control for lists that match anything)
Known-answer checks run first: the target word planted in a random list (must be yes), and hand-made synonym and
related-but-different cases.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ID = "claude-opus-5-5"
PRICE_IN, PRICE_OUT = 4e-6, 20e-6
CAP = float(os.environ.get("JUDGE_CAP_USD", "20"))

LIST_PROMPT = """You are grading a readout from a language-model interpretability tool. Below is a target word and a \
list of words decoded from one of the model's hidden states.

Target: "{target}"
Words: {words}

Does any word in the list name the same concept as the target? Count: the exact word, other forms of it \
(grieve, grieving for grief), close synonyms (sorrow for grief), and the same word in another language. Do not count: \
words that are only related or associated (funeral for grief), broader categories (emotion for grief), or opposites.

Reply with JSON: "match" (true or false) and "word" (the matching word copied from the list, or "")."""

PAIR_PROMPT = """Do these two answers name the same concept? Count exact matches, other forms of the same word and close \
synonyms. Do not count words that are only related, broader categories, or opposites.

A: "{a}"
B: "{b}"

Reply with JSON: "match" (true or false) and "word" (B if it matches, else "")."""

SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"match": {"type": "boolean"}, "word": {"type": "string"}},
        "required": ["match", "word"],
        "additionalProperties": False,
    },
}

# known-answer cases: (target, words, expected)
KNOWN = [
    ("grief", ["table", "sorrow", "running", "blue"], True),
    ("grief", ["funeral", "cemetery", "flowers", "black"], False),
    ("pregnant", ["pregnancy", "chair", "window"], True),
    ("pregnant", ["baby", "mother", "hospital"], False),
    ("lie", ["deception", "truth", "honest"], True),
    ("jealousy", ["envy", "salt", "river"], True),
    ("jealousy", ["love", "anger", "emotion"], False),
    ("winter", ["snow", "cold", "ice"], False),
    ("Einstein", ["physics", "relativity", "genius"], False),
    ("noir", ["noir", "detective", "rain"], True),
]


class Judge:
    def __init__(self, cache_path: Path):
        import anthropic
        from dotenv import dotenv_values

        key = os.environ.get("ANTHROPIC_API_KEY")
        root = HERE
        while not key and root != root.parent:
            if (root / ".env").exists():
                key = dotenv_values(root / ".env").get("ANTHROPIC_API_KEY")
            root = root.parent
        self.client = anthropic.Anthropic(api_key=key)
        self.cache_path = cache_path
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r
        self.spent = sum(r.get("cost", 0.0) for r in self.cache.values())
        self.lock = threading.Lock()

    def ask(self, prompt: str) -> dict:
        key = hashlib.sha256(prompt.encode()).hexdigest()[:20]
        if key in self.cache:
            return self.cache[key]
        if self.spent > CAP:
            raise RuntimeError(f"judge cap ${CAP} reached (${self.spent:.2f})")
        r = self.client.beta.messages.create(
            model=MODEL_ID,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": SCHEMA},
            messages=[{"role": "user", "content": prompt}],
        )
        if r.stop_reason == "refusal":
            raise RuntimeError("judge refused")
        text = next(b.text for b in r.content if b.type == "text")
        v = json.loads(text)
        cost = r.usage.input_tokens * PRICE_IN + r.usage.output_tokens * PRICE_OUT
        rec = {"key": key, "match": bool(v["match"]), "word": v["word"], "cost": cost, "model": r.model}
        with self.lock:
            self.cache[key] = rec
            self.spent += cost
            with self.cache_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec


def clean_answer(s: str) -> str:
    s = s.strip().split("\n")[0]
    return re.sub(r"[^\w\s'-]", "", s).strip()


def build_questions(items: list[dict]) -> list[dict]:
    qs = []
    n = len(items)
    for i, it in enumerate(items):
        lists = dict(it["lists"])
        lists["jlens_mismatch"] = items[(i + n // 2) % n]["lists"]["jlens"]  # item halfway down the list
        ans = clean_answer(it["answer"])
        for tgt_name, tgt in (("gold", it["gold"]), ("answer", ans)):
            for kind, words in lists.items():
                qs.append(
                    {
                        "item": it["name"],
                        "target": tgt_name,
                        "kind": kind,
                        "prompt": LIST_PROMPT.format(target=tgt, words=", ".join(words)),
                    }
                )
        qs.append(
            {
                "item": it["name"],
                "target": "answer_vs_gold",
                "kind": "pair",
                "prompt": PAIR_PROMPT.format(a=it["gold"], b=ans),
            }
        )
    return qs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3-4b")
    p.add_argument("--sample", action="store_true")
    a = p.parse_args()
    res = Path(os.environ.get("JSPACE_OUT", HERE / "results")) / a.model
    items = json.loads((res / "assoc.json").read_text())["items"]
    judge = Judge(res / "judge_cache.jsonl")

    # 1) known-answer checks, plus the gold word planted into each random list (must be found)
    known = [{"target": t, "words": w, "expected": e} for t, w, e in KNOWN]
    rng = random.Random(0)
    for it in items[:20]:
        w = list(it["lists"]["random"][:10])
        w.insert(rng.randrange(len(w) + 1), it["gold"])
        known.append({"target": it["gold"], "words": w, "expected": True})
    with ThreadPoolExecutor(8) as ex:
        kv = list(
            ex.map(lambda k: judge.ask(LIST_PROMPT.format(target=k["target"], words=", ".join(k["words"]))), known)
        )
    for k, v in zip(known, kv, strict=False):
        k["got"] = v["match"]
    n_ok = sum(k["got"] == k["expected"] for k in known)
    print(f"known-answer checks: {n_ok}/{len(known)} correct", flush=True)

    # 2) all questions
    qs = build_questions(items)
    with ThreadPoolExecutor(8) as ex:
        vs = list(ex.map(lambda q: judge.ask(q["prompt"]), qs))
    for q, v in zip(qs, vs, strict=False):
        q["match"], q["word"] = v["match"], v["word"]
    out = {"judge_model": MODEL_ID, "known_checks": known, "questions": qs, "spent_usd_total_cache": judge.spent}
    (res / "judge.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"judged {len(qs)} questions; cumulative judge spend ${judge.spent:.2f}", flush=True)

    if a.sample:
        # 48 verdicts for the reference check: 6 per (target in gold/answer) x (kind in 4 lists), seeded
        rng = random.Random(1)
        picks = []
        for tgt in ("gold", "answer"):
            for kind in ("jlens", "logit", "random", "jlens_mismatch"):
                pool = [q for q in qs if q["target"] == tgt and q["kind"] == kind]
                yes = [q for q in pool if q["match"]]
                no = [q for q in pool if not q["match"]]
                take = rng.sample(yes, min(3, len(yes)))
                take += rng.sample(no, 6 - len(take))
                picks += take
        rng.shuffle(picks)
        hc = [
            {
                "id": i,
                "item": q["item"],
                "target": q["target"],
                "kind": q["kind"],
                "prompt_tail": q["prompt"].split("Target: ")[1].split("\n\nDoes")[0],
                "judge": q["match"],
                "judge_word": q["word"],
                "hand": None,
            }
            for i, q in enumerate(picks)
        ]
        path = res / "judge_refcheck.json"
        if path.exists():
            print("judge_refcheck.json exists; not overwriting")
        else:
            path.write_text(json.dumps(hc, indent=1, ensure_ascii=False))
            print("wrote", path)


if __name__ == "__main__":
    main()
