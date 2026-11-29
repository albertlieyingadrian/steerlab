"""The frontier-API baselines: one note per held-out item from each model, with the same prompt as our students
(the router's type and mode). Comparison only; these notes are never used for training. Spend is logged per call and
capped.

    .venv/bin/python experiments/sota-video-notes/frontier.py haiku|sonnet|gpt [--limit N]

Keys come from the repo's .env (ANTHROPIC_API_KEY, OPENAI_API_KEY); they are read into the environment and never
printed. Default reasoning settings for each model, one try, no grammar.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
WORK = HERE / "data" / "work"
MODELS = {  # name: (provider, model id, $ per 1M input, $ per 1M output)
    "haiku": ("anthropic", "claude-haiku-5-5", 0.10, 0.50),
    "sonnet": ("anthropic", "claude-sonnet-5-5", 2.00, 10.00),
    "gpt": ("openai", "gpt-5-mini", 0.25, 2.00),
}
CAP_DOLLARS = 40.0
LEDGER = HERE / "results" / "frontier_spend.jsonl"
_lock = threading.Lock()


def load_env() -> None:
    env = next(p / ".env" for p in HERE.parents if (p / ".env").exists())  # the repo root (or, in a worktree, above it)
    for line in env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            if k.strip() in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY") and not os.environ.get(k.strip()):
                os.environ[k.strip()] = v.strip().strip('"').strip("'")


def spent() -> float:
    return sum(r["dollars"] for r in C.read_jsonl(LEDGER))


def call(name: str, msgs: list[dict]) -> dict:
    prov, model, pin, pout = MODELS[name]
    t0 = time.time()
    if prov == "anthropic":
        import anthropic

        r = anthropic.Anthropic(max_retries=6).messages.create(
            model=model, max_tokens=16000, system=msgs[0]["content"],
            messages=[{"role": "user", "content": msgs[1]["content"]}])  # fmt: skip
        text = "".join(b.text for b in r.content if b.type == "text")
        tin, tout, stop = r.usage.input_tokens, r.usage.output_tokens, r.stop_reason
    else:
        import openai

        r = openai.OpenAI(max_retries=6).chat.completions.create(
            model=model, max_completion_tokens=16000, messages=msgs
        )
        text = r.choices[0].message.content or ""
        tin, tout, stop = r.usage.prompt_tokens, r.usage.completion_tokens, r.choices[0].finish_reason
    return {"text": text.strip(), "in": tin, "out": tout, "stop": str(stop), "sec": time.time() - t0,
            "dollars": tin * pin / 1e6 + tout * pout / 1e6}  # fmt: skip


def run(name: str, items_path: Path, limit: int | None = None) -> None:
    load_env()
    out = WORK / f"frontier_{name}.jsonl"
    done = {r["id"] for r in C.read_jsonl(out) if r.get("text")}
    items = [it for it in C.read_jsonl(items_path) if it["id"] not in done][:limit]
    print(f"{name}: {len(items)} items to write, ${spent():.2f} spent so far", flush=True)

    def one(it: dict) -> None:
        if spent() > CAP_DOLLARS:
            print("spend cap reached; skipping", it["id"], flush=True)
            return
        typ, mode = it["route"]["type"], it["route"]["mode"]
        try:
            res = call(name, C.notes_messages(it, typ, mode))
        except Exception as e:  # noqa: BLE001 - logged; the item is retried on the next run
            print("failed", it["id"], type(e).__name__, str(e)[:200], flush=True)
            return
        row = {"id": it["id"], "model": MODELS[name][1], "type": typ, "mode": mode, **res}
        with _lock:
            with open(out, "a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a") as f:
                f.write(json.dumps({"id": it["id"], "model": row["model"], "in": res["in"], "out": res["out"],
                                    "dollars": res["dollars"]}) + "\n")  # fmt: skip

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, items))
    rows = C.read_jsonl(out)
    print(f"{name}: {len(rows)} notes, ${sum(r['dollars'] for r in rows):.2f}; total spend ${spent():.2f}")


if __name__ == "__main__":
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    src = HERE / "data" / "heldout" / "routed.jsonl"
    if "--items" in sys.argv:
        src = Path(sys.argv[sys.argv.index("--items") + 1])
    run(sys.argv[1], src, lim)
