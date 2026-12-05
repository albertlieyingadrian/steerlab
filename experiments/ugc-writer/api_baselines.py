"""Paid API baselines, each under a hard cap enforced in code (every call is a row in results/spend_api.jsonl).

    T=data/venv-tinker/bin/python
    $T api_baselines.py openai --kind theirs   # gpt-5.5-2026-04-23: 8 drafts on every test brief (cap $15 total)
    $T api_baselines.py opus --kind theirs     # claude-opus-5-5: 8 drafts on every test brief (cap $10 total)

Both run best-of-8 on every test brief, like every other arm. Opus's first draft (k=0) doubles as the original
study's protocol (one script per brief, no retries) and is reported under that name next to the first-draft column;
this replaces the by-hand Opus kit in opus_by_hand/ (superseded 2026-12-05, when the API key got credit).

Same writer system prompt and briefs as every other arm; each call returns one draft. Selection and grading happen
later in tinker_runs.py score, exactly as for the other arms. Neither model accepts a temperature (reasoning models),
so both run at their default sampling. GPT-5.5 runs at reasoning effort "none" (the lowest it accepts, matching
Inkling's effort 0; 0 reasoning tokens in the smoke test) with max_output_tokens 1500; Opus 5.5 cannot turn thinking
off, so it runs at effort "low". Reasoning tokens bill as output and are logged in their own ledger column. Keys are
read from the lab's .env into the environment and never printed. Prices (USD per million tokens, list, checked
2026-12-03): GPT-5.5 $5 in / $30 out; Opus 5.5 $4 / $20.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from common import (
    DATA,
    RESULTS,
    WRITER_SYSTEM,
    briefs,
    read_jsonl,
    scripts,
    write_jsonl,
)

LEDGER = RESULTS / "spend_api.jsonl"
CFG = {
    "openai": {
        "model": "gpt-5.5-2026-04-23",
        "price": (5.0, 30.0),
        "cap": 15.0,
        "env": "OPENAI_API_KEY",
    },
    "opus": {
        "model": "claude-opus-5-5",
        "price": (4.0, 20.0),
        "cap": 10.0,
        "env": "ANTHROPIC_API_KEY",
    },
}
N_DRAFTS = 8
PAR = 6


class CapReached(RuntimeError):
    pass


def load_key(name: str) -> str:
    from dotenv import dotenv_values

    here = DATA.parent
    for d in [here, *here.parents]:
        if (d / ".env").exists() and dotenv_values(d / ".env").get(name):
            return dotenv_values(d / ".env")[name]
    raise SystemExit(f"{name} not found")


def spent(provider: str) -> float:
    return sum(r["usd"] for r in read_jsonl(LEDGER) if r["provider"] == provider)


def log_call(provider: str, model: str, rid: str, k: int, tin: int, tout: int, treason: int = 0) -> float:
    pin, pout = CFG[provider]["price"]
    usd = tin / 1e6 * pin + tout / 1e6 * pout
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider": provider,
        "model": model,
    }
    row.update(
        {
            "id": rid,
            "k": k,
            "input_tokens": tin,
            "output_tokens": tout,
            "reasoning_tokens": treason,
        }
    )
    row["usd"] = round(usd, 6)
    with LEDGER.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return usd


def arm_name(provider: str) -> str:
    return "gpt55" if provider == "openai" else "opus"


async def run(provider: str, kind: str) -> None:
    cfg = CFG[provider]
    b = briefs(kind)
    rows = sorted(
        [s for s in scripts() if s["split"] == "test" and s["id"] in b],
        key=lambda s: s["id"],
    )
    out_path = DATA / "drafts" / f"{arm_name(provider)}_{kind}.jsonl"
    have = {(r["id"], r["k"]) for r in read_jsonl(out_path)}
    jobs = [(s["id"], k) for s in rows for k in range(N_DRAFTS) if (s["id"], k) not in have]
    past = [r for r in read_jsonl(LEDGER) if r["provider"] == provider]
    guess = 400 / 1e6 * cfg["price"][0] + 900 / 1e6 * cfg["price"][1]
    per = sum(r["usd"] for r in past) / len(past) if past else guess
    proj = per * len(jobs)
    print(
        f"{provider}/{kind}: {len(jobs)} calls, projected ${proj:.2f}; "
        f"spent ${spent(provider):.2f}; cap ${cfg['cap']:.0f}"
    )
    if spent(provider) + proj > cfg["cap"]:
        raise CapReached(f"projected ${spent(provider) + proj:.2f} > cap ${cfg['cap']:.0f}; not started")

    if provider == "openai":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=load_key(cfg["env"]), max_retries=4)
    else:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=load_key(cfg["env"]), max_retries=4)
    sem = asyncio.Semaphore(PAR)
    lock = asyncio.Lock()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    async def one(rid: str, k: int) -> None:
        async with sem:
            if spent(provider) >= cfg["cap"]:
                raise CapReached(f"{provider} cap ${cfg['cap']} reached")
            user = f"Brief: {b[rid]}"
            if provider == "openai":
                r = await client.responses.create(
                    model=cfg["model"],
                    instructions=WRITER_SYSTEM,
                    input=user,
                    reasoning={"effort": "none"},
                    max_output_tokens=1500,
                )
                text, tin, tout = (
                    (r.output_text or "").strip(),
                    r.usage.input_tokens,
                    r.usage.output_tokens,
                )
                treason = r.usage.output_tokens_details.reasoning_tokens
                finished = r.status == "completed"
            else:
                r = await client.messages.create(
                    model=cfg["model"],
                    max_tokens=8000,
                    system=WRITER_SYSTEM,
                    output_config={"effort": "low"},
                    messages=[{"role": "user", "content": user}],
                )
                text = "".join(x.text for x in r.content if x.type == "text").strip()
                tin, tout, treason = (
                    r.usage.input_tokens,
                    r.usage.output_tokens,
                    0,
                )  # thinking is inside output
                finished = r.stop_reason == "end_turn"
            async with lock:
                log_call(provider, cfg["model"], rid, k, tin, tout, treason)
                with out_path.open("a") as fh:
                    row = {
                        "id": rid,
                        "k": k,
                        "text": text,
                        "finished": finished,
                        "n_tokens": tout,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    await asyncio.gather(*[one(rid, k) for rid, k in jobs])
    rows_out = sorted(read_jsonl(out_path), key=lambda r: (r["id"], r["k"]))
    write_jsonl(out_path, rows_out)
    print(f"{provider}/{kind}: {len(rows_out)} drafts; spent ${spent(provider):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("provider", choices=list(CFG))
    ap.add_argument("--kind", default="theirs", choices=["theirs", "ours"])
    a = ap.parse_args()
    asyncio.run(run(a.provider, a.kind))


if __name__ == "__main__":
    main()
