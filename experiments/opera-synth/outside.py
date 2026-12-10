"""The outside judge: gpt-5.4-mini (OpenAI API), another family, never in any reward and never a writer.

Same header, rubric and messages as the learned judge, the overall question only, both orders, a hard A/B choice
(reasoning effort low). Ledger: results/spend_openai.jsonl, priced at the list rates below; a hard cap refuses the
next batch once the ledger passes CAP_USD.

    data/venv-tinker/bin/python outside.py         # every test pair of the 7 systems -> data/outside.jsonl
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from itertools import combinations

from common import DATA, RESULTS, append_jsonl, judge_messages, questions, read_jsonl

MODEL = "gpt-5.4-mini"
PRICE = {"in": 0.75e-6, "cached": 0.075e-6, "out": 4.50e-6}  # USD per token, list price
CAP_USD = 90.0
LEDGER = RESULTS / "spend_openai.jsonl"
OUT = DATA / "outside.jsonl"


def spent() -> float:
    return sum(r["usd"] for r in read_jsonl(LEDGER))


def client():
    from dotenv import dotenv_values
    from openai import AsyncOpenAI

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        for d in [DATA.parent, *DATA.parents]:
            if (d / ".env").exists() and dotenv_values(d / ".env").get("OPENAI_API_KEY"):
                key = dotenv_values(d / ".env")["OPENAI_API_KEY"]
                break
    return AsyncOpenAI(api_key=key)


def parse(text: str) -> str | None:
    t = text.strip().strip(".*").upper()
    if t in ("A", "B"):
        return t
    for tok in reversed(t.replace("\n", " ").split()):
        tok = tok.strip(".*:()")
        if tok in ("A", "B"):
            return tok
    return None


async def judge_all(jobs: list[dict], conc: int = 24) -> None:
    oa = client()
    sem = asyncio.Semaphore(conc)
    usage = {"in": 0, "cached": 0, "out": 0, "calls": 0}

    async def one(job):
        msgs = judge_messages(job["q"], job["x"], job["y"], "overall")
        async with sem:
            for attempt in range(5):
                try:
                    r = await oa.chat.completions.create(
                        model=MODEL,
                        messages=msgs,
                        reasoning_effort="low",
                        max_completion_tokens=2000,
                    )
                    break
                except Exception as e:
                    if "insufficient_quota" in str(e) or "billing" in str(e).lower():
                        raise SystemExit(f"OpenAI refused payment: {e}") from e
                    if attempt == 4:
                        return {
                            **{k: job[k] for k in ("qid", "a", "b", "order")},
                            "choice": None,
                        }
                    await asyncio.sleep(5 * (attempt + 1))
        u = r.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usage["in"] += u.prompt_tokens - cached
        usage["cached"] += cached
        usage["out"] += u.completion_tokens
        usage["calls"] += 1
        return {
            **{k: job[k] for k in ("qid", "a", "b", "order")},
            "choice": parse(r.choices[0].message.content or ""),
        }

    for i in range(0, len(jobs), 600):
        if spent() >= CAP_USD:
            raise SystemExit(f"OpenAI ledger ${spent():.2f} reached the cap ${CAP_USD}")
        t0 = time.time()
        before = dict(usage)
        rows = await asyncio.gather(*[one(j) for j in jobs[i : i + 600]])
        append_jsonl(OUT, rows)
        d = {k: usage[k] - before[k] for k in usage}
        usd = d["in"] * PRICE["in"] + d["cached"] * PRICE["cached"] + d["out"] * PRICE["out"]
        append_jsonl(
            LEDGER,
            [
                {
                    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "model": MODEL,
                    "calls": d["calls"],
                    "input_uncached": d["in"],
                    "input_cached": d["cached"],
                    "output": d["out"],
                    "usd": round(usd, 4),
                    "secs": round(time.time() - t0),
                }
            ],
        )
        print(f"  {i + len(rows)}/{len(jobs)} judged; ledger ${spent():.2f}", flush=True)


def main() -> None:
    from evaluate import SYSTEMS, texts

    tx = texts(SYSTEMS)
    done = {(r["qid"], r["a"], r["b"], r["order"]) for r in read_jsonl(OUT) if r["choice"]}
    jobs = []
    for q in questions("test"):
        for a, b in combinations(SYSTEMS, 2):
            for order in (0, 1):
                if (q["qid"], a, b, order) in done or q["qid"] not in tx[a] or q["qid"] not in tx[b]:
                    continue
                x, y = (tx[a][q["qid"]], tx[b][q["qid"]]) if order == 0 else (tx[b][q["qid"]], tx[a][q["qid"]])
                jobs.append(
                    {
                        "q": q,
                        "qid": q["qid"],
                        "a": a,
                        "b": b,
                        "order": order,
                        "x": x,
                        "y": y,
                    }
                )
    print(f"{len(jobs)} outside-judge calls to make", flush=True)
    asyncio.run(judge_all(jobs))
    rows = read_jsonl(OUT)
    print(f"done: {len(rows)} rows, unparsed {sum(r['choice'] is None for r in rows)}; ledger ${spent():.2f}")
    print(json.dumps(read_jsonl(LEDGER)[-1]))


if __name__ == "__main__":
    main()
