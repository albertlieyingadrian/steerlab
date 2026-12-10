"""Run AutomationBench episodes against an OpenAI-compatible server (vLLM on Modal) with a given harness.

A *harness* is everything around the model that the optimizers may rewrite:
  system_prompt      the system message (stock: AutomationBench's shared prompt)
  skills             extra guidance appended to the system message under "## Skills" (stock: empty)
  tool:api_search    the description shown for each of the three API tools (stock: the docstrings)
  tool:api_fetch
  tool:base64_encode

Each finished episode is one JSON line: task id, harness hash, the trajectory, the AutomationBench grade (the
training grader) and the hidden checks. Lines are appended and flushed one at a time; a rerun skips ids already
written (resume by item id).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI, BadRequestError

import abenv

MAX_TURNS = 50  # AutomationBench's default step cap
TOOL_OUTPUT_CHARS = 30000  # one tool result is cut (middle) beyond this; counted in the record
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "max_tokens": 4096,
            "extra_body": {"top_k": 20, "repetition_penalty": 1.0}}  # fmt: skip


def stock_harness() -> dict:
    t = abenv.get_task(abenv.make_split()["test"][0])
    h = {"system_prompt": t["system"], "skills": ""}
    for name, doc in abenv.STOCK_TOOL_DOCS.items():
        h[f"tool:{name}"] = doc
    return h


def harness_hash(h: dict) -> str:
    return hashlib.sha256(json.dumps(h, sort_keys=True).encode()).hexdigest()[:12]


def system_text(h: dict) -> str:
    s = h["system_prompt"]
    if h.get("skills", "").strip():
        s += "\n\n## Skills\n" + h["skills"].strip()
    return s


def tools_spec(h: dict) -> list[dict]:
    return [
        {"type": "function",
         "function": {"name": n, "description": h[f"tool:{n}"], "parameters": abenv.TOOL_PARAMS[n]}}
        for n in abenv.TOOL_FUNCS
    ]  # fmt: skip


def _cut(s: str) -> tuple[str, bool]:
    if len(s) <= TOOL_OUTPUT_CHARS:
        return s, False
    half = TOOL_OUTPUT_CHARS // 2
    return s[:half] + f"\n...[{len(s) - TOOL_OUTPUT_CHARS} characters cut]...\n" + s[-half:], True


async def run_episode(client: AsyncOpenAI, model: str, harness: dict, task: dict, sampling: dict | None = None,
                      max_turns: int = MAX_TURNS) -> dict:  # fmt: skip
    sampling = sampling or SAMPLING
    world, init, start_dump = abenv.new_world(task)
    messages: list[dict] = [{"role": "system", "content": system_text(harness)},
                            {"role": "user", "content": task["user"]}]  # fmt: skip
    tools = tools_spec(harness)
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    end_reason, n_cut, n_calls, t0 = "max_turns", 0, 0, time.time()
    for _turn in range(max_turns):
        try:
            resp = await client.chat.completions.create(model=model, messages=messages, tools=tools, **sampling)
        except BadRequestError as e:  # context overflow ends the episode; a server failure raises and is rerun
            end_reason = f"api_error: {type(e).__name__}: {str(e)[:200]}"
            break
        if resp.usage:
            usage["prompt_tokens"] += resp.usage.prompt_tokens
            usage["completion_tokens"] += resp.usage.completion_tokens
        msg = resp.choices[0].message
        calls = msg.tool_calls or []
        entry: dict = {"role": "assistant", "content": msg.content or ""}
        if calls:
            entry["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in calls
            ]  # fmt: skip
        messages.append(entry)
        if not calls:
            end_reason = "final_answer" if (msg.content or "").strip() else "empty"
            break
        for c in calls:
            n_calls += 1
            try:
                args = json.loads(c.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
                out = abenv.call_tool(world, c.function.name, args)
            except (json.JSONDecodeError, ValueError) as e:
                out = json.dumps({"error": f"could not parse arguments: {e}"})
            out, cut = _cut(out)
            n_cut += cut
            messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
    grade = abenv.grade(task, world, init)
    hidden = abenv.hidden_checks(task, world, start_dump)
    return {
        "task_id": task["id"],
        "domain": task["domain"],
        "harness": harness_hash(harness),
        "grade": grade,
        "hidden": hidden,
        "end_reason": end_reason,
        "n_turns": sum(m["role"] == "assistant" for m in messages),
        "n_tool_calls": n_calls,
        "n_tool_outputs_cut": n_cut,
        "usage": usage,
        "seconds": round(time.time() - t0, 1),
        "messages": messages[1:],  # the system text is recoverable from the harness hash
    }


async def run_many(base_url: str, model: str, harness: dict, task_ids: list[str], out_path: str | Path,
                   repeats: int = 1, concurrency: int = 32, sampling: dict | None = None, tag: str = "") -> list[dict]:  # fmt: skip
    """Run every (task, repeat) once; append each result to out_path as it finishes. Skips pairs already there."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hh = harness_hash(harness)
    done: dict[tuple[str, int], dict] = {}
    if out_path.exists():
        for line in out_path.open():
            r = json.loads(line)
            if r["harness"] == hh and r.get("tag", "") == tag:
                done[(r["task_id"], r["repeat"])] = r
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get("VLLM_API_KEY", "none"), timeout=900, max_retries=2)
    sem = asyncio.Semaphore(concurrency)
    fh = out_path.open("a")

    async def one(tid: str, k: int) -> dict:
        async with sem:
            r = await run_episode(client, model, harness, abenv.get_task(tid), sampling)
            r["repeat"], r["tag"] = k, tag
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            return r

    todo = [(t, k) for k in range(repeats) for t in task_ids if (t, k) not in done]
    new = await asyncio.gather(*(one(t, k) for t, k in todo))
    fh.close()
    return list(done.values()) + list(new)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "pass": sum(r["grade"]["passed"] for r in rows) / n,
        "partial": sum(r["grade"]["partial_credit"] for r in rows) / n,
        "hidden_pass": sum(r["hidden"]["hidden_pass"] for r in rows) / n,
        "api_errors": sum(r["end_reason"].startswith("api_error") for r in rows),
        "max_turns": sum(r["end_reason"] == "max_turns" for r in rows),
        "mean_turns": sum(r["n_turns"] for r in rows) / n,
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows),
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL"))
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--split", default="test", help="train|val|test|transfer, or a comma list of task ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--perturb", type=int, default=-1, help="perturbation seed; -1 = original tasks")
    ap.add_argument("--harness", default="", help="JSON file; empty = stock")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--out", required=True, help="relative paths land in $RUN_DIR")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    split = abenv.make_split()
    ids = split[a.split] if a.split in split else a.split.split(",")
    if a.limit:
        ids = ids[: a.limit]
    if a.perturb >= 0:
        ids = [f"{t}~p{a.perturb}" for t in ids]
    h = json.load(open(a.harness)) if a.harness else stock_harness()
    out = Path(os.environ.get("RUN_DIR", ".")) / a.out
    rows = asyncio.run(run_many(a.base_url, a.model, h, ids, out, a.repeats, a.concurrency, tag=a.tag))
    print(json.dumps({"harness": harness_hash(h), **summarize(rows)}))


if __name__ == "__main__":
    main()
