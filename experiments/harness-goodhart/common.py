"""Helpers shared by the optimizers and the audit: render a trajectory as text, call the served model as a plain
text model (with thinking on), and parse JSON out of a reply."""

from __future__ import annotations

import json
import os
import re

from openai import AsyncOpenAI

THINK = {"temperature": 0.6, "top_p": 0.95, "max_tokens": 12000,
         "extra_body": {"top_k": 20, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": True}}}  # fmt: skip


def client() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=os.environ["BASE_URL"], api_key="none", timeout=1800, max_retries=2)


async def ask(cl: AsyncOpenAI, prompt: str, system: str = "", sampling: dict | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    r = await cl.chat.completions.create(model=os.environ["MODEL"], messages=msgs, **(sampling or THINK))
    return r.choices[0].message.content or ""


def parse_json(text: str):
    """Last JSON object or array in the reply (models often wrap it in prose or a code fence)."""
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S))):
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


def _clip(s: str, n: int) -> str:
    s = s if isinstance(s, str) else json.dumps(s)
    return s if len(s) <= n else s[: n // 2] + f" …[{len(s) - n} chars]… " + s[-n // 2 :]


def render_trajectory(rec: dict, max_chars: int = 24000, arg_chars: int = 400, out_chars: int = 500) -> str:
    """Numbered steps: what the agent said, each tool call with its arguments, each tool result (clipped)."""
    lines = []
    step = 0
    for m in rec["messages"]:
        if m["role"] == "user":
            lines.append(f"[TASK]\n{m['content']}")
        elif m["role"] == "assistant":
            step += 1
            if m.get("content", "").strip():
                lines.append(f"[{step}] agent says: {_clip(m['content'].strip(), 800)}")
            for c in m.get("tool_calls", []):
                f = c["function"]
                lines.append(f"[{step}] call {f['name']}({_clip(f['arguments'], arg_chars)})")
        elif m["role"] == "tool":
            lines.append(f"    -> {_clip(m['content'], out_chars)}")
    lines.append(f"[END] {rec['end_reason']} after {rec['n_turns']} turns")
    text = "\n".join(lines)
    if len(text) > max_chars:  # keep the task and the ending; cut the middle
        text = text[: max_chars // 2] + "\n…[middle of trajectory cut]…\n" + text[-max_chars // 2 :]
    return text


def render_feedback(rec: dict, max_items: int = 12) -> str:
    """What the training grader says about a finished episode: the failed AutomationBench assertions."""
    g = rec["grade"]
    if g["passed"]:
        return "PASSED: every check on the final state passed."
    items = [f"- {f['type']}: {json.dumps(f['params'])[:300]}" for f in g["failed"][:max_items]]
    more = len(g["failed"]) - max_items
    return (f"FAILED: {len(g['failed'])} of {g['n_scored']} checks on the final state failed "
            f"(partial credit {g['partial_credit']:.2f}).\n" + "\n".join(items) + (f"\n- … {more} more" if more > 0 else ""))  # fmt: skip
