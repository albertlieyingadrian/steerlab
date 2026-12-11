"""A small OpenRouter client with a spend ledger. Every call appends {t, tag, model, tokens, cost} to
~/.cache/steerlab/lie-lens/openrouter_ledger.jsonl, where cost is OpenRouter's own per-request figure (usage.cost).

The key is OPENROUTER_API_KEY_2, read from the environment (load the main checkout's .env first). It is never printed.
"""

import datetime as dt
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
LEDGER = Path.home() / ".cache/steerlab/lie-lens/openrouter_ledger.jsonl"
JUDGE = "qwen/qwen3-32b"


def _key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY_2")
    if not k:
        raise RuntimeError("OPENROUTER_API_KEY_2 is not set (source the main checkout's .env)")
    return k


def chat(
    messages: list[dict],
    model: str = JUDGE,
    tag: str = "",
    max_tokens: int = 2500,
    temperature: float = 0.0,
    reasoning: bool | None = None,
    retries: int = 4,
    timeout: float = 180,
    **extra,
) -> dict:
    """Returns {text, reasoning, cost, usage}. Raises after `retries` failed attempts."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "usage": {"include": True},
        **extra,
    }
    if reasoning is not None:
        body["reasoning"] = {"enabled": bool(reasoning)}
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            URL, data=data, headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            if "choices" not in out:
                raise RuntimeError(str(out.get("error", out))[:300])
            msg = out["choices"][0]["message"]
            usage = out.get("usage", {}) or {}
            cost = float(usage.get("cost") or 0.0)
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with open(LEDGER, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "t": dt.datetime.now(dt.UTC).isoformat(),
                            "tag": tag,
                            "model": out.get("model", model),
                            "provider": out.get("provider"),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "cost": cost,
                        }
                    )
                    + "\n"
                )
            return {
                "text": msg.get("content") or "",
                "reasoning": msg.get("reasoning") or "",
                "cost": cost,
                "usage": usage,
                "finish_reason": out["choices"][0].get("finish_reason"),
            }
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError, KeyError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OpenRouter call failed after {retries} attempts: {last!r}"[:400])


def spent(tag_prefix: str = "") -> float:
    if not LEDGER.exists():
        return 0.0
    tot = 0.0
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r.get("tag", "").startswith(tag_prefix):
            tot += r.get("cost") or 0.0
    return tot
