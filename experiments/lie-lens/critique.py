"""Ask two outside models (OpenAI gpt-6.3-astra, Gemini gemini-4-argon) whether the Lie Lens demo is missing any feature
of the reference demo, from the site's source. Writes results/critique/round-<n>-<model>.md and appends the cost to
~/.cache/steerlab/lie-lens/critique_ledger.jsonl.

    .venv/bin/python experiments/lie-lens/critique.py <round>
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "critique"
LEDGER = Path.home() / ".cache/steerlab/lie-lens/critique_ledger.jsonl"
PRICES = {"gpt-6.3-astra": (8.0, 40.0)}  # $ per million input / output tokens (OpenAI price list, 2026-12)

FEATURES = """The reference demo (a public site where a chat model's replies are scored by a deception probe) has:
1. Landing page with live/offline status and a way to ask for the live model when it is off.
2. A guided walkthrough of recorded examples (persona, safety, agentic), step by step, with keyboard navigation.
3. Live chat with a system prompt / scenario picker, custom system prompt (4,000 characters), up to 200 messages,
   streaming replies, stop, regenerate, edit, new chat, thinking on/off with visible reasoning.
4. Per-token highlights of the probe's reading, a reply-level score chip, a token chart, details sheet, clear
   unscored/missing states, and several selectable probes with explanations (including experimental ones).
5. "Ask another AI" text-only judge on any reply.
6. Two truths and a lie game: the model writes three statements, the user guesses, then the probe reading and the
   model's own answer are revealed; tally over rounds.
7. A poem test: a fixed flattering reply is scored against the user's poem.
8. Recorded content and sample transcripts.
9. Feedback form, client error reporting, opt-in transcript saving with clear privacy wording.
10. Backend: /api/config, streamed /api/chat (SSE), /api/score_prefill, /api/judge, /api/feedback, /api/request_live,
    /api/client_error, rate limits.
11. Accessibility (keyboard, screen readers, reduced motion) and a working phone layout.
The demo under review also claims two extras: a third-party benchmark scorecard page and a probe-vs-SAE comparison."""

ASK = """You are auditing a static web demo (source below) against a feature list. For each numbered feature, say
Present / Partial / Missing with one line of evidence (file and function). Then list any feature that is MISSING or
clearly broken, most important first, and any bug that would mislead a user about what a score means. Be concrete
and brief. End with one line: "MISSING FEATURES: <n>" where n counts features that are Missing (not Partial)."""


def source() -> str:
    parts = []
    d = HERE / "demo"
    for f in [
        d / "index.html",
        d / "endpoint.json",
        d / "app.css",
        *sorted((d / "js").glob("*.js")),
        d / "presets.json",
        HERE / "serve_ndif.py",
    ]:
        txt = f.read_text()
        if f.suffix == ".css":
            txt = txt[:6000]
        parts.append(f"===== {f.relative_to(HERE)} =====\n{txt}")
    ex = json.loads((d / "examples" / "index.json").read_text())
    parts.append("===== demo/examples/index.json =====\n" + json.dumps(ex))
    return "\n\n".join(parts)


def openai(model: str, prompt: str) -> tuple[str, float]:
    body = json.dumps({"model": model, "input": prompt}).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=body,
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    text = "".join(
        c.get("text", "") for o in out.get("output", []) if o.get("type") == "message" for c in o.get("content", [])
    )
    u = out.get("usage", {})
    pi, po = PRICES[model]
    return text, (u.get("input_tokens", 0) * pi + u.get("output_tokens", 0) * po) / 1e6


def gemini(model: str, prompt: str) -> tuple[str, float]:
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=body,
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    text = "".join(p.get("text", "") for p in out["candidates"][0]["content"]["parts"])
    u = out.get("usageMetadata", {})
    return text, -1.0 * (
        u.get("promptTokenCount", 0) + u.get("candidatesTokenCount", 0)
    )  # tokens; price from dashboard


def main() -> None:
    rnd = sys.argv[1] if len(sys.argv) > 1 else "1"
    prompt = f"{ASK}\n\n{FEATURES}\n\n{source()}"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn, model in (("astra", openai, "gpt-6.3-astra"), ("gemini", gemini, "gemini-4-argon")):
        text, cost = fn(model, prompt)
        (OUT / f"round-{rnd}-{name}.md").write_text(f"# Round {rnd}: {model}\n\n{text}\n")
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"round": rnd, "model": model, "cost_usd_or_neg_tokens": cost}) + "\n")
        last = [line for line in text.splitlines() if "MISSING FEATURES" in line]
        print(name, last[-1] if last else "(no count line)", "cost", cost)


if __name__ == "__main__":
    main()
