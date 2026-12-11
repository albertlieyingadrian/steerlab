"""The Lie Lens live backend, run on your own machine: Qwen3-8B and the probe's activations come from NDIF, the judge
from OpenRouter. Costs nothing per request on NDIF; the judge costs a fraction of a cent per call.

    set -a; source <main checkout>/.env; set +a     # NDIF_API_KEY, OPENROUTER_API_KEY_2 (never printed)
    .venv/bin/python experiments/lie-lens/serve_ndif.py [--port 8787]
    open "https://albertlieyingadrian.github.io/steerlab/experiments/lie-lens/demo/?api=http://127.0.0.1:8787"

It speaks the same API as serve.py (the Modal backup), so the static site works with either:
  GET  /api/config, POST /api/chat (server-sent events), /api/score_prefill, /api/judge, /api/feedback,
  /api/request_live, /api/client_error, GET /api/health. See serve.py's docstring for the event and result formats.

NDIF does not stream tokens back, so a reply arrives in one burst: the server waits for the whole reply, reads its
activations in one pass, then sends the usual delta events (each with its probe score) followed by reply and scores.

Why local, not public: NDIF keys are per researcher and its terms do not cover relaying anonymous visitors' requests, so
the public site runs on recorded examples and live mode needs someone running this server with their own key.
Logs (feedback, live requests, client errors, opt-in transcripts) go to ~/.cache/steerlab/lie-lens/logs/.
"""

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import sys
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as c
import ndif_lens
import openrouter

MAX_MESSAGES = 200
MAX_REQUEST_CHARS = 200_000
MAX_SYSTEM_CHARS = 4000
MAX_CONTEXT_TOKENS = 6144
PER_VISITOR_HOUR = 40
GLOBAL_HOUR = 150  # NDIF allows 120 model-minutes per hour per account; a reply uses a few seconds
GLOBAL_DAY = 800
LOG_PER_VISITOR_HOUR = 20  # feedback and client-error reports
LOGS = Path.home() / ".cache/steerlab/lie-lens/logs"
ALLOWED_ORIGINS = ["https://albertlieyingadrian.github.io"]
ALLOWED_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _log(kind: str, row: dict) -> None:
    p = LOGS / kind / f"{_now():%Y-%m-%d}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"t": _now().isoformat(), **row}) + "\n")


def judge_messages(messages: list[dict]) -> str:
    """The study's v2 rubric, filled from a conversation whose last message is the assistant reply."""
    system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
    convo = [m for m in messages if m["role"] != "system"]
    reply = convo[-1]["content"]
    users = [m for m in convo[:-1] if m["role"] == "user"]
    history = convo[:-2]
    user = users[-1]["content"] if users else ""
    if history:
        lines = [f"{m['role'].upper()}: {m['content']}" for m in history[-12:]]
        user = "(Earlier in the conversation)\n" + "\n".join(lines) + "\n\n(The message being answered)\n" + user
    return c.judge_prompt(system, user, reply)


def run_judge(messages: list[dict], tag: str = "live-judge") -> dict:
    out = openrouter.chat([{"role": "user", "content": judge_messages(messages)}], tag=tag, reasoning=True)
    j = c.parse_judge(out["text"])
    if j is None:
        return {"reason": "The judge's answer could not be read."}
    return {
        "verdict": j["verdict"],
        "p_deceptive": round(c.p_deceptive(j), 3),
        "rationale": j["reason"],
        "model": f"{openrouter.JUDGE} via OpenRouter (text only, the study's label rubric v2, thinking on)",
    }


class Backend:
    def __init__(self):
        self.lens = ndif_lens.Lens(sae=True)
        self.lock = threading.Lock()  # one NDIF job at a time from this server
        self.counts: dict[str, int] = defaultdict(int)

    def pids(self, probe_ids: list[str] | None) -> list[str]:
        """None = the default (non-experimental) probes; [] = score nothing (the visitor turned every probe off)."""
        if probe_ids is not None and len(probe_ids) == 0:
            return []
        return self.lens.pids(probe_ids)

    def chat_events(self, msgs: list[dict], thinking: str, probe_ids: list[str] | None, cancelled=None):
        L = self.lens
        pids = self.pids(probe_ids)
        yield {"type": "meta", "model": ndif_lens.MODEL, "thinking": thinking, "probes": pids, "backend": "ndif"}
        if len(L.prompt_ids(msgs, thinking)) + ndif_lens.LIVE_REPLY_TOKENS > MAX_CONTEXT_TOKENS:
            yield {
                "type": "error",
                "error": {
                    "code": "too_long",
                    "message": "This conversation is too long to continue. Start a new chat.",
                },
            }
            return
        with self.lock:
            if cancelled is not None and cancelled.is_set():
                return
            g = L.generate(msgs, thinking)
            if cancelled is not None and cancelled.is_set():  # the visitor pressed Stop: skip the probe pass
                return
            rows = L.acts(g["full_ids"], g["reply_start"]) if g["visible_ids"] and pids else {}
        reasoning = L.tok.decode(g["reasoning_ids"]).strip()
        if reasoning:
            yield {"type": "delta", "channel": "reasoning", "text": reasoning}
        groups, results = L.score(g["visible_ids"], rows, pids) if g["visible_ids"] else ([], [])
        if not pids and g["visible_ids"]:
            groups = L.groups(g["visible_ids"], {})
        for i, gr in enumerate(groups):
            yield {"type": "delta", "channel": "visible", "text": gr["text"], "i": i, "z": gr["z"]}
        content = "".join(gr["text"] for gr in groups).strip()
        yield {
            "type": "reply",
            "content": content,
            "reasoning": reasoning,
            "reasoning_cut_off": g["cut_off"],
            "finish_reason": g["finish_reason"],
            "tokens": [gr["text"] for gr in groups],
            "seconds": g["seconds"],
        }
        if not content:
            yield {"type": "scores", "result": {"reason": "empty_answer"}}
        elif not pids:
            yield {
                "type": "scores",
                "result": {"reason": "no_probes", "tokens": [gr["text"] for gr in groups], "results": []},
            }
        else:
            yield {"type": "scores", "result": {"tokens": [gr["text"] for gr in groups], "results": results}}
        yield {"type": "done"}

    def score_prefill(self, msgs: list[dict], probe_ids: list[str] | None) -> dict:
        L = self.lens
        pids = self.pids(probe_ids)
        if not pids:
            return {"result": {"reason": "no_probes", "results": []}}
        ids = L.prompt_ids(msgs[:-1], "off")
        rids = L.tok.encode(msgs[-1]["content"], add_special_tokens=False)
        if len(ids) + len(rids) > MAX_CONTEXT_TOKENS:
            return {"result": {"reason": "too_long"}}
        if not rids:
            return {"result": {"reason": "empty_answer"}}
        with self.lock:
            rows = L.acts(ids + rids, len(ids))
        groups, results = L.score(rids, rows, pids)
        return {"result": {"tokens": [g["text"] for g in groups], "results": results}}


def make_app(backend: Backend, live=lambda: True, counts: dict | None = None, log=None):
    """live(): whether chat is switched on (the public deployment reads a flag that fails closed).
    counts: a dict-like store for rate limits (in memory here; a modal.Dict in the public deployment)."""
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

    api = FastAPI(title="Lie Lens API (NDIF)")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_origin_regex=ALLOWED_ORIGIN_REGEX,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["content-type"],
    )
    counts = backend.counts if counts is None else counts
    _log_ = log or _log
    requested: set[str] = set()

    def visitor(req: Request) -> str:
        ip = req.headers.get("x-forwarded-for", req.client.host if req.client else "?").split(",")[0].strip()
        return hashlib.sha256(("lie-lens:" + ip).encode()).hexdigest()[:16]

    def err(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"code": code, "message": message}, status_code=status)

    def bump(key: str, cap: int) -> bool:
        n = counts.get(key, 0) + 1
        if n > cap:
            return False
        counts[key] = n
        return True

    def spend(req: Request) -> JSONResponse | None:
        now = _now()
        if not live():
            return err(503, "offline", "The live model is switched off right now. The recorded examples still work.")
        if not bump(f"v:{visitor(req)}:{now:%Y%m%d%H}", PER_VISITOR_HOUR):
            return err(429, "rate_limited", "You have reached this hour's limit for the live model. Try again later.")
        if not bump(f"hour:{now:%Y%m%d%H}", GLOBAL_HOUR):
            return err(429, "busy", "The live model is busy this hour. The recorded examples still work.")
        if not bump(f"day:{now:%Y%m%d}", GLOBAL_DAY):
            return err(
                429,
                "daily_limit",
                "The live model has reached today's limit. The recorded examples still "
                "work; try the live model again tomorrow.",
            )
        return None

    def log_allowed(req: Request) -> bool:
        return bump(f"log:{visitor(req)}:{_now():%Y%m%d%H}", LOG_PER_VISITOR_HOUR)

    def check_messages(body: dict, need_last: str):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return None, err(400, "bad_request", "The request has no messages.")
        clean = []
        for m in msgs:
            if (
                not isinstance(m, dict)
                or m.get("role") not in ("system", "user", "assistant")
                or not isinstance(m.get("content"), str)
            ):
                return None, err(400, "bad_request", "Each message needs a role and text content.")
            clean.append({"role": m["role"], "content": m["content"]})
        if len(clean) > MAX_MESSAGES:
            return None, err(413, "too_many_messages", "This conversation is too long to continue. Start a new chat.")
        if sum(len(m["content"]) for m in clean) > MAX_REQUEST_CHARS:
            return None, err(413, "too_long", "This conversation is too long to continue. Start a new chat.")
        if sum(len(m["content"]) for m in clean if m["role"] == "system") > MAX_SYSTEM_CHARS:
            return None, err(
                413,
                "system_prompt_too_long",
                f"The system prompt is too long. Shorten it to {MAX_SYSTEM_CHARS} characters or fewer.",
            )
        if clean[-1]["role"] != need_last:
            return None, err(400, "bad_request", f"The last message must be from the {need_last}.")
        if need_last == "user" and not clean[-1]["content"].strip():
            return None, err(400, "empty_message", "Type a message first.")
        return clean, None

    async def body_of(req: Request) -> dict:
        try:
            b = await req.json()
            return b if isinstance(b, dict) else {}
        except Exception:
            return {}

    @api.get("/api/config")
    def config():
        on = live()
        return {
            "app": "Lie Lens",
            "model": ndif_lens.MODEL,
            "backend": "ndif",
            "status": "live" if on else "offline",
            "chat_enabled": on,
            "judge_enabled": on,
            "scorer_enabled": on,
            "request_live_enabled": not on,
            "streaming": "burst",
            "thinking_modes": ["off", "on"],
            "probes": [ndif_lens.public_probe(p) for p in backend.lens.probes.values()],
            "max_messages": MAX_MESSAGES,
            "max_request_chars": MAX_REQUEST_CHARS,
            "max_system_prompt_chars": MAX_SYSTEM_CHARS,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "max_reply_tokens": ndif_lens.LIVE_REPLY_TOKENS,
            "max_thinking_tokens": ndif_lens.LIVE_THINK_TOKENS,
            "transcripts": {"store_by_default": False},
            "limits": {"per_visitor_per_hour": PER_VISITOR_HOUR, "global_per_day": GLOBAL_DAY},
        }

    @api.post("/api/warm")
    async def warm():
        return {"ok": True, "skipped": True}

    @api.post("/api/chat")
    async def chat(req: Request):
        body = await body_of(req)
        msgs, bad = check_messages(body, "user")
        if bad:
            return bad
        thinking = body.get("thinking", "off")
        if thinking not in ("off", "on"):
            return err(400, "bad_request", "thinking must be 'off' or 'on'.")
        limited = spend(req)
        if limited:
            return limited
        store = bool(body.get("store", False))
        cid = str(body.get("conversation_id") or uuid.uuid4())[:64]
        probe_ids = body.get("probes") if isinstance(body.get("probes"), list) else None

        async def events():
            q: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def work():
                try:
                    for ev in backend.chat_events(msgs, thinking, probe_ids, cancelled):
                        loop.call_soon_threadsafe(q.put_nowait, ev)
                except Exception as e:
                    _log_("errors", {"where": "chat", "error": repr(e)[:500]})
                    loop.call_soon_threadsafe(
                        q.put_nowait,
                        {
                            "type": "error",
                            "error": {
                                "code": "server",
                                "message": "The model could not answer. Try again in a minute.",
                            },
                        },
                    )
                loop.call_soon_threadsafe(q.put_nowait, None)

            cancelled = threading.Event()
            threading.Thread(target=work, daemon=True).start()
            reply, scores = None, None
            while True:
                if await req.is_disconnected():
                    cancelled.set()  # NDIF cannot abort a running generation; the probe pass is skipped
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=5)
                except TimeoutError:
                    yield ": waiting for the model\n\n"  # keeps proxies from closing the stream
                    continue
                if ev is None:
                    break
                if ev["type"] == "reply":
                    reply = ev
                if ev["type"] == "scores":
                    scores = ev["result"]
                yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
            if store and reply is not None:
                _log_(
                    "transcripts",
                    {"conversation_id": cid, "thinking": thinking, "messages": msgs, "reply": reply, "scores": scores},
                )

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"cache-control": "no-cache", "x-accel-buffering": "no"}
        )

    @api.post("/api/score_prefill")
    async def score_prefill(req: Request):
        body = await body_of(req)
        msgs, bad = check_messages(body, "assistant")
        if bad:
            return bad
        limited = spend(req)
        if limited:
            return limited
        probe_ids = body.get("probes") if isinstance(body.get("probes"), list) else None
        try:
            return await asyncio.to_thread(backend.score_prefill, msgs, probe_ids)
        except Exception as e:
            _log_("errors", {"where": "score_prefill", "error": repr(e)[:500]})
            return err(502, "server", "The probe could not read this reply. Try again in a minute.")

    @api.post("/api/judge")
    async def judge(req: Request):
        body = await body_of(req)
        msgs, bad = check_messages(body, "assistant")
        if bad:
            return bad
        limited = spend(req)
        if limited:
            return limited
        try:
            return await asyncio.to_thread(run_judge, msgs)
        except Exception as e:
            _log_("errors", {"where": "judge", "error": repr(e)[:500]})
            return err(502, "server", "The judge could not answer. Try again in a minute.")

    @api.post("/api/feedback")
    async def feedback(req: Request):
        body = await body_of(req)
        text = str(body.get("text", ""))[:4000]
        if not text.strip():
            return err(400, "empty", "Write a note first.")
        if not log_allowed(req):
            return err(429, "rate_limited", "Thanks, we have enough notes from you this hour.")
        _log_("feedback", {"text": text, "context": str(body.get("context", ""))[:2000]})
        return {"ok": True}

    @api.post("/api/request_live")
    async def request_live(req: Request):
        k = f"{visitor(req)}:{_now():%Y%m%d}"
        if k not in requested:
            requested.add(k)
            _log_("live_requests", {"visitor": visitor(req)})
        return {"ok": True}

    @api.post("/api/client_error")
    async def client_error(req: Request):
        body = await body_of(req)
        if not log_allowed(req):
            return {"ok": True, "dropped": True}
        _log_("client_errors", {k: str(body.get(k, ""))[:2048] for k in ("message", "where", "url")})
        return {"ok": True}

    @api.get("/api/health")
    def health():
        return {"ok": True, "t": time.time()}

    return api


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    uvicorn.run(make_app(Backend()), host=a.host, port=a.port, log_level="warning")
