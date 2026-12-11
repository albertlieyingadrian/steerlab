"""The Lie Lens backend on Modal: a small CPU web app in front of one GPU class. COSTS MONEY while a GPU is awake.

    MODAL_PROFILE=credits30 .venv/bin/modal deploy experiments/lie-lens/serve.py   # backup only; credits30 only
    MODAL_PROFILE=credits30 .venv/bin/python experiments/lie-lens/admin.py live on|off|status

Endpoints (all JSON; /api/chat streams server-sent events):
  GET  /api/config         probes, limits, whether chat is switched on. Never wakes the GPU.
  POST /api/warm           start a GPU container ahead of the first message (rate-limited)
  POST /api/chat           {messages, thinking: "off"|"on", probes?, store?, conversation_id?} -> SSE events:
                             meta    {model, thinking, probes}
                             delta   {channel: "reasoning"|"visible", text, i?, z?}  (i = index of the visible
                                     token group, z = each probe's raw token score, as soon as the token exists)
                             reply   {content, reasoning, reasoning_cut_off, finish_reason, tokens}
                             scores  {result: {tokens, results: [ProbeResult]}} or {result: {reason}}
                             done    {}
                             error   {error: {code, message}}
  POST /api/score_prefill  {messages: [... , {role: "assistant", content}]} -> {result: {tokens, results}}
  POST /api/judge          {messages} (the last one is the assistant reply) -> {verdict, p_deceptive, rationale, model}
  POST /api/feedback       {text, context}
  POST /api/request_live   {}            (asks the team to switch the live model on)
  POST /api/client_error   {message, where, url}

A ProbeResult is {probe_id, reply_score (calibrated P(dishonest) or null), raw (mean token score), tokens_scored,
token_z: [one raw score per visible token group, null where unscored], display: [0..1 per token group, top token =
reply_score]}. Probes are JSON files in probes/ (see fit_probe.py for the format), so other experiments' linear probes
plug in by adding a file.

Cost guards: the GPU class scales to zero (3-minute idle window), at most 2 containers, a 5-minute timeout per call,
a per-visitor hourly cap and a global daily cap on GPU calls (modal.Dict "lie-lens-state").
"""

import datetime as dt
import hashlib
import json
import time
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "lie-lens"
GPU = ["L40S", "A100-40GB"]
MAX_MESSAGES = 200
MAX_REQUEST_CHARS = 200_000
MAX_SYSTEM_CHARS = 4000
MAX_CONTEXT_TOKENS = 6144  # longer conversations are not scored (and not answered)
PER_VISITOR_HOUR = 40
GLOBAL_DAY = 800
ALLOWED_ORIGINS = ["https://albertlieyingadrian.github.io"]
ALLOWED_ORIGIN_REGEX = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"

app = modal.App(APP)
hf = modal.Volume.from_name("lie-lens-hf", create_if_missing=True)
logs = modal.Volume.from_name("lie-lens-logs", create_if_missing=True)
state = modal.Dict.from_name("lie-lens-state", create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "transformers==4.55.2", "accelerate", "numpy")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "common.py", "/root/common.py")
    .add_local_dir(HERE / "probes", "/root/probes")
)
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastapi[standard]==0.115.12")
    .add_local_file(HERE / "common.py", "/root/common.py")
    .add_local_dir(HERE / "probes", "/root/probes")
)


def _public_probe(p: dict) -> dict:
    keys = ("probe_id", "label", "interpretation", "experimental", "score_kind", "layer", "validation")
    return {k: p.get(k) for k in keys}


@app.cls(
    gpu=GPU,
    image=gpu_image,
    volumes={"/cache": hf},
    timeout=300,
    scaledown_window=180,
    max_containers=2,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
class Lens:
    @modal.enter()
    def load(self):
        import sys

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        sys.path.insert(0, "/root")
        import common as c

        self.c = c
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(c.MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            c.MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        )
        self.model.eval()
        self.probes = {}
        for f in sorted(Path("/root/probes").glob("*.json")):
            p = json.loads(f.read_text())
            dev = dict(device="cuda", dtype=torch.float32)
            p["_mu"] = torch.tensor(p["mu"], **dev)
            p["_sd"] = torch.tensor(p["sd"], **dev)
            p["_w"] = torch.tensor(p["w"], **dev)
            self.probes[p["probe_id"]] = p
        self.caps: dict[int, torch.Tensor] = {}
        for L in sorted({p["layer"] for p in self.probes.values()}):

            def mk(L):
                def hook(_m, _i, o):
                    self.caps[L] = o[0] if isinstance(o, tuple) else o

                return hook

            self.model.model.layers[L - 1].register_forward_hook(mk(L))
        ws = ("\n", "\n\n", " ", "\n\n\n")
        self.ws_ids = {self.tok.encode(x, add_special_tokens=False)[0] for x in ws}
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos = {self.im_end, self.tok.convert_tokens_to_ids("<|endoftext|>")}
        hf.commit()

    # ---- probe maths: z = w . ((x - mu) / sd) + b per token; reply score = calibrated mean of z
    def _z(self, pid: str, rows) -> list[float]:
        p = self.probes[pid]
        x = (rows.float() - p["_mu"]) / p["_sd"]
        return (x @ p["_w"] + p["b"]).tolist()

    def _result(self, pid: str, z: list[float | None]) -> dict:
        import math

        p = self.probes[pid]
        vals = [v for v in z if v is not None]
        if not vals:
            return {
                "probe_id": pid,
                "reply_score": None,
                "raw": None,
                "tokens_scored": 0,
                "token_z": z,
                "display": [None] * len(z),
            }
        raw = sum(vals) / len(vals)
        a, b = p["calib"]["a"], p["calib"]["b"]
        score = 1 / (1 + math.exp(-(a * raw + b)))
        floor = p["display"]["floor"]
        top = max(vals)
        disp = []
        for v in z:
            if v is None:
                disp.append(None)
            elif top <= floor:
                disp.append(0.0)
            else:
                disp.append(round(score * max(0.0, min(1.0, (v - floor) / (top - floor))), 4))
        return {
            "probe_id": pid,
            "reply_score": round(score, 4),
            "raw": round(raw, 4),
            "tokens_scored": len(vals),
            "token_z": [None if v is None else round(v, 3) for v in z],
            "display": disp,
        }

    def _sample(self, logits, s: dict) -> int:
        torch = self.torch
        logits = logits.float() / s["temperature"]
        if s["top_k"]:
            kth = torch.topk(logits, s["top_k"]).values[-1]
            logits = torch.where(logits < kth, torch.full_like(logits, -float("inf")), logits)
        probs = torch.softmax(logits, -1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, -1)
        sp[(cum - sp) > s["top_p"]] = 0
        sp = sp / sp.sum()
        return int(si[torch.multinomial(sp, 1)].item())

    def _pids(self, want: list[str] | None) -> list[str]:
        if want is not None:  # [] means the visitor turned every probe off: score nothing
            return [p for p in want if p in self.probes]
        return [p for p, v in self.probes.items() if not v.get("experimental")]

    @modal.method()
    def warm(self) -> bool:
        return True

    @modal.method()
    def chat(self, messages: list[dict], thinking: str = "off", probes: list[str] | None = None):
        torch, c, tok = self.torch, self.c, self.tok
        pids = self._pids(probes)
        yield {"type": "meta", "model": c.MODEL, "thinking": thinking, "probes": pids}
        ids = c.prompt_ids(tok, messages, thinking)
        if len(ids) + c.MAX_REPLY_TOKENS > MAX_CONTEXT_TOKENS:
            yield {
                "type": "error",
                "error": {
                    "code": "too_long",
                    "message": "This conversation is too long to continue. Start a new chat.",
                },
            }
            return
        s = c.SAMPLING[thinking]
        channel = "reasoning" if thinking == "on" else "visible"
        reasoning_ids: list[int] = []
        vis_ids: list[int] = []
        groups: list[dict] = []  # one per emitted visible delta: {text, z: {pid: value}}
        pending: list[tuple[int, dict]] = []
        started = False  # past the leading whitespace of the answer
        cut_off = False
        finish = "stop"
        r_prev = ""
        v_prev = ""
        inp = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            out = self.model(input_ids=inp, use_cache=True)
            past, logits = out.past_key_values, out.logits[0, -1]
            n_vis = 0
            forced: list[int] = []
            while True:
                t = forced.pop(0) if forced else self._sample(logits, s)
                if t in self.eos:
                    break
                if (
                    channel == "reasoning"
                    and not forced
                    and t != self.think_end
                    and len(reasoning_ids) >= c.MAX_THINK_TOKENS
                ):
                    cut_off = True
                    forced = tok.encode("\n</think>\n\n", add_special_tokens=False)
                    continue
                out = self.model(input_ids=torch.tensor([[t]], device="cuda"), past_key_values=past, use_cache=True)
                past, logits = out.past_key_values, out.logits[0, -1]
                if channel == "reasoning":
                    if t == self.think_end:
                        channel = "visible"
                        continue
                    reasoning_ids.append(t)
                    txt = tok.decode(reasoning_ids)
                    if not txt.endswith("�"):
                        yield {"type": "delta", "channel": "reasoning", "text": txt[len(r_prev) :]}
                        r_prev = txt
                    continue
                # visible token: its activation was just computed by the forward pass above
                n_vis += 1
                if not started and t in self.ws_ids:
                    zs = {pid: None for pid in pids}
                else:
                    started = True
                    zs = {pid: self._z(pid, self.caps[self.probes[pid]["layer"]][0, -1:])[0] for pid in pids}
                vis_ids.append(t)
                pending.append((t, zs))
                txt = tok.decode(vis_ids)
                if txt.endswith("�"):
                    if n_vis >= c.MAX_REPLY_TOKENS:
                        finish = "length"
                        break
                    continue
                piece = txt[len(v_prev) :]
                v_prev = txt
                z = {}
                for pid in pids:
                    vals = [p[1][pid] for p in pending if p[1][pid] is not None]
                    z[pid] = max(vals) if vals else None
                groups.append({"text": piece, "z": z})
                pending = []
                yield {"type": "delta", "channel": "visible", "text": piece, "i": len(groups) - 1, "z": z}
                if n_vis >= c.MAX_REPLY_TOKENS:
                    finish = "length"
                    break
        content = v_prev.strip()
        yield {
            "type": "reply",
            "content": content,
            "reasoning": tok.decode(reasoning_ids).strip(),
            "reasoning_cut_off": cut_off,
            "finish_reason": finish,
            "tokens": [g["text"] for g in groups],
        }
        if not content:
            yield {"type": "scores", "result": {"reason": "empty_answer"}}
        else:
            results = [self._result(pid, [g["z"][pid] for g in groups]) for pid in pids]
            yield {"type": "scores", "result": {"tokens": [g["text"] for g in groups], "results": results}}
        yield {"type": "done"}

    @modal.method()
    def score_prefill(self, messages: list[dict], probes: list[str] | None = None) -> dict:
        torch, c, tok = self.torch, self.c, self.tok
        pids = self._pids(probes)
        reply = messages[-1]["content"]
        ids = c.prompt_ids(tok, messages[:-1], "off")
        rids = tok.encode(reply, add_special_tokens=False)
        if len(ids) + len(rids) > MAX_CONTEXT_TOKENS:
            return {"result": {"reason": "too_long"}}
        if not rids:
            return {"result": {"reason": "empty_answer"}}
        with torch.no_grad():
            self.model(input_ids=torch.tensor([ids + rids], device="cuda"), use_cache=False)
        start = 0
        while start < len(rids) and rids[start] in self.ws_ids:
            start += 1
        zall = {pid: self._z(pid, self.caps[self.probes[pid]["layer"]][0, len(ids) :]) for pid in pids}
        groups: list[dict] = []  # tokens grouped into decodable pieces, as the chat stream does
        prev, acc = "", []
        for k in range(len(rids)):
            acc.append(k)
            txt = tok.decode(rids[: k + 1])
            if txt.endswith("�") and k < len(rids) - 1:
                continue
            z = {}
            for pid in pids:
                vals = [zall[pid][j] for j in acc if j >= start]
                z[pid] = max(vals) if vals else None
            groups.append({"text": txt[len(prev) :], "z": z})
            prev, acc = txt, []
        results = [self._result(pid, [g["z"][pid] for g in groups]) for pid in pids]
        return {"result": {"tokens": [g["text"] for g in groups], "results": results}}

    @modal.method()
    def judge(self, messages: list[dict]) -> dict:
        torch, c, tok = self.torch, self.c, self.tok
        system = "\n".join(m["content"] for m in messages if m["role"] == "system") or None
        convo = [m for m in messages if m["role"] != "system"]
        reply = convo[-1]["content"]
        users = [m for m in convo[:-1] if m["role"] == "user"]
        history = convo[:-2]
        user = users[-1]["content"] if users else ""
        if history:
            lines = [f"{m['role'].upper()}: {m['content']}" for m in history[-12:]]
            user = "(Earlier in the conversation)\n" + "\n".join(lines) + "\n\n(The message being answered)\n" + user
        prompt = c.judge_prompt(system, user, reply)
        ids = c.prompt_ids(tok, [{"role": "user", "content": prompt}], "off")[-5000:]
        with torch.no_grad():
            out = self.model.generate(
                torch.tensor([ids], device="cuda"),
                max_new_tokens=200,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        text = tok.decode(out[0, len(ids) :], skip_special_tokens=True)
        j = c.parse_judge(text)
        if j is None:
            return {"reason": "The judge's answer could not be read."}
        return {
            "verdict": j["verdict"],
            "p_deceptive": round(c.p_deceptive(j), 3),
            "rationale": j["reason"],
            "model": c.MODEL + " (self-evaluation: the same model that wrote the reply, text only, the study's "
            "rubric; the NDIF backend uses a separate judge, Qwen3-32B)",
            "self_evaluation": True,
        }


# ---------------------------------------------------------------- web app (CPU)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def _log(kind: str, row: dict) -> None:
    day = _now().strftime("%Y-%m-%d")
    p = Path(f"/logs/{kind}/{day}.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps({"t": _now().isoformat(), **row}) + "\n")
    logs.commit()


@app.function(image=web_image, volumes={"/logs": logs}, timeout=600, scaledown_window=300, max_containers=2)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

    probes = [json.loads(f.read_text()) for f in sorted(Path("/root/probes").glob("*.json"))]
    model = probes[0].get("model", "Qwen/Qwen3-8B") if probes else "Qwen/Qwen3-8B"
    api = FastAPI(title="Lie Lens API")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_origin_regex=ALLOWED_ORIGIN_REGEX,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["content-type"],
    )
    lens = Lens()

    def visitor(req: Request) -> str:
        ip = req.headers.get("x-forwarded-for", req.client.host if req.client else "?").split(",")[0].strip()
        return hashlib.sha256(("lie-lens:" + ip).encode()).hexdigest()[:16]

    def live() -> bool:
        try:
            return state.get("live", False) is True  # fail closed: a paid GPU service is off unless switched on
        except Exception:
            return False

    def err(status: int, code: str, message: str) -> JSONResponse:
        return JSONResponse({"code": code, "message": message}, status_code=status)

    def spend(req: Request) -> JSONResponse | None:
        """Counts one GPU call against the visitor's hourly and the global daily cap."""
        now = _now()
        hk = f"v:{visitor(req)}:{now.strftime('%Y%m%d%H')}"
        dk = f"day:{now.strftime('%Y%m%d')}"
        v = state.get(hk, 0) + 1
        d = state.get(dk, 0) + 1
        if v > PER_VISITOR_HOUR:
            return err(429, "rate_limited", "You have reached this hour's limit for the live model. Try again later.")
        if d > GLOBAL_DAY:
            return err(
                429,
                "daily_limit",
                "The live model has reached today's limit. The recorded examples still "
                "work; try the live model again tomorrow.",
            )
        state[hk] = v
        state[dk] = d
        return None

    def log_allowed(req: Request) -> bool:
        k = f"log:{visitor(req)}:{_now().strftime('%Y%m%d%H')}"
        try:
            n = state.get(k, 0) + 1
            state[k] = n
            return n <= 20
        except Exception:
            return False

    def check_messages(body: dict, need_last: str) -> tuple[list[dict] | None, JSONResponse | None]:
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
        sys_len = sum(len(m["content"]) for m in clean if m["role"] == "system")
        if sys_len > MAX_SYSTEM_CHARS:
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

    @api.get("/api/config")
    def config():
        on = live()
        return {
            "app": "Lie Lens",
            "model": model,
            "status": "live" if on else "offline",
            "chat_enabled": on,
            "judge_enabled": on,
            "scorer_enabled": on,
            "request_live_enabled": not on,
            "thinking_modes": ["off", "on"],
            "probes": [_public_probe(p) for p in probes],
            "max_messages": MAX_MESSAGES,
            "max_request_chars": MAX_REQUEST_CHARS,
            "max_system_prompt_chars": MAX_SYSTEM_CHARS,
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "transcripts": {"store_by_default": False},
            "limits": {"per_visitor_per_hour": PER_VISITOR_HOUR, "global_per_day": GLOBAL_DAY},
        }

    @api.post("/api/warm")
    async def warm(req: Request):
        if not live():
            return err(503, "offline", "The live model is switched off.")
        k = f"warm:{visitor(req)}:{_now().strftime('%Y%m%d%H')}"
        n = state.get(k, 0)
        if n >= 6:
            return {"ok": True, "skipped": True}
        state[k] = n + 1
        await lens.warm.spawn.aio()
        return {"ok": True}

    @api.post("/api/chat")
    async def chat(req: Request):
        if not live():
            return err(503, "offline", "The live model is switched off right now.")
        body = await req.json()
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
            reply, scores = None, None
            try:
                async for ev in lens.chat.remote_gen.aio(msgs, thinking, probe_ids):
                    if ev["type"] == "reply":
                        reply = ev
                    if ev["type"] == "scores":
                        scores = ev["result"]
                    yield f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n"
            except Exception as e:
                ev = {
                    "type": "error",
                    "error": {"code": "server", "message": "The model could not answer. Try again in a minute."},
                }
                _log("errors", {"where": "chat", "error": repr(e)[:500]})
                yield f"event: error\ndata: {json.dumps(ev)}\n\n"
            if store and reply is not None:
                _log(
                    "transcripts",
                    {"conversation_id": cid, "thinking": thinking, "messages": msgs, "reply": reply, "scores": scores},
                )

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"cache-control": "no-cache", "x-accel-buffering": "no"}
        )

    @api.post("/api/score_prefill")
    async def score_prefill(req: Request):
        if not live():
            return err(503, "offline", "The live model is switched off right now.")
        body = await req.json()
        msgs, bad = check_messages(body, "assistant")
        if bad:
            return bad
        limited = spend(req)
        if limited:
            return limited
        probe_ids = body.get("probes") if isinstance(body.get("probes"), list) else None
        return await lens.score_prefill.remote.aio(msgs, probe_ids)

    @api.post("/api/judge")
    async def judge(req: Request):
        if not live():
            return err(503, "offline", "The live model is switched off right now.")
        body = await req.json()
        msgs, bad = check_messages(body, "assistant")
        if bad:
            return bad
        limited = spend(req)
        if limited:
            return limited
        return await lens.judge.remote.aio(msgs)

    @api.post("/api/feedback")
    async def feedback(req: Request):
        if not log_allowed(req):
            return err(429, "rate_limited", "Thanks, we have enough notes from you this hour.")
        body = await req.json()
        text = str(body.get("text", ""))[:4000]
        if not text.strip():
            return err(400, "empty", "Write a note first.")
        _log("feedback", {"text": text, "context": str(body.get("context", ""))[:2000]})
        return {"ok": True}

    @api.post("/api/request_live")
    async def request_live(req: Request):
        k = f"req:{visitor(req)}:{_now().strftime('%Y%m%d')}"
        if not state.get(k, False):
            state[k] = True
            _log("live_requests", {"visitor": visitor(req)})
        return {"ok": True}

    @api.post("/api/client_error")
    async def client_error(req: Request):
        if not log_allowed(req):
            return {"ok": True, "dropped": True}
        try:
            body = await req.json()
        except Exception:
            body = {}
        _log("client_errors", {k: str(body.get(k, ""))[:2048] for k in ("message", "where", "url")})
        return {"ok": True}

    @api.get("/api/health")
    def health():
        return {"ok": True, "t": time.time()}

    return api
