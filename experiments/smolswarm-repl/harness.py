# ruff: noqa: RUF005, RUF012, SIM105, UP031
"""A minimal port of the SmolSwarm eval harness (Legion + Pi + msgboard) for one machine.

Called by modal_eval.py (`run_shard`), which starts a vLLM server and hands us its URL. Each *run* is one problem:

- mode "team": k agents share an in-memory message board (post / read / wait through `legion-tool` in bash);
  Legion's controller loop (round 1, board wake-ups with notices, quiet / until stop, final round) is ported in
  `Run.control`.
- mode "solo": k independent agents, no board (smol-swarm's "parallel" arm; its mean is "Solo" = S1).

Every agent is a Pi-style tool loop (read / bash / edit / write) against an OpenAI-compatible endpoint. Each agent
gets a private /app and /tmp: commands run as their own uid, and the paths /app, /tmp and /root are rewritten to the
agent's own folders (Modal's gVisor sandbox allows no mount namespaces; see README.md, deviations).

Constants come from smol-swarm evaluation/specs/*.yaml, legion (controller/loop.py, harbor/instructions.py,
builtin/tools/message_board.py) and Pi's tool texts in prompts/pi.json. Wall-clock limits are multiplied by
`Limits.dilation` because one shared GPU decodes slower per agent than the per-team H200 upstream used.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web

HERE = Path(__file__).parent
PI = json.loads((HERE / "prompts" / "pi.json").read_text())
TEAM_MD = (HERE / "prompts" / "team.md").read_text().strip()
TOOLS_SECTION = (HERE / "prompts" / "tools_section.md").read_text()
# Pi's max-turns extension appends this to the system prompt (seen verbatim in FineSwarms-Math).
SYSTEM = PI["system_prompt"] + (
    "\n\nYou have a hard budget of 60 model turns. Complete the task and provide your final answer within that budget."
)
TOOLS = [{"type": "function", "function": t} for t in PI["tools"]]

# smol-swarm evaluation/specs/{smallmath,aops-math}.yaml + benchmarks.yaml
TEAM_PROMPT = (
    "Read the board first; if you haven't posted, post a one-line plan. Before you agree with a result, "
    'check it another way or say "not checked". If a teammate posted a different answer, test it or name '
    "the wrong step. Continue until /app/answer.txt holds your final answer, then stop."
)
SOLO_PROMPT = "Solve the problem and write your final answer to /app/answer.txt."
FINAL_PROMPT = "Wrap up now: make sure /app/answer.txt holds just your final answer (the value only), then stop."
RESUME_PROMPT = "Your session was restarted. Check your notes and state, and continue your work."
NOTICE_HEAD = "New for you since your last round: "

OUT_LINES, OUT_BYTES = 2000, 50 * 1024  # Pi's bash/read truncation


@dataclass
class Limits:
    dilation: float = 1.0  # multiplies until / turn timeout / run timeout / final timeout
    until_s: float = 1800  # loop.while.until 30m from first turn
    turn_timeout_s: float = 360  # workers.turn_timeout 6m
    run_timeout_s: float = 2400  # limits.run_timeout_seconds
    quiet_s: float = 45  # loop.while.quiet
    wake_min_gap_s: float = 20  # loop.wake.min_gap
    wake_debounce_s: float = 2.0  # legion WAKE_DEBOUNCE
    wake_max_delay_s: float = 10.0  # legion WAKE_MAX_DELAY
    nudge_after_s: float = 60  # a stuck agent gets the resume prompt after 60 s
    max_nudges: int = 3
    agent_output_tokens: int = 49152
    final_output_tokens: int = 2048
    max_tokens_call: int = 32768  # legion DEFAULT_PI_MAX_TOKENS
    max_calls_per_turn: int = 60  # limits.agent_max_turns
    post_max_len: int = 4000
    post_min_gap_s: float = 5
    post_max: int = 40

    def wall(self, s):
        return s * self.dilation

    @property
    def final_timeout_s(self):  # legion default max(15m, 2 * turn_timeout + 3m)
        return max(900, 2 * self.turn_timeout_s + 180) * self.dilation


# ----------------------------------------------------------------------------------------------- message board
class Board:
    """One team's board with one channel, "general" (id 1). Mirrors msgboard's message shape and legion's tool
    formatting (builtin/tools/message_board.py)."""

    def __init__(self, run: Run):
        self.run = run
        self.messages: list[dict] = []
        self.ids = {a.name: i + 2 for i, a in enumerate(run.agents)}  # principal ids (1 = host)
        self.place: dict[str, int] = {}  # unread place per agent
        self.posts: dict[str, int] = {}
        self.last_post: dict[str, float] = {}
        self.threads: dict[str, set] = {a.name: set() for a in run.agents}
        self.cond = asyncio.Condition()

    def _sender(self, name):
        return {
            "id": self.ids[name],
            "external_id": name,
            "identity_type": "agent",
            "display_name": name,
            "avatar": None,
            "pattern": None,
            "role": "member",
        }

    def _mentions(self, body):
        out = []
        for m in re.finditer(r"(?<![\w@/])@([\w][\w-]*)", body):
            if m.group(1) in self.ids:
                out.append({"id": self.ids[m.group(1)], "external_id": m.group(1), "as": "@" + m.group(1)})
        return out

    @staticmethod
    def _channel(channel):
        if channel not in ("general", "1", 1):
            raise ValueError(f"unknown channel: {channel}")

    async def post(self, agent, text=None, channel="general", reply_to=None, request_id=None, path=None):
        lim = self.run.limits
        if (text is None) == (path is None):
            raise ValueError("give exactly one of text or path")
        self._channel(channel)
        if path is not None:
            text = Path(self.run.agent(agent).sandbox.real(str(path))).read_text().strip()
        if not isinstance(text, str) or not text.strip():
            raise ValueError("refused: text is empty")
        if len(text) > lim.post_max_len:
            raise ValueError(
                f"refused: text is {len(text)} chars; max_len is {lim.post_max_len}. Shorten it and post again."
            )
        if self.posts.get(agent, 0) >= lim.post_max:
            raise ValueError(f"refused: you have used all {lim.post_max} posts (max_posts)")
        now = time.monotonic()
        if agent in self.last_post and now - self.last_post[agent] < lim.post_min_gap_s:
            wait = max(1, int(-(-(lim.post_min_gap_s - (now - self.last_post[agent])) // 1)))
            raise ValueError(f"refused: wait {wait} s (min_post_gap 5s between your posts)")
        thread_id = None
        if reply_to is not None:
            parent = next((m for m in self.messages if m["id"] == int(reply_to)), None)
            if parent is None:
                raise ValueError(f"reply_to {reply_to}: no such message")
            thread_id = parent["thread_id"] or parent["id"]
        n = len(self.messages) + 1
        msg = {
            "id": n,
            "channel_id": 1,
            "seq": n,
            "sender": self._sender(agent),
            "body": text,
            "reply_to": int(reply_to) if reply_to is not None else None,
            "thread_id": thread_id,
            "attachments": [],
            "request_id": request_id or uuid.uuid4().hex,
            "created_at": time.time(),
            "edited_at": None,
            "history": False,
            "imported_from": None,
            "mentions": self._mentions(text),
            "reactions": [],
        }
        self.messages.append(msg)
        self.posts[agent] = self.posts.get(agent, 0) + 1
        self.last_post[agent] = now
        self.run.on_post(msg)
        async with self.cond:
            self.cond.notify_all()
        return msg

    @staticmethod
    def _format(agent, msgs, compact):
        if not compact:
            return msgs
        lines = []
        for m in msgs:
            head = f"#{m['id']} {m['sender']['external_id']}"
            head += " (you)" if m["sender"]["external_id"] == agent else ""
            head += f" (reply to #{m['reply_to']})" if m.get("reply_to") else ""
            lines.append(f"{head}: {m['body']}")
        return lines

    def _page(self, agent, after, limit, compact, unread):
        start = self.place.get(agent, 0) if unread else int(after or 0)
        newer = [m for m in self.messages if m["seq"] > start]
        msgs = newer[:limit]
        if unread and msgs:
            self.place[agent] = msgs[-1]["seq"]
        cursor = msgs[-1]["seq"] if msgs else start
        return {
            "messages": self._format(agent, msgs, compact),
            "next_cursor": cursor,
            "has_more": len(newer) > len(msgs),
        }

    async def read(self, agent, channel="general", after=0, limit=50, unread=False, compact=False):
        if not 1 <= int(limit) <= 100:
            raise ValueError("limit must be between 1 and 100")
        self._channel(channel)
        return self._page(agent, after, int(limit), compact, unread)

    async def wait(self, agent, cursor=None, timeout=25, unread=False, compact=False, channel="general"):
        if not 0 <= float(timeout) <= 25:
            raise ValueError("timeout must be between 0 and 25")
        self._channel(channel)
        base = self.place.get(agent, 0) if unread else int(cursor or 0)
        async with self.cond:
            try:
                await asyncio.wait_for(
                    self.cond.wait_for(lambda: any(m["seq"] > base for m in self.messages)), float(timeout)
                )
            except TimeoutError:
                pass
        if unread:
            return self._page(agent, 0, 100, compact, True)
        items = [m for m in self.messages if m["seq"] > base][:100]
        return {
            "items": [{"kind": "message", "message": m} for m in items],
            "next_cursor": items[-1]["seq"] if items else base,
            "has_more": False,
        }


class BoardServer:
    """HTTP endpoint the agents' `legion-tool` reaches on 127.0.0.1. Token -> (run, agent)."""

    TOOLS = {"message_board.post": "post", "message_board.read": "read", "message_board.wait": "wait"}

    def __init__(self):
        self.tokens: dict[str, tuple] = {}
        self.port = None

    async def start(self):
        app = web.Application(client_max_size=4 * 1024 * 1024)
        app.router.add_post("/call", self.call)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def call(self, request):
        body = await request.json()
        owner = self.tokens.get(body.get("token"))
        if owner is None:
            return web.json_response({"error": "board: not authorised"})
        run, agent = owner
        name, args = body.get("tool"), body.get("args") or {}
        if name not in self.TOOLS or run.board is None:
            return web.json_response({"error": f"unknown tool: {name}"})
        try:
            result = await getattr(run.board, self.TOOLS[name])(agent, **args)
        except TypeError as e:
            return web.json_response({"error": f"invalid arguments: {e}"})
        except Exception as e:  # the tool's own error text, as legion-tool prints it
            return web.json_response({"error": str(e)})
        a = run.agent(agent)
        a.board_calls[name] = a.board_calls.get(name, 0) + 1
        return web.json_response({"result": result})


# ---------------------------------------------------------------------------------------------------- sandbox
_BOUNDARY = r"(?=$|[/\s'\"`;:)|&<>,\]}\\])"


class Sandbox:
    """A private /app, /tmp and home for one agent, its own uid, and the path rewriting that makes them look like
    /app, /tmp and /root to the agent."""

    def __init__(self, root: Path, uid: int, env: dict):
        self.root, self.uid = root, uid
        self.app, self.tmp, self.home = root / "app", root / "tmp", root / "home"
        for d in (self.app, self.tmp, self.home):
            d.mkdir(parents=True, exist_ok=True)
        for d in (root, self.app, self.tmp, self.home):
            os.chown(d, uid, uid)
        os.chmod(root, 0o700)
        self.env = {**env, "HOME": str(self.home), "TMPDIR": str(self.tmp), "PWD": str(self.app)}
        self._fwd = [
            (re.compile(r"(?<![\w.~/-])/app" + _BOUNDARY), str(self.app)),
            (re.compile(r"(?<![\w.~/-])/tmp" + _BOUNDARY), str(self.tmp)),
            (re.compile(r"(?<![\w.~/-])/root" + _BOUNDARY), str(self.home)),
        ]
        self._back = [(str(self.app), "/app"), (str(self.tmp), "/tmp"), (str(self.home), "/root")]

    def rewrite(self, text: str) -> str:
        for pat, rep in self._fwd:
            text = pat.sub(rep, text)
        return text

    def unwrite(self, text: str) -> str:
        for real, virt in self._back:
            text = text.replace(real, virt)
        return text

    def real(self, path: str) -> str:
        if not path.startswith("/") and not path.startswith("~"):
            path = "/app/" + path
        if path.startswith("~"):
            path = "/root" + path[1:]
        return self.rewrite(path)

    async def bash(self, command: str, timeout, deadline: float) -> str:
        limit = deadline - time.monotonic()
        try:
            if timeout:
                limit = min(limit, float(timeout))
        except (TypeError, ValueError):
            pass
        uid = self.uid

        def demote():
            import resource

            os.setsid()
            resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
            os.setgid(uid)
            os.setgroups([])
            os.setuid(uid)

        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            self.rewrite(command),
            cwd=str(self.app),
            env=self.env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            preexec_fn=demote,
        )
        timed_out = False
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), max(1.0, limit))
        except (TimeoutError, asyncio.CancelledError) as e:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            if isinstance(e, asyncio.CancelledError):
                raise
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), 5)
            except Exception:
                out = b""
        text = truncate_tail(self.unwrite(out.decode("utf-8", "replace")))
        if timed_out:
            return (text + "\n\n" if text else "") + f"Command timed out after {int(max(1.0, limit))} seconds"
        if proc.returncode:
            return (text if text else "(no output)") + f"\n\nCommand exited with code {proc.returncode}"
        return text if text else "(no output)"

    def read(self, path, offset=None, limit=None):
        try:
            data = Path(self.real(path)).read_text(errors="replace")
        except FileNotFoundError:
            return f"ENOENT: no such file or directory, access '{path}'"
        except IsADirectoryError:
            return f"EISDIR: illegal operation on a directory, read '{path}'"
        lines = data.split("\n")
        start = max(0, int(offset or 1) - 1)
        end = len(lines) if limit is None else min(len(lines), start + int(limit))
        chunk, size = [], 0
        for line in lines[start:end]:
            if len(chunk) >= OUT_LINES or size + len(line) + 1 > OUT_BYTES:
                break
            chunk.append(line)
            size += len(line) + 1
        shown = start + len(chunk)
        text = self.unwrite("\n".join(chunk))
        if shown < end:
            text += f"\n\n[Showing lines {start + 1}-{shown} of {len(lines)}. Use offset={shown + 1} to continue.]"
        return text

    def write(self, path, content):
        real = Path(self.real(path))
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text(content)
        self._own(real)
        return f"Successfully wrote to {path}"

    def edit(self, path, edits):
        real = Path(self.real(path))
        try:
            text = real.read_text()
        except FileNotFoundError:
            return f"ENOENT: no such file or directory, access '{path}'"
        new = text
        for e in edits:
            count = text.count(e["oldText"])
            if count == 0:
                return (
                    f"Could not find the exact text in {path}. The old text must match exactly including all "
                    "whitespace and newlines."
                )
            if count > 1:
                return (
                    f"Found {count} occurrences of the text in {path}. The text must be unique. Please provide "
                    "more context to make it unique."
                )
            new = new.replace(e["oldText"], e["newText"], 1)
        if new == text:
            return (
                f"No changes made to {path}. The replacement produced identical content. This might indicate an "
                "issue with special characters or the text not existing as expected."
            )
        real.write_text(new)
        return f"Successfully replaced {len(edits)} block(s) in {path}."

    def _own(self, real: Path):
        p = real
        while str(p).startswith(str(self.root)) and p != self.root:
            try:
                os.chown(p, self.uid, self.uid)
            except OSError:
                pass
            p = p.parent


def truncate_tail(text: str) -> str:
    """Pi's bash keeps the last 2000 lines or 50 KB."""
    lines = text.split("\n")
    if len(lines) <= OUT_LINES and len(text.encode()) <= OUT_BYTES:
        return text
    kept, size = [], 0
    for line in reversed(lines):
        if len(kept) >= OUT_LINES or size + len(line.encode()) + 1 > OUT_BYTES:
            break
        kept.append(line)
        size += len(line.encode()) + 1
    kept.reverse()
    total = len(lines)
    return f"[Showing lines {total - len(kept) + 1}-{total} of {total}. Earlier output truncated.]\n" + "\n".join(kept)


# ------------------------------------------------------------------------------------------------------ agents
class ModelError(Exception):
    pass


@dataclass
class Agent:
    name: str
    sandbox: Sandbox
    token: str
    messages: list = field(default_factory=list)
    output_tokens: int = 0  # all output tokens (loop + final)
    loop_output_tokens: int = 0  # counted against while.agent_output_tokens
    final_output_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    calls: int = 0
    turns: list = field(default_factory=list)  # one dict per turn: kind, why, calls, reason, secs, out
    board_calls: dict = field(default_factory=dict)
    task: asyncio.Task | None = None
    phase: str = "loop"  # loop | left -> final_due -> final -> done
    left_reason: str | None = None
    stuck_since: float | None = None
    nudges: int = 0
    notices: list = field(default_factory=list)
    wake_first: float | None = None
    wake_last_event: float | None = None
    wake_last_prompt: float = -1e9
    wakes: int = 0
    model_errors: int = 0

    @property
    def busy(self):
        return self.task is not None and not self.task.done()


class Run:
    """One problem, k agents, one mode. `await run.go()` returns the result record."""

    def __init__(
        self,
        *,
        task: dict,
        mode: str,
        k: int,
        model: str,
        base_url: str,
        limits: Limits,
        board_server: BoardServer,
        workroot: Path,
        uid_base: int,
        http: aiohttp.ClientSession,
        env: dict,
    ):
        self.task, self.mode, self.k, self.model, self.base_url = task, mode, k, model, base_url
        self.limits, self.server, self.http = limits, board_server, http
        self.run_id = "smol-" + uuid.uuid4().hex[:16]
        self.root = workroot / self.run_id
        self.agents: list[Agent] = []
        for i in range(k):
            name = f"agent-{i + 1:03d}"
            token = uuid.uuid4().hex
            sb = Sandbox(self.root / name, uid_base + i, {**env, "LEGION_AGENT_TOKEN": token})
            self.agents.append(Agent(name=name, sandbox=sb, token=token))
            board_server.tokens[token] = (self, name)
        self.board = Board(self) if mode == "team" else None
        self.loop_stopped: str | None = None
        self.loop_stopped_at: float | None = None
        self.settled_since: float | None = None
        self.last_activity = time.monotonic()
        self.infra_error: str | None = None

    def agent(self, name) -> Agent:
        return next(a for a in self.agents if a.name == name)

    # ----- prompts (legion harbor/instructions.py build_agent_instructions + Harbor's extra_instructions join)
    def agent_instructions(self, a: Agent) -> str:
        lines = [f"You are {a.name}, working on your own isolated copy of this task."]
        if self.mode == "team":
            lines.append(
                f"This run's ID is {self.run_id}. Shared resources such as the message board may hold "
                "messages from earlier runs."
            )
        others = [b.name for b in self.agents if b is not a]
        if others:
            lines.append(f"Other participants: {', '.join(others)}. Files are not shared.")
        if self.mode != "team":
            return "\n".join(lines) + "\n"
        lines.extend(["", TEAM_MD, ""])
        return "\n".join(lines) + "\n" + TOOLS_SECTION

    def first_prompt(self, a: Agent) -> str:
        task_text = "\n\n".join([self.task["instruction"], self.agent_instructions(a)])
        return f"{task_text}\n\n{TEAM_PROMPT if self.mode == 'team' else SOLO_PROMPT}"

    # ----- board events -> notices and wakes (legion message_board._fan_out + the loop's wake queue)
    def on_post(self, msg):
        author = msg["sender"]["external_id"]
        parent = msg["thread_id"]
        thread = parent or msg["id"]
        self.board.threads[author].add(thread)
        now = time.monotonic()
        self.last_activity = now
        mentioned = {m["external_id"] for m in msg["mentions"]}
        for a in self.agents:
            if a.name == author:
                continue
            found = {
                "mention": a.name in mentioned,
                "thread": parent in self.board.threads[a.name],
                "channel": not parent,
            }
            kind = next((k for k in ("mention", "thread", "channel") if found[k]), None)
            if kind is None or a.phase != "loop":
                continue
            a.notices.append(
                {"kind": kind if kind in ("mention", "channel") else "reply", "thread": thread, "from": author}
            )
            a.wake_first = a.wake_first or now
            a.wake_last_event = now

    @staticmethod
    def notice_line(notices) -> str | None:
        """legion controller/loop.py extended_notice_line (no channel suffix on a one-channel board)."""
        if not notices:
            return None
        groups = {}
        for n in notices:
            groups.setdefault((n["kind"], n["thread"]), []).append(n)
        ordered = sorted(groups.items(), key=lambda x: {"dm": 0, "mention": 1, "reply": 2}.get(x[0][0], 3))
        parts = []
        for (kind, thread), ns in ordered[:5]:
            names = list(dict.fromkeys(n["from"] for n in ns))
            shown = ", ".join(names[:3]) + (f", +{len(names) - 3} more" if len(names) > 3 else "")
            if kind == "mention":
                parts.append(f"{shown} mentioned you, thread {thread}")
            elif kind == "channel":
                parts.append(f"new topic, thread {thread} ({shown})")
            else:
                parts.append(f"{len(ns)} replies, thread {thread} ({shown})")
        if len(ordered) > 5:
            parts.append(f"+{len(ordered) - 5} more groups")
        return NOTICE_HEAD + "; ".join(parts) + ". Read them if useful."

    # ----- model calls
    async def chat(self, a: Agent, max_tokens: int) -> dict:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}] + a.messages,
            "tools": TOOLS,
            "tool_choice": "auto",
            "max_tokens": max_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 40,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last = None
        for attempt in range(6):
            try:
                async with self.http.post(
                    f"{self.base_url}/chat/completions", json=body, timeout=aiohttp.ClientTimeout(total=3600)
                ) as r:
                    data = await r.json(content_type=None)
                    if r.status == 400 and "context" in json.dumps(data).lower():
                        raise ModelError("context_length: " + json.dumps(data)[:300])
                    if r.status != 200:
                        last = f"HTTP {r.status}: {json.dumps(data)[:300]}"
                        await asyncio.sleep(2 * (attempt + 1))
                        continue
                    return data
            except (TimeoutError, aiohttp.ClientError, json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {e}"
                await asyncio.sleep(2 * (attempt + 1))
        raise ModelError(last or "model call failed")

    async def turn(self, a: Agent, text: str, kind: str, why: str):
        """One prompt -> Pi tool loop until a reply without tool calls, 60 calls, the token cap or the timeout."""
        a.messages.append({"role": "user", "content": text})
        rec = {"kind": kind, "why": why, "calls": 0, "reason": "completed", "out": 0, "t0": time.monotonic()}
        a.turns.append(rec)
        lim = self.limits
        deadline = time.monotonic() + lim.wall(lim.turn_timeout_s)
        try:
            await asyncio.wait_for(self._turn(a, kind, rec, deadline), lim.wall(lim.turn_timeout_s))
        except TimeoutError:
            rec["reason"] = "timeout"
            a.stuck_since = time.monotonic()
            self._close_dangling(a)
        except asyncio.CancelledError:
            rec["reason"] = "cancelled"
            self._close_dangling(a)
        except ModelError as e:
            rec["reason"] = "model_error"
            rec["error"] = str(e)[:300]
            a.model_errors += 1
            self._close_dangling(a)
            if "context_length" not in str(e):  # a server failure is infrastructure: the whole run is redone
                self.infra_error = self.infra_error or str(e)[:300]
        finally:
            rec["secs"] = round(time.monotonic() - rec.pop("t0"), 2)
            self.last_activity = time.monotonic()

    @staticmethod
    def _close_dangling(a: Agent):
        """Give every tool call without a result an 'aborted' result, so the history stays valid."""
        answered = {m.get("tool_call_id") for m in a.messages if m["role"] == "tool"}
        for m in reversed(a.messages):
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if tc["id"] not in answered:
                        a.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "Operation aborted"})
                break
            if m["role"] == "user":
                break

    async def _turn(self, a: Agent, kind: str, rec: dict, deadline: float):
        lim = self.limits
        final = kind == "final"
        for _ in range(lim.max_calls_per_turn):
            budget = (
                (lim.final_output_tokens - a.final_output_tokens)
                if final
                else (lim.agent_output_tokens - a.loop_output_tokens)
            )
            if budget <= 0:
                rec["reason"] = "agent_output_tokens"
                return
            data = await self.chat(a, min(lim.max_tokens_call, budget))
            choice = data["choices"][0]
            msg = choice["message"]
            usage = data.get("usage") or {}
            out = int(usage.get("completion_tokens") or 0)
            a.output_tokens += out
            rec["out"] += out
            if final:
                a.final_output_tokens += out
            else:
                a.loop_output_tokens += out
            a.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            a.cached_tokens += int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
            a.calls += 1
            rec["calls"] += 1
            calls = msg.get("tool_calls") or []
            entry = {"role": "assistant", "content": msg.get("content") or ""}
            capped = choice.get("finish_reason") == "length" and out >= budget
            if calls:
                entry["tool_calls"] = [
                    {
                        "id": c.get("id") or ("call_" + uuid.uuid4().hex[:16]),
                        "type": "function",
                        "function": {
                            "name": c["function"]["name"],
                            "arguments": c["function"].get("arguments") or "{}",
                        },
                    }
                    for c in calls
                ]
            a.messages.append(entry)
            if not calls:
                if capped:
                    rec["reason"] = "agent_output_tokens"
                return
            if capped:  # Pi does not run a tool call cut off by the budget clamp
                for c in entry["tool_calls"]:
                    a.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": c["id"],
                            "content": "Your output-token budget is used up. Give your best final answer.",
                        }
                    )
                rec["reason"] = "agent_output_tokens"
                return
            for c in entry["tool_calls"]:
                result = await self.tool(a, c, deadline)
                a.messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
        rec["reason"] = "max_turns"

    async def tool(self, a: Agent, call: dict, deadline: float) -> str:
        name, raw = call["function"]["name"], call["function"]["arguments"]
        if name not in ("read", "bash", "edit", "write"):
            return f"Tool {name} not found"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
        except Exception as e:
            return f'Invalid arguments for tool "{name}": {e}\n\nReceived arguments:\n{str(raw)[:2000]}'
        required = {"read": ["path"], "bash": ["command"], "edit": ["path", "edits"], "write": ["path", "content"]}
        missing = [k for k in required[name] if k not in args]
        if missing:
            return (
                f'Validation failed for tool "{name}":\n'
                + "\n".join(f"  - {k}: must have required property '{k}'" for k in missing)
                + f"\n\nReceived arguments:\n{json.dumps(args)[:2000]}"
            )
        sb = a.sandbox
        try:
            if name == "bash":
                return await sb.bash(str(args["command"]), args.get("timeout"), deadline)
            if name == "read":
                return await asyncio.to_thread(sb.read, str(args["path"]), args.get("offset"), args.get("limit"))
            if name == "write":
                return await asyncio.to_thread(sb.write, str(args["path"]), str(args["content"]))
            edits = args["edits"]
            if not isinstance(edits, list) or not all(
                isinstance(e, dict) and "oldText" in e and "newText" in e for e in edits
            ):
                return 'Validation failed for tool "edit":\n  - edits: must be an array of {oldText, newText}'
            return await asyncio.to_thread(sb.edit, str(args["path"]), edits)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return f"{type(e).__name__}: {e}"

    # ----- controller (legion LoopEngine in controller mode, one type)
    def start_turn(self, a: Agent, text: str, kind: str, why: str):
        self.last_activity = time.monotonic()
        a.task = asyncio.create_task(self.turn(a, text, kind, why))

    async def control(self):
        lim = self.limits
        t0 = time.monotonic()
        for a in self.agents:  # round 1 for every agent at once (max_working 4 = the team size)
            self.start_turn(a, self.first_prompt(a), "loop", "start")
        while True:
            await asyncio.sleep(0.25)
            now = time.monotonic()
            if self.infra_error:
                return "infra_error"
            if now - t0 > lim.wall(lim.run_timeout_s):
                return "run_timeout"
            # ---- turns that ended
            for a in self.agents:
                if a.task is None or not a.task.done():
                    continue
                a.task = None
                reason = a.turns[-1]["reason"]
                if a.phase == "final":
                    a.phase = "done"
                elif a.phase == "loop":
                    if reason == "agent_output_tokens" or a.loop_output_tokens >= lim.agent_output_tokens:
                        a.phase, a.left_reason, a.notices = "final_due", "agent_output_tokens", []
                    elif self.mode == "solo" and reason != "timeout":  # every: turn_end, max_rounds 1
                        a.phase, a.left_reason = "left", "max_rounds"
                if reason != "timeout":
                    a.stuck_since = None
            # ---- type-wide stop conditions
            if self.loop_stopped is None:
                if now - t0 >= lim.wall(lim.until_s):
                    self.loop_stopped = "until"
                elif not any(a.phase == "loop" for a in self.agents):
                    self.loop_stopped = "agents_done"
                else:
                    settled = all(
                        not a.busy and not a.notices and (a.stuck_since is None or a.nudges >= lim.max_nudges)
                        for a in self.agents
                    )
                    if settled:
                        self.settled_since = self.settled_since or now
                        if now - max(self.settled_since, self.last_activity) >= lim.quiet_s:
                            self.loop_stopped = "quiet"
                    else:
                        self.settled_since = None
                if self.loop_stopped:
                    self.loop_stopped_at = now
                    for a in self.agents:
                        a.notices = []
                        if a.phase in ("loop", "left"):
                            a.phase = "final_due"
            # ---- prompts to idle agents
            for a in self.agents:
                if a.busy:
                    continue
                if a.phase == "final_due":
                    a.phase = "final"
                    a.stuck_since = None
                    self.start_turn(a, FINAL_PROMPT, "final", f"final: {a.left_reason or self.loop_stopped}")
                    continue
                if a.phase != "loop":
                    continue
                if a.stuck_since is not None:
                    if a.nudges < lim.max_nudges and now - a.stuck_since >= lim.nudge_after_s:
                        a.nudges += 1
                        a.stuck_since = None
                        self.start_turn(a, RESUME_PROMPT, "loop", "resume")
                    continue
                if a.notices and a.wake_first is not None:
                    due = now - a.wake_last_event >= lim.wake_debounce_s or now - a.wake_first >= lim.wake_max_delay_s
                    if due and now - a.wake_last_prompt >= lim.wake_min_gap_s:
                        text = f"{TEAM_PROMPT.rstrip()}\n\n{self.notice_line(a.notices)}"
                        a.notices, a.wake_first, a.wake_last_event = [], None, None
                        a.wake_last_prompt = now
                        a.wakes += 1
                        self.start_turn(a, text, "loop", "wake")
            # ---- finish
            if self.loop_stopped:
                if all(a.phase == "done" and not a.busy for a in self.agents):
                    return self.loop_stopped
                if now - self.loop_stopped_at > lim.final_timeout_s:
                    return self.loop_stopped + "+final_timeout"

    async def go(self) -> dict:
        started = time.time()
        try:
            end = await self.control()
        finally:
            tasks = [a.task for a in self.agents if a.busy]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        result = {
            "run_id": self.run_id,
            "task": self.task["task"],
            "bench": self.task["bench"],
            "mode": self.mode,
            "k": self.k,
            "model": self.model,
            "end": end,
            "infra_error": self.infra_error,
            "wall_s": round(time.time() - started, 1),
            "started": started,
            "agents": [],
            "board": self.board.messages if self.board else None,
        }
        for a in self.agents:
            answer, status = read_answer(a.sandbox.app / "answer.txt")
            result["agents"].append(
                {
                    "name": a.name,
                    "answer": answer,
                    "answer_status": status,
                    "output_tokens": a.output_tokens,
                    "loop_output_tokens": a.loop_output_tokens,
                    "final_output_tokens": a.final_output_tokens,
                    "prompt_tokens": a.prompt_tokens,
                    "cached_tokens": a.cached_tokens,
                    "calls": a.calls,
                    "turns": a.turns,
                    "wakes": a.wakes,
                    "nudges": a.nudges,
                    "left_reason": a.left_reason,
                    "posts": self.board.posts.get(a.name, 0) if self.board else 0,
                    "board_calls": a.board_calls,
                    "model_errors": a.model_errors,
                    "messages": a.messages,
                }
            )
            self.server.tokens.pop(a.token, None)
        shutil.rmtree(self.root, ignore_errors=True)
        return result


def read_answer(path: Path):
    """grade_task.py read_own: a regular file of at most 10,000 bytes."""
    try:
        if path.is_symlink():
            return None, "answer file rejected: link"
        if not path.exists():
            return None, "no answer file"
        if not path.is_file():
            return None, "answer file rejected: not a regular file"
        data = path.read_bytes()
        if len(data) > 10_000:
            return None, "answer file larger than 10000 bytes"
        return data.decode("utf-8", "replace"), "ok"
    except OSError as e:
        return None, f"answer file rejected: {e}"


def legion_tool_script(port: int) -> str:
    """The `legion-tool` CLI the agents call from bash (stdlib only; errors print {"error": ...} and exit 1)."""
    return (
        """#!/usr/bin/env python3
import json, os, sys, urllib.request
URL = "http://127.0.0.1:%d/call"
LIST = {"message_board.post": {"text": "string", "channel": "string (default general)", "reply_to": "integer",
                               "request_id": "string", "path": "string"},
        "message_board.read": {"channel": "string (default general)", "after": "integer (default 0)",
                               "limit": "integer 1-100 (default 50)", "unread": "boolean", "compact": "boolean"},
        "message_board.wait": {"cursor": "integer", "timeout": "integer 0-25 (default 25)", "unread": "boolean",
                               "compact": "boolean", "channel": "string (default general)"}}
def out(obj, code=0):
    print(json.dumps(obj, ensure_ascii=False)); sys.exit(code)
argv = sys.argv[1:]
if not argv or argv[0] in ("-h", "--help"):
    out({"usage": "legion-tool NAME --json '{...}' | legion-tool --list", "tools": sorted(LIST)})
if argv[0] == "--list":
    out({"tools": LIST})
name, rest, args = argv[0], argv[1:], {}
if rest:
    raw = None
    if rest[0] == "--json" and len(rest) >= 2:
        raw = sys.stdin.read() if rest[1] == "-" else rest[1]
    elif rest[0].startswith("--json="):
        raw = rest[0][7:]
    else:
        out({"error": "unexpected arguments: " + " ".join(rest) + "; use --json '{...}'"}, 1)
    try:
        args = json.loads(raw)
    except Exception as e:
        out({"error": "--json is not valid JSON: %%s" %% e}, 1)
if not isinstance(args, dict):
    out({"error": "--json must be an object"}, 1)
if name not in LIST:
    out({"error": "unknown tool: %%s" %% name}, 1)
req = urllib.request.Request(URL, data=json.dumps({"token": os.environ.get("LEGION_AGENT_TOKEN"), "tool": name,
                             "args": args}).encode(), headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
except Exception as e:
    out({"error": "board: %%s" %% type(e).__name__}, 1)
if "error" in res:
    out({"error": res["error"]}, 1)
out(res["result"])
"""
        % port
    )
