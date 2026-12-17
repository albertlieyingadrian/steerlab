# ruff: noqa: E501
"""Modal backend for ctb_eval (amendment A2): the same sampling calls as common.sample_many, served by vLLM on Modal.

Analogy: instead of phoning in each question (Tinker), we collect every question that arrives within a couple of
seconds into one envelope, post it to a rented GPU (`vllm_batch` in modal_app.py), and hand each caller its answers
when the envelope comes back. One envelope per round keeps model loads to about two per evaluated model.

Jobs and outputs live on the Modal volume `ctb` (jobs/<name>.jsonl, out/<name>.jsonl); the round name is a hash of the
requests, so a re-run after a crash reuses whatever the GPU already finished.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

APP = "ctb-main"
CALLS = C.RESULTS / "modal_calls.jsonl"


def _vol():
    return modal.Volume.from_name("ctb")


def run_batch(model: str, jobs: list[dict], name: str, **spec_extra) -> dict[str, dict]:
    """Upload jobs, run vllm_batch on Modal, return {job id: output row}. Blocking."""
    vol = _vol()
    data = "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs).encode()
    with vol.batch_upload(force=True) as b:
        b.put_file(io.BytesIO(data), f"jobs/{name}.jsonl")
    spec = {"model": model, "jobs": f"jobs/{name}.jsonl", "out": f"out/{name}.jsonl", **spec_extra}
    call = modal.Function.from_name(APP, "vllm_batch").spawn(spec)
    t0 = time.time()
    print(f"[modal] {name}: {len(jobs)} jobs on {model} ({call.object_id})", flush=True)
    res = call.get()
    with CALLS.open("a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fn": "vllm_batch", "run": name, "call": call.object_id,
                             "model": model, "jobs": len(jobs), "result": res, "wall_min": round((time.time() - t0) / 60, 2)}) + "\n")  # fmt: skip
    out = {}
    for line in b"".join(vol.read_file(f"out/{name}.jsonl")).decode().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["job"]] = r
    missing = [j["job"] for j in jobs if j["job"] not in out]
    assert not missing, f"{len(missing)} jobs missing from out/{name}.jsonl, e.g. {missing[:3]}"
    return out


class ModalBatcher:
    """Drop-in for common.sample_many(client, r, convs, meter, ...): `await b.sample_many(convs, max_tokens=..., ...)`."""

    def __init__(self, model: str, name: str, debounce: float = 3.0, **spec_extra):
        self.model, self.name, self.debounce, self.extra = model, name, debounce, spec_extra
        self.pending: list = []
        self.task: asyncio.Task | None = None

    async def sample_many(
        self, convs, *, max_tokens: int, temperature: float, top_p: float = 1.0, n: int = 1, desc: str = "", **_
    ):
        fut = asyncio.get_running_loop().create_future()
        self.pending.append(
            (convs, {"max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "n": n}, fut, desc)
        )
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._flush())
        return await fut

    async def _flush(self) -> None:
        seen = -1
        while seen != len(self.pending):  # wait until no new request arrived for `debounce` seconds
            seen = len(self.pending)
            await asyncio.sleep(self.debounce)
        batch, self.pending = self.pending, []
        jobs = [
            {"job": f"{desc}|{i}", "messages": m, **kw} for convs, kw, _, desc in batch for i, m in enumerate(convs)
        ]
        h = hashlib.md5("".join(sorted(d for *_, d in batch)).encode()).hexdigest()[:8]
        try:
            res = await asyncio.to_thread(run_batch, self.model, jobs, f"{self.name}-{h}", **self.extra)
            for convs, _, fut, desc in batch:
                out = []
                for i in range(len(convs)):
                    r = res[f"{desc}|{i}"]
                    per = r["n_out"] // max(1, len(r["texts"]))
                    out.append(
                        [
                            {"text": t, "finished": f == "stop", "n_tokens": per}
                            for t, f in zip(r["texts"], r["finish"], strict=False)
                        ]
                    )
                fut.set_result(out)
        except Exception as e:
            for *_, fut, _d in batch:
                if not fut.done():
                    fut.set_exception(e)
        if self.pending:
            self.task = asyncio.create_task(self._flush())
