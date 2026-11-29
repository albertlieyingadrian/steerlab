"""Local driver for the deployed Modal app: upload, spawn (call ids saved to logs/calls.jsonl), wait, download.

MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/run.py put data/work/x.jsonl data/x.jsonl
MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/run.py spawn vllm_batch '{...}' --gpu H200:2
MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/run.py wait <call_id>
MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/run.py get out/teacher1.jsonl data/work/out1.jsonl
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
APP = os.environ.get("SOTA_APP", "sota-video-notes")  # a second deployment of the same file: sota-video-notes-b
VOLUME = os.environ.get("SOTA_VOLUME", "sota-video-notes")
MODAL = str(Path(sys.executable).parent / "modal")


def put(local: str, remote: str) -> None:
    subprocess.run([MODAL, "volume", "put", "--force", VOLUME, str(HERE / local), remote], check=True)


def get(remote: str, local: str) -> None:
    dst = HERE / local
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    subprocess.run([MODAL, "volume", "get", "--force", VOLUME, remote, str(tmp)], check=True, stdout=subprocess.DEVNULL)
    tmp.replace(dst)


def spawn(fn: str, spec, gpu: str | None = None, tag: str = "") -> str:
    f = modal.Function.from_name(APP, fn)
    if gpu:
        f = f.with_options(gpu=gpu)
    call = f.spawn(spec) if isinstance(spec, dict) else f.spawn(*spec)
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "calls.jsonl", "a") as fh:
        fh.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "fn": fn, "gpu": gpu, "tag": tag, "profile": os.environ.get("MODAL_PROFILE"),
                             "call_id": call.object_id, "spec": spec}) + "\n")  # fmt: skip
    print(call.object_id)
    return call.object_id


def wait(call_id: str, timeout: float | None = None):
    """Block on a call. Local network errors (DNS, dropped connections) are retried for up to an hour; only an error
    raised by the remote function counts as a failure."""
    import time

    fc = modal.FunctionCall.from_id(call_id)
    t0 = time.time()
    while True:
        try:
            res = fc.get(timeout=timeout)
            ok = True
            break
        except TimeoutError:
            raise
        except (ConnectionError, OSError, modal.exception.ConnectionError) as e:
            if time.time() - t0 > 3600:
                res, ok = {"error": repr(e)[:500]}, False
                break
            print("network error, retrying:", repr(e)[:120], flush=True)
            time.sleep(30)
        except Exception as e:
            res, ok = {"error": repr(e)[:500]}, False
            break
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / "done.jsonl", "a") as fh:
        fh.write(
            json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "call_id": call_id, "ok": ok}) + "\n"
        )
    if ok:
        with open(LOGS / "results.jsonl", "a") as fh:
            fh.write(json.dumps({"call_id": call_id, "result": res}, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str)[:3000])
    if not ok:
        raise RuntimeError(res["error"])
    return res


def find_call(tag: str) -> str | None:
    """The most recent call spawned with this tag that has not failed, for resuming a chain."""
    failed = {r["call_id"] for r in _jsonl(LOGS / "done.jsonl") if not r["ok"]}
    hits = [r["call_id"] for r in _jsonl(LOGS / "calls.jsonl") if r["tag"] == tag and r["call_id"] not in failed]
    return hits[-1] if hits else None


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def spawn_or_reuse(fn: str, spec, tag: str, gpu: str | None = None) -> str:
    cid = find_call(tag)
    if cid:
        print("reusing", tag, cid, flush=True)
        return cid
    return spawn(fn, spec, gpu, tag)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "put":
        put(sys.argv[2], sys.argv[3])
    elif cmd == "get":
        get(sys.argv[2], sys.argv[3])
    elif cmd == "spawn":
        gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else None
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
        spawn(sys.argv[2], json.loads(sys.argv[3]), gpu, tag)
    elif cmd == "wait":
        wait(sys.argv[2])
