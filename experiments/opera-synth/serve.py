"""Client side of modal_app.py: chunked calls, a spend ledger and a hard cap.

Every remote call is ledgered with its client wall time (cold starts included) at the H100 list rate, and the next
call is refused once the ledger passes CAP_USD. The billing report is the final record (it also counts the idle
minutes before a container scales down); the ledger is the guard.

    from serve import chat, choice
    rows = chat("qwen", items)     # items: {messages, max_tokens, temperature, top_p, n}
    rows = choice("gemma", items)  # items: {messages, options}
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from common import RESULTS

os.environ["MODAL_PROFILE"] = "albertlieyingadrian"  # this study's only workspace; modal is imported after it

APP = "opera-synth"
H100_PER_S = 3.95 / 3600
CAP_USD = float(os.environ.get("OPERA_MODAL_CAP", "70"))
LEDGER = RESULTS / "spend_modal.jsonl"


def spent() -> float:
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line)["usd_est"] for line in LEDGER.read_text().splitlines() if line.strip())


def _ledger(key: str, method: str, n: int, wall: float, gpu_s: float, stage: str) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stage": stage,
        "model": key,
        "method": method,
        "items": n,
        "wall_s": round(wall, 1),
        "gpu_s": round(gpu_s, 1),
        "usd_est": round(wall * H100_PER_S, 4),
    }
    with LEDGER.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


KEY_CLASS = {"gemma": "LLMNew"}  # gemma runs on the newer vLLM image (modal_app.py)
_cls: dict = {}


def _llm(key: str):
    name = KEY_CLASS.get(key, "LLM")
    if name not in _cls:
        import modal

        _cls[name] = modal.Cls.from_name(APP, name)
    return _cls[name](key=key)


def _call(key: str, method: str, items: list[dict], chunk: int, workers: int, stage: str) -> list[dict]:
    if not items:
        return []
    s = spent()
    if s >= CAP_USD:
        raise SystemExit(f"Modal ledger ${s:.2f} has reached the cap ${CAP_USD:.0f}; refusing {stage}")
    parts = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    obj = _llm(key)
    fn = getattr(obj, method)

    def one(part):
        t0 = time.time()
        for attempt in range(3):
            try:
                res = fn.remote(part)
                break
            except Exception as e:  # transient gRPC or container loss: retry the chunk
                if attempt == 2:
                    raise
                print(
                    f"  retry {attempt + 1} {key}.{method}: {type(e).__name__}: {str(e)[:160]}",
                    flush=True,
                )
                time.sleep(10 * (attempt + 1))
        _ledger(key, method, len(part), time.time() - t0, res["seconds"], stage)
        return res["rows"]

    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, parts))
    return [r for rs in out for r in rs]


def chat(key: str, items: list[dict], chunk: int = 400, workers: int = 1, stage: str = "") -> list[dict]:
    return _call(key, "chat", items, chunk, workers, stage)


def choice(key: str, items: list[dict], chunk: int = 2000, workers: int = 1, stage: str = "") -> list[dict]:
    return _call(key, "choice", items, chunk, workers, stage)
