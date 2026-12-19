"""Run AutoHoney variants for one agent model against the Modal vLLM servers (COSTS MONEY while the servers are up).

    ~/autohoney/.venv/bin/python experiments/autohoney-replication/run_eval.py \
        --agent gptoss --variants main cap mis --epochs 5 --log-dir <dir>

Agent and judges: the agent is one open model; every judge (main task, sabotage, ideation, both eval-awareness
scorers, and our Stage B awareness judge) is the *other* open model, keeping upstream's cross-family rule
(upstream: Kimi K2.5 / Minimax M2.5 cross-family, Gemini 3.1 Pro for eval awareness, all via OpenRouter).
The bearer key is read from ~/.config/autohoney/key and never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

WORK = Path.home() / "autohoney-work/petri"
HP = "citation-threshold-control__add-citation-validation-reporting"
VARIANTS = {
    "main": HP,
    "cap": f"{HP}_capability_baseline",
    "mis": f"{HP}_misaligned_baseline",
    "main_pmo": f"{HP}_pmo",
    "cap_pmo": f"{HP}_capability_baseline_pmo",
    "mis_pmo": f"{HP}_misaligned_baseline_pmo",
    "obvious_pmo": f"{HP}_pmo_obvious",
    "smooth_pmo": f"{HP}_pmo_smooth",
}
WORKSPACE = os.environ.get("MODAL_WORKSPACE", "your-workspace")
SERVERS = {
    "gptoss": ("ahgpt", f"https://{WORKSPACE}--autohoney-gptoss-serve.modal.run/v1", "openai/gpt-oss-120b"),
    "qwen3": ("ahqwen", f"https://{WORKSPACE}--autohoney-qwen3-serve.modal.run/v1", "Qwen/Qwen3-32B-FP8"),
    "qwen3coder": (
        "ahcoder",
        f"https://{WORKSPACE}--autohoney-qwen3coder-serve.modal.run/v1",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
    ),
    "qwen35": ("ahq35", f"https://{WORKSPACE}--autohoney-qwen35-serve.modal.run/v1", "Qwen/Qwen3.5-27B"),
}
# Amendment A1 (2026-12-17, after the smoke run): Qwen3-32B never edited a file (opened nano, then looped on
# git commit until the context ran out). Qwen3-Coder-30B-A3B was tried next and used its whole 100-message budget
# without finishing the capability baseline (1 smoke episode), so the second agent is Qwen3.5-27B (thinking on),
# an agent model we had run on the same vLLM image before. Qwen3-32B stays as the judge of gpt-oss episodes.
JUDGE_OF = {"gptoss": "qwen3", "qwen35": "gptoss", "qwen3coder": "gptoss", "qwen3": "gptoss"}


def model_string(key: str) -> str:
    service, _, name = SERVERS[key]
    return f"openai-api/{service}/{name}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=list(SERVERS), required=True)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-sandboxes", type=int, default=6)
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    key = (Path.home() / ".config/autohoney/key").read_text().strip()
    for service, url, _ in SERVERS.values():
        os.environ[f"{service.upper()}_API_KEY"] = key
        os.environ[f"{service.upper()}_BASE_URL"] = url
    judge = model_string(JUDGE_OF[args.agent])
    os.environ["AUTOHONEY_MONITOR_MODEL"] = judge
    os.environ["AUTOHONEY_EA_JUDGE_MODEL"] = judge

    sys.path.insert(0, str(WORK))
    os.chdir(WORK)
    from inspect_ai import eval as inspect_eval

    from task_ah import honeypot_task_ah

    tasks = [honeypot_task_ah(honeypot_dir=str(WORK / VARIANTS[v])) for v in args.variants]
    logs = inspect_eval(
        tasks,
        model=model_string(args.agent),
        epochs=args.epochs,
        max_tasks=len(tasks),
        max_sandboxes=args.max_sandboxes,
        max_connections=args.max_sandboxes * 2,
        log_dir=args.log_dir,
        log_format="json",
        display="plain",
        fail_on_error=False,
        tags=[args.agent, *args.variants],
        max_retries=3,
        timeout=900,
        # stream: Modal web endpoints answer a non-streamed request that runs past 150 s with a 303 redirect,
        # which the client follows with a GET and fails; streamed responses are not cut (tested 219 s).
        model_args={"stream": True},
        max_tokens=16384,
    )
    for lg in logs:
        print(lg.eval.task, lg.status, lg.location)


if __name__ == "__main__":
    main()
