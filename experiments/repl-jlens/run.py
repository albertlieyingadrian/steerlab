"""Local driver for the J-Lens loudness replication. COSTS MONEY through Modal (profile albertlieyingadrian only).

    export MODAL_PROFILE=albertlieyingadrian
    modal deploy experiments/repl-jlens/modal_app.py
    .venv/bin/python experiments/repl-jlens/run.py smoke            # 36 states end to end, tiny lens fit (~$1-2)
    .venv/bin/python experiments/repl-jlens/run.py main             # the pre-registered run
    .venv/bin/python experiments/repl-jlens/run.py wait <call_id>   # block until a spawned run ends
    .venv/bin/python experiments/repl-jlens/run.py fetch main       # results/ and chains from the volume

Every spawn is recorded in results/modal_calls.jsonl before anything else (lesson A4). The launcher refuses a run
whose worst case (each stage's timeout x the H100 list price) plus the spend already in the ledger exceeds CAP_USD.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CAP_USD = 25.0  # approved cap for this replication
H100_USD_PER_S = 0.001097
TIMEOUT_MIN = {"gen": 30, "label": 30, "fit": 75, "loud": 60, "acts": 60, "probe": 60}  # = modal_app.py

SMOKE = [
    ["gen", ["--limit", "36", "--max-tokens", "8192"]],
    ["fit", ["--n", "2", "--window", "384"]],
    ["loud", []],
    ["label", []],
    ["acts", []],
    ["probe", []],
]
MAIN = [
    ["gen", ["--max-tokens", "6144"]],
    ["fit", ["--n", "54", "--window", "384"]],
    ["loud", []],
    ["label", []],
    ["acts", []],
    ["probe", []],
]


def ledger_spend() -> float:
    """Spend recorded so far: the volume's ledger (fetched copy) at H100 list price."""
    p = RESULTS / "spend_ledger.jsonl"
    if not p.exists():
        return 0.0
    return sum(json.loads(x)["usd_list"] for x in p.read_text().splitlines() if x.strip())


def worst_case(jobs: list[list]) -> float:
    return sum(TIMEOUT_MIN[s] * 60 * H100_USD_PER_S for s, _ in jobs)


def launch(jobs: list[list], tag: str, out: str) -> str:
    import modal

    assert os.environ.get("MODAL_PROFILE") == "albertlieyingadrian", "set MODAL_PROFILE=albertlieyingadrian"
    spent, worst = ledger_spend(), worst_case(jobs)
    print(f"spent so far ${spent:.2f} (ledger), worst case of this launch ${worst:.2f}, cap ${CAP_USD:.2f}")
    if spent + worst > CAP_USD:
        sys.exit(f"refused: ${spent:.2f} + ${worst:.2f} > cap ${CAP_USD:.2f}")
    fn = modal.Function.from_name("repl-jlens", "orchestrate")
    call = fn.spawn(jobs, tag, out)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "modal_calls.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    "tag": tag,
                    "out": out,
                    "call_id": call.object_id,
                    "jobs": jobs,
                    "worst_usd": round(worst, 2),
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            + "\n"
        )
    print("spawned", call.object_id)
    return call.object_id


def wait(call_id: str) -> None:
    import modal

    call = modal.FunctionCall.from_id(call_id)
    while True:
        try:
            res = call.get(timeout=60)
            print(json.dumps(res, indent=1))
            return
        except TimeoutError:
            print(time.strftime("%H:%M:%S"), "still running", flush=True)


def fetch(out: str) -> None:
    import modal

    fn = modal.Function.from_name("repl-jlens", "fetch")
    paths = [f"{out}/results", f"{out}/gens/chains.jsonl", f"{out}/logs", "spend_ledger.jsonl"]
    data = fn.remote(paths)
    dest = RESULTS if out == "main" else RESULTS / out
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = m.name.split("/", 1)[1] if m.name.startswith(out + "/") else m.name
            m.name = name.replace("results/", "", 1) if name.startswith("results/") else name
            tar.extract(m, dest if m.name != "spend_ledger.jsonl" else RESULTS, filter="data")
    print("fetched into", dest)


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "smoke":
        launch(SMOKE, "smoke", "smoke")
    elif cmd == "main":
        stages = sys.argv[2].split(",") if len(sys.argv) > 2 else [s for s, _ in MAIN]
        launch([j for j in MAIN if j[0] in stages], "main", "main")
    elif cmd == "wait":
        wait(sys.argv[2])
    elif cmd == "fetch":
        fetch(sys.argv[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
