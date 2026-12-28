"""Deploy, spawn, follow and bill the Modal calls of saydo-vjepa-monitor (COSTS MONEY for fetch, encode, vlm).

    python launch.py deploy
    python launch.py put-mujoco                       # upload our MuJoCo stills (~/scratch/saydo-vjepa-monitor/mj) to the volume
    python launch.py fetch                            # SayDo frames parquet -> volume (CPU)
    python launch.py encode <mujoco|saydo> <tag> [episodes.json]
    python launch.py vlm <tag> <episodes.json>
    python launch.py wait <call_id> | status | get <volume path> <local path> | bill

Call ids go to results/calls.jsonl before anything else. Cap: every spawn is refused if billed spend plus the worst case of
open calls (their hard timeouts x list price x 1.1 for CPU and memory) would pass CAP_USD.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CALLS = RES / "calls.jsonl"
BILLING = RES / "modal_billing.json"
WORK = Path.home() / "scratch/saydo-vjepa-monitor"
APP = "saydo-vjepa-monitor"
PROFILE = "albertlieyingadrian"
START_DATE = "2026-12-28"
CAP_USD = 12.0
RATE = {"L40S": 1.95, "CPU": 0.10}  # $/hour, Modal list price (CPU: 2 cores + 8 GB, rounded up)
WORST_H = {"fetch": 0.5, "encode": 75 / 60, "vlm": 1.0}  # = the function timeouts in modal_app.py
GPU = {"fetch": "CPU", "encode": "L40S", "vlm": "L40S"}
MODAL = str(Path(sys.executable).parent / "modal")
os.environ["MODAL_PROFILE"] = PROFILE


def rows() -> list[dict]:
    return [json.loads(x) for x in CALLS.read_text().splitlines()] if CALLS.exists() else []


def worst_case(fn: str) -> float:
    return round(RATE[GPU[fn]] * 1.1 * WORST_H[fn], 2)


def billed() -> float:
    return json.loads(BILLING.read_text())["billed_usd"] if BILLING.exists() else 0.0


def guard(cost: float) -> None:
    open_cost = sum(r["worst_usd"] for r in rows() if not r.get("settled"))
    total = billed() + open_cost + cost
    if total > CAP_USD:
        sys.exit(f"refused: billed {billed():.2f} + open {open_cost:.2f} + this {cost:.2f} > cap {CAP_USD}")


def record(r: dict) -> None:
    RES.mkdir(exist_ok=True)
    with CALLS.open("a") as f:
        f.write(json.dumps(r) + "\n")


def fn(name: str):
    import modal

    return modal.Function.from_name(APP, name)


def spawn(name: str, *args) -> None:
    cost = worst_case(name)
    guard(cost)
    call = fn(name).spawn(*args)
    shown = [a if not isinstance(a, list) else f"<{len(a)} episodes>" for a in args]
    record(
        {"fn": name, "call_id": call.object_id, "args": shown, "worst_usd": cost, "time": dt.datetime.now().isoformat()}
    )
    print(name, call.object_id, shown, f"worst case ${cost}")


def deploy() -> None:
    env = {**os.environ, "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
    subprocess.run([MODAL, "deploy", str(HERE / "modal_app.py")], check=True, cwd=HERE, env=env)


def put_mujoco() -> None:
    for name in ("ep9_train", "ep9_test"):
        subprocess.run(
            [MODAL, "volume", "put", "-f", APP, str(WORK / "mj" / f"{name}.npz"), f"/mj/{name}.npz"], check=True
        )


def episodes_arg(path: str | None):
    return json.loads(Path(path).read_text()) if path else None


def wait(call_id: str) -> None:
    import modal

    out = modal.FunctionCall.from_id(call_id).get()
    print(json.dumps(out, indent=1)[:4000])
    all_rows = rows()
    for r in all_rows:
        if r["call_id"] == call_id:
            r["settled"], r["result"] = (
                True,
                {k: v for k, v in out.items() if k != "shapes"} if isinstance(out, dict) else out,
            )
    CALLS.write_text("".join(json.dumps(r) + "\n" for r in all_rows))


def status() -> None:
    import modal

    for r in rows():
        if r.get("settled"):
            continue
        try:
            modal.FunctionCall.from_id(r["call_id"]).get(timeout=0)
            state = "done (run wait)"
        except TimeoutError:
            state = "running"
        except Exception as e:  # noqa: BLE001, RUF100 (report any remote failure, keep listing)
            state = f"failed: {type(e).__name__}: {str(e)[:200]}"
        print(r["fn"], r["call_id"], r["args"], state)


def get(src: str, dst: str) -> None:
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([MODAL, "volume", "get", "--force", APP, src, dst], check=True)


def bill() -> None:
    end = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    res = subprocess.run([MODAL, "billing", "report", "--start", START_DATE, "--end", end, "--resolution", "h",
                          "--json"], capture_output=True, text=True, check=True)  # fmt: skip
    brows = [r for r in json.loads(res.stdout) if r.get("description") == APP]
    total = sum(float(r["cost"]) for r in brows)
    RES.mkdir(exist_ok=True)
    BILLING.write_text(json.dumps({"billed_usd": round(total, 4), "checked": dt.datetime.now().isoformat(),
                                   "profile": PROFILE, "app": APP, "rows": brows}, indent=1))  # fmt: skip
    print(f"billed {total:.4f} over {len(brows)} rows")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "encode":
        spawn("encode", args[0], args[1], episodes_arg(args[2] if len(args) > 2 else None))
    elif cmd == "vlm":
        spawn("vlm", args[0], episodes_arg(args[1]))
    elif cmd == "fetch":
        spawn("fetch")
    else:
        {"deploy": deploy, "put-mujoco": put_mujoco, "wait": wait, "status": status, "get": get, "bill": bill}[cmd](
            *args
        )
