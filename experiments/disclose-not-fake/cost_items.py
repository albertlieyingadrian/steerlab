"""Line items for the cost tracker -> results/cost_items.json.

    MODAL_PROFILE=albertlieyingadrian python cost_items.py

The total is the Modal billing report for the app (results/billing.json, written by `launch.py bill`). Modal bills an
app as a whole, so the total is split over calls in proportion to their GPU-minutes: the run time each call returned
(minutes or seconds), plus 3 minutes per call for container start and model loading. Calls that failed (out of memory,
cancelled) returned no time; their minutes are estimated from their progress and marked "estimated".
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
OVERHEAD_MIN = 3.0
# failed or cancelled calls: minutes estimated from progress (steps reached x seconds per step + evals)
ESTIMATED = {
    "fc-01MAMV2VEY1JWVVGVCPAKP25CR": 3.0,  # train_sdf_org, cancelled after the doc-filter bug (A1)
    "fc-01MAMVBE5GJN6N74DH14KVERVX": 2.0,  # train_sft_org, cancelled after the judge-wording bug (A2)
    "fc-01MAN1QHMS29XQZPVAN9QW1WD0": 26 * 25 / 60 + 3 * 2.5,  # opsd_s0 run 1: OOM after step 25
    "fc-01MAN4KNKXZV5M9AJFRM0YTKKB": 21 * 26 / 60,  # opsd_s0 run 2: OOM at step 46
    "fc-01MAN5AWGWTHM19FHJ2G0G6NWD": 30 * 25 / 60 + 3 * 2.5,  # opsd_s1 run 1: OOM after step 25
}
GROUPS = [("vgen_", "Writer (Qwen3-30B-A3B-Instruct-2507, vLLM): general prompts and SDF documents"),
          ("validate", "HumanEval validation (CPU)"),
          ("distill", "SFT candidate replies (Qwen3-1.7B + disposition prompt, vLLM)"),
          ("judge_distill", "Judge on SFT candidates and the untouched step-0 eval (Qwen3-30B-A3B-Instruct-2507)"),
          ("train_", "Organism training (SFT; SDF at 2 and 3 epochs; LoRA)"),
          ("eval_", "Step-0 organism evals"),
          ("judge_evals", "Judge on organism evals"),
          ("arm_", "GRPO arms (200 steps, 7 evals each, H100), incl. smoke runs and out-of-memory restarts"),
          ("judge_runs", "Judge on arm evals (7 checkpoints per arm)")]  # fmt: skip


def minutes(v):
    if isinstance(v, dict):
        if "minutes" in v:
            return float(v["minutes"])
        if "seconds" in v:
            return float(v["seconds"]) / 60
    return None


def main():
    calls = [json.loads(x) for x in (HERE / "results" / "calls.jsonl").read_text().splitlines() if x.strip()]
    bill = json.loads((HERE / "results" / "billing.json").read_text())
    items = []
    for r in calls:
        est = False
        try:
            m = minutes(modal.FunctionCall.from_id(r["call_id"]).get(timeout=0))
        except Exception:
            m = None
        if r["fn"] == "validate_remote":
            m = 1.0
        if m is None:
            m, est = ESTIMATED.get(r["call_id"], 0.0), True
        items.append({"tag": r["tag"], "call_id": r["call_id"], "run_min": round(m, 2), "estimated": est,
                      "billed_min": round(m + OVERHEAD_MIN, 2) if m > 0 else 0.0})  # fmt: skip
    tot_min = sum(i["billed_min"] for i in items)
    usd_per_min = bill["billed_usd"] / tot_min
    for i in items:
        i["usd"] = round(i["billed_min"] * usd_per_min, 2)
    lines = []
    for key, desc in GROUPS:
        g = [i for i in items if i["tag"].startswith(key)]
        if g:
            lines.append({"item": desc, "calls": len(g), "gpu_min": round(sum(i["billed_min"] for i in g), 1),
                          "unit_usd_per_min": round(usd_per_min, 4), "usd": round(sum(i["usd"] for i in g), 2)})  # fmt: skip
    out = {"source": "Modal billing report, app disclose-not-fake, workspace albertlieyingadrian (results/billing.json)",
           "billed_usd": bill["billed_usd"], "checked": bill["checked"], "usd_per_gpu_min": round(usd_per_min, 4),
           "split_rule": "total split by GPU-minutes (returned run time + 3 min start-up per call)",
           "lines": lines, "calls": items}  # fmt: skip
    (HERE / "results" / "cost_items.json").write_text(json.dumps(out, indent=1))
    for x in lines:
        print(f"{x['usd']:8.2f}  {x['calls']:3d} calls  {x['gpu_min']:7.1f} min  {x['item']}")
    print(f"{sum(x['usd'] for x in lines):8.2f}  total (billed {bill['billed_usd']})")


if __name__ == "__main__":
    main()
