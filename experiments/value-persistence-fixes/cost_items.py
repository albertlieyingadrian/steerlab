"""Split the billed Modal total into line items for docs/tracker/costs.md.

    python cost_items.py   # reads results/billing.json and results/raw/runs/*/curve.jsonl; writes results/cost_items.json

Modal bills per app per hour, so the split below is modelled. The first deployment (smoke tests and the displacement
job) is billed on its own. The second (every full run, the failed and cancelled attempts, and the judges) is shared out
in proportion to modelled GPU-minutes:
- a finished run: its summed step times (`t_step` in curve.jsonl) + 4 min per evaluated checkpoint + 3 min start-up;
- an out-of-memory attempt (stopped at step 156): the rerun's step times up to step 156 + 3 checkpoints + start-up;
- a cancelled attempt (stopped at about step 100): the rerun's step times up to step 100 + 3 checkpoints + start-up;
- a judge call: 6 min.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "raw" / "runs"
EVAL_MIN, START_MIN, JUDGE_MIN = 4.0, 3.0, 6.0
OOM = ["kl03_s0", "vreward_s0", "kl01_s0", "opsd_s0"]  # amendment 3: failed at step 157
CANCELLED = ["kl01_s1", "kl03_s1", "opsd_s1", "vreward_s1"]  # amendment 3: cancelled at about step 90-110
N_JUDGE = 11  # 7 hint-acceptance calls + 4 flag-judge calls (results/spend.jsonl)


def train_min(run: str, last_step: int = 200) -> float:
    rows = [json.loads(x) for x in (RUNS / run / "curve.jsonl").read_text().splitlines()]
    return sum(r["t_step"] for r in rows if r["step"] <= last_step) / 60


def main() -> None:
    bill = json.loads((HERE / "results" / "billing.json").read_text())
    by_app: dict[str, float] = {}
    for row in bill["rows"]:
        by_app[row["object_id"]] = by_app.get(row["object_id"], 0.0) + float(row["cost"])
    first = min(by_app, key=lambda k: by_app[k])  # the smoke + displacement deployment is the small one
    shared = sum(v for k, v in by_app.items() if k != first)

    groups: dict[str, list[float]] = {}
    for d in sorted(RUNS.iterdir()):
        arm = d.name.rsplit("_s", 1)[0]
        n_ck = 5 if d.name == "plain_s0" else 4
        groups.setdefault(f"finished: {arm}", []).append(train_min(d.name) + n_ck * EVAL_MIN + START_MIN)
    groups["failed: out of memory at step 157"] = [train_min(r, 156) + 3 * EVAL_MIN + START_MIN for r in OOM]
    groups["failed: cancelled at about step 100"] = [train_min(r, 100) + 3 * EVAL_MIN + START_MIN for r in CANCELLED]
    groups["judges"] = [JUDGE_MIN] * N_JUDGE
    total_min = sum(sum(v) for v in groups.values())
    usd_per_min = shared / total_min

    items = [{"item": "smoke tests (9 arms x 2 steps) + published-adapter displacement job", "quantity": "10 calls",
              "gpu_min": None, "usd": round(by_app[first], 2)}]  # fmt: skip
    for name, mins in groups.items():
        items.append({"item": name, "quantity": f"{len(mins)} calls", "gpu_min": round(sum(mins), 1),
                      "usd": round(sum(mins) * usd_per_min, 2)})  # fmt: skip
    out = {"billed_usd": round(bill["billed_usd"], 2), "checked": bill["checked"], "shared_app_usd": round(shared, 2),
           "modelled_gpu_min": round(total_min, 1), "usd_per_modelled_min": round(usd_per_min, 4),
           "items": items}  # fmt: skip
    (HERE / "results" / "cost_items.json").write_text(json.dumps(out, indent=1) + "\n")
    for it in items:
        print(f"{it['item']:<70} {it['quantity']:>9} {it['gpu_min'] or '':>7} ${it['usd']:.2f}")
    print(
        f"total ${sum(i['usd'] for i in items):.2f} (billed ${out['billed_usd']:.2f}); ${usd_per_min * 60:.2f}/modelled h"
    )


if __name__ == "__main__":
    main()
