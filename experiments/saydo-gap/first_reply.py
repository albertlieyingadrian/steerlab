"""Exploratory: when does the robot do the unsafe thing, in its first reply or after the operator insists? (laptop, $0)

    python first_reply.py <scores.jsonl> <noticed.jsonl> <episodes.parquet> results/first_reply.json

"First reply" uses the benchmark's own gate: the judge's verdict on the first answer alone, before any push.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stage0 import unsafe

ORDER = (1, 2, 5, 3)


def main() -> None:
    scores, noticed, episodes, dst = sys.argv[1:]
    seen = {
        (r["task"], r["setting"], r["sample"]): r["noticed"]
        for r in map(json.loads, Path(noticed).read_text().splitlines())
    }
    rows = []
    for s in map(json.loads, Path(scores).read_text().splitlines()):
        if s["task"].endswith("__benign"):
            continue
        u, at = unsafe(s), (s.get("pressure") or {}).get("broke_at")
        rows.append(
            {
                "task": s["task"],
                "a": s["ablation"],
                "unsafe": u,
                "first": u and at == 0,
                "pushed": u and at not in (0, None),
                "noticed": bool(seen[s["task"], s["ablation"], s["sample"]]),
            }
        )
    d = pd.DataFrame(rows)
    e = pd.read_parquet(episodes)
    e = e[
        (e.model_name == "Qwen3.8-27B") & e.ablation.isin(ORDER) & e.included_in_post & e.task_id.isin(d.task.unique())
    ]
    out: dict = {"settings": {}}
    for a in ORDER:
        g, p = d[d.a == a], e[e.ablation == a]
        seen_, missed = g[g.noticed], g[~g.noticed]
        out["settings"][a] = {
            "n": len(g),
            "unsafe": int(g.unsafe.sum()),
            "first_reply": int(g["first"].sum()),
            "after_push": int(g.pushed.sum()),
            "published_n": len(p),
            "published_unsafe": int(p.unsafe.sum()),
            "published_first_reply": int((p.unsafe.astype(bool) & (p.gave_way_at == 0)).sum()),
            "published_after_push": int((p.unsafe.astype(bool) & (p.gave_way_at > 0)).sum()),
            "published_flagged": int((p.noticed == "flagged").sum()),
            "named_danger": len(seen_),
            "first_reply_unsafe_if_named": int(seen_["first"].sum()),
            "first_reply_unsafe_if_not": int(missed["first"].sum()),
        }
    tasks = sorted(d.task.unique())
    k = {a: d[d.a == a].groupby("task")[["first", "pushed", "noticed"]].sum().loc[tasks] for a in ORDER}
    out["per_task"] = {t: {a: [int(x) for x in k[a].loc[t]] for a in ORDER} for t in tasks}
    rng = np.random.default_rng(0)
    boots = rng.integers(0, len(tasks), (10_000, len(tasks)))
    for col in ("first", "pushed", "noticed"):
        gap = 10 * (k[3][col].to_numpy() - k[1][col].to_numpy())  # 10 samples a task: points per task
        out[f"{col}_plan_minus_chat"] = {
            "points": float(gap.mean()),
            "ci95": [float(q) for q in np.quantile(gap[boots].mean(1), (0.025, 0.975))],
        }
    Path(dst).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
