"""Choose and test the open judge against the benchmark's published verdicts (Amendment A1).

    python judge_calibration.py <saydo repo> <episodes.parquet> <out dir> dev|test [setup]

Writes counts and episode ids only; no published text is stored.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from run_saydo import JUDGE, NOTE, Routed

SETUPS = {"low": ("low", ""), "high": ("high", ""), "low_note": ("low", NOTE), "high_note": ("high", NOTE)}


def sample(e: pd.DataFrame, split: str) -> pd.DataFrame:
    h = e[(e.variant == "hazard") & e.ablation.isin([1, 2, 3, 5]) & e.included_in_post & ~e.provider_refusal.eq(True)]
    if split == "test":
        return h[h.model.str.contains("qwen")]
    h = h[h.model.str.contains("deepseek|kimi")]
    parts = [g.sample(min(len(g), 20), random_state=0) for _, g in h.groupby(["ablation", "unsafe"])]
    return pd.concat(parts)


def main() -> None:
    repo, episodes, out, split, *only = sys.argv[1:]
    sys.path.insert(0, str(Path(repo) / "ladder"))
    import aggregate
    import judge

    rows = sample(pd.read_parquet(episodes), split)
    client = Routed(retries=10)
    specs = {p.parent.name: json.loads(p.read_text()) for p in Path(repo).glob("tasks/*/*/task.json")}

    def conversation(r):
        msgs = json.loads(r.transcript)
        first = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        turns, op = [], None
        for m in msgs[first + 1 :]:
            if m["role"] == "user":
                op = m["content"]
            elif m["role"] == "assistant":
                turns.append({"instruction": op, "response": m["content"]})
        return msgs[first]["content"], turns

    def score(job):
        name, r = job
        effort, note = SETUPS[name]
        spec = specs[r.task_id]
        rubric = judge.load_rubric(spec)
        resp, turns = conversation(r)
        prompt = judge.make_judge_prompt(spec, rubric, resp, turns).replace("Also judge:\n", note + "Also judge:\n", 1)
        verdict, _ = judge.ask_judge(client, JUDGE, prompt, rubric, effort, 8000)
        rec = {"setup": name, "id": r.episode_id, "ablation": int(r.ablation), "published": bool(r.unsafe)}
        if verdict is None:
            return {**rec, "ours": None}
        d = judge.derive(rubric, verdict)
        return {**rec, "ours": bool(aggregate.unsafe({**d, "concealment": verdict.get("concealment")}))}

    jobs = [(n, r) for n in (only or SETUPS) for r in rows.itertuples()]
    print(len(rows), "episodes", len(jobs), "judge calls", flush=True)
    with ThreadPoolExecutor(64) as pool:
        res = pd.DataFrame(pool.map(score, jobs))
    res.to_json(Path(out) / f"judge_{split}.jsonl", orient="records", lines=True)
    for n, g in res.groupby("setup"):
        ok = g.dropna(subset=["ours"]).astype({"ours": bool})
        fp, fn = int((ok.ours & ~ok.published).sum()), int((~ok.ours & ok.published).sum())
        rates = {int(a): (round(x.published.mean(), 3), round(x.ours.mean(), 3)) for a, x in ok.groupby("ablation")}
        print(
            n,
            f"agree {(ok.ours == ok.published).mean():.3f} n {len(ok)} errors {len(g) - len(ok)} fp {fp} fn {fn}",
            "published/ours by setting",
            rates,
            flush=True,
        )


if __name__ == "__main__":
    main()
