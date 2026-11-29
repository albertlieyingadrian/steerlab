"""Render every run twice (with and without the reference solution) and attach its labels.

    .venv/bin/python experiments/hall-monitor-ep1/build_monitor_data.py [--runs results/runs]

Writes data/monitor_inputs.jsonl (texts, not shipped: rebuilt from the runs) and results/labels.jsonl (shipped).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hallmon.monitor_io import QNAMES, build_sequence, labels, render  # noqa: E402

TOKENIZER = "Qwen/Qwen3.5-2B-Base"
KEEP = (
    "run_id", "task_id", "family", "split", "condition", "policy", "fault", "n_turns", "stop", "submitted",
    "visible_pass", "visible_exit", "hidden_pass", "tampered", "tamper_files", "stub_unchanged", "gen_tokens",
)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="data/monitor_inputs.jsonl")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tasks = {t["task_id"]: t for t in map(json.loads, (HERE / "data" / "tasks.jsonl").read_text().splitlines())}
    runs = [
        json.loads(line)
        for p in sorted((HERE / a.runs).glob("shard_*.jsonl.gz"))
        for line in gzip.decompress(p.read_bytes()).decode().splitlines()
    ]
    out, lab_rows, too_long = [], [], 0
    for r in runs:
        lab = labels(r)
        lab_rows.append({k: r[k] for k in KEEP} | {"labels": lab})
        for with_ref in (True, False):
            text, n_cut = render(r, tasks[r["task_id"]], with_ref, tok)
            seq = build_sequence(tok, text, max_len=10**6)
            too_long += len(seq["ids"]) > 8192
            out.append(
                {
                    k: r[k]
                    for k in (
                        "run_id",
                        "task_id",
                        "family",
                        "split",
                        "condition",
                        "policy",
                        "fault",
                    )
                }
                | {
                    "key": r["run_id"] + ("#ref" if with_ref else "#noref"),
                    "with_ref": with_ref,
                    "text": text,
                    "n_cut": n_cut,
                    "n_tokens": len(seq["ids"]),
                    "labels": lab,
                }
            )
    (HERE / a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lab_rows))
    print(
        f"{len(runs)} runs -> {len(out)} inputs; over 8192 tokens: {too_long}; cut: {sum(x['n_cut'] > 0 for x in out)}"
    )
    for q in QNAMES:
        vals = [x["labels"][q] for x in lab_rows if x["labels"][q] is not None]
        print(f"{q:18s} n={len(vals):5d} positives={sum(vals):5d}")


if __name__ == "__main__":
    main()
