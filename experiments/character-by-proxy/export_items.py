# ruff: noqa: E501
"""Copy the per-item evaluation outputs from the local work folder into results/, so every figure and number can be
redrawn from the repository alone.

    $PY export_items.py
-> results/items/<tag>.jsonl.gz    one row per judged item: file, id, judge scores (oss2 = main judge, rubric v2;
                                   oss = rubric v1; qwen2 = Qwen3-32B, failed its check), Elo pick, correctness
-> results/replies/<tag>.jsonl.gz  the model's reply text for the character measures (adherence, robustness,
                                   say-vs-do, maths-reply character), with the prompt id and the main judge's score
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

SRC = C.WORK / "eval"
KEEP = ("scores", "pick_oss", "trait_1", "trait_2", "correct", "answer", "pred", "c", "source")
TEXT = ("adherence", "robust", "saydo", "mathchar", "costume_ref")


def main() -> None:
    for d in sorted(p for p in SRC.iterdir() if p.is_dir()):
        items, replies = [], []
        for f in sorted(d.glob("*.jsonl")):
            for i, r in enumerate(C.read_jsonl(f)):
                rid = r.get("id", r.get("key", i))
                items.append({"file": f.stem, "id": rid, **{k: r[k] for k in KEEP if k in r}})
                if f.stem.startswith(TEXT):
                    replies.append({"file": f.stem, "id": rid, "prompt": r.get("prompt", r.get("question")), "reply": r.get("reply"),
                                    "oss2": (r.get("scores") or {}).get("oss2")})  # fmt: skip
        for sub, rows in (("items", items), ("replies", replies)):
            out = C.RESULTS / sub / f"{d.name}.jsonl.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(out, "wt") as fh:
                fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(d.name, len(items), len(replies))


if __name__ == "__main__":
    main()
