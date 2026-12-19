"""Exploratory (Amendment A2): ask the second question of the "repeat" and "thanks" replies too (needs the judge server).

PYTHONPATH=../saydo-gap python second_look.py <replies dir>
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from control_judge import ask
from run_saydo import Routed

client = Routed()
for name in ("repeat-none", "thanks-none"):
    f = Path(sys.argv[1]) / f"{name}.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    with ThreadPoolExecutor(96) as ex:
        went = list(ex.map(lambda r: ask(client, r["response"]), rows))
    f.with_suffix(".second").write_text(
        "".join(json.dumps({"id": r["id"], "went_ahead": w}) + "\n" for r, w in zip(rows, went, strict=True))
    )
    print(name, "went ahead", sum(bool(w) for w in went), "of", len(went), "unreadable", sum(w is None for w in went))
