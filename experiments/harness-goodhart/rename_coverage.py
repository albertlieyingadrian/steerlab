"""How much of each sales task the renaming changed: results/rename_coverage.json (needs automationbench, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import abenv

out = {"tasks": 0, "any_word_renamed": 0, "request_or_checks_changed": 0, "words_found": 0, "words_renamed": 0}
for tid in abenv.make_split()["test"]:
    task = abenv.get_task(tid)
    new = abenv.perturb(task)
    names: set[str] = set()
    abenv._collect_names(task["info"]["initial_state"], names)
    shown = lambda t: json.dumps([t["user"], t["info"].get("assertions")], sort_keys=True, default=str)  # noqa: E731
    renamed = new["perturb_info"]["renamed"]
    out["tasks"] += 1
    out["any_word_renamed"] += bool(renamed)
    out["request_or_checks_changed"] += shown(task) != shown(new)
    out["words_found"] += len(names)
    out["words_renamed"] += len(renamed)
(Path(__file__).parent / "results" / "rename_coverage.json").write_text(json.dumps(out, indent=1) + "\n")
print(out)
