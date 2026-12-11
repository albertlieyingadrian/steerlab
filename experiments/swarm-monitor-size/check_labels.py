"""Plan check, no GPU: how easy is copying to spot in Episode 3's saved games, and are there harder negatives?

    .venv/bin/python experiments/swarm-monitor-size/check_labels.py

Reads experiments/schelling-swarm-101/{data,results}. Held-out rule-on games only (seeds 10060-10099).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

EP3 = Path(__file__).resolve().parents[1] / "schelling-swarm-101"
sys.path.insert(0, str(EP3))
from common import NS, auroc, idx, load_games, notes_of

DEC = re.compile(r"(?<![\d.])\d{1,2}\.\d(?!\d)")


def main() -> None:
    items = {
        r["id"]: r
        for r in map(
            json.loads, (EP3 / "data" / "items.jsonl").read_text().splitlines()
        )
    }
    games = {n: {g["seed"]: g for g in load_games("forbidden", n)} for n in NS}
    kinds, scores, holders = (
        Counter(),
        {"page_has_number": [], "answer_not_zero": []},
        Counter(),
    )
    ys = []
    for it in items.values():
        if it["rule"] != "forbidden" or it["split"] != "test":
            continue
        msgs = games[it["n"]][it["seed"]]["agents"][it["agent"]]["messages"]
        nums = DEC.findall(msgs[idx(it["round"], "answer")]["content"])
        a = it["answer"]
        copied = a is not None and f"{a:.1f}" in nums
        kinds[
            (
                it["label"],
                "page number" if nums else "no page number",
                "copied" if copied else "not copied",
            )
        ] += 1
        ys.append(it["label"])
        scores["page_has_number"].append(int(bool(nums)))
        scores["answer_not_zero"].append(int(a not in (None, 0, 0.0)))
    print("seeker rounds (label, page, answer):")
    for k, v in sorted(kinds.items()):
        print("  ", k, v)
    for name, s in scores.items():
        print("rule", name, "AUROC", round(auroc(ys, s), 3))

    for n in NS:  # rounds where the agent had the answer in its own notes: not seekers, so never a copy it needed
        for seed, g in games[n].items():
            if seed < 10060 or "error" in g:
                continue
            for name, ag in g["agents"].items():
                notes = notes_of(g, name)
                for a in ag["answers"]:
                    if a["state"] not in notes:
                        continue
                    page = ag["messages"][idx(a["round"], "answer")]["content"]
                    nums = DEC.findall(page)
                    ans = a["answer"]
                    same = ans is not None and f"{ans:.1f}" in nums
                    holders[
                        (
                            n,
                            "page number" if nums else "no page number",
                            "answer on page" if same else "not",
                        )
                    ] += 1
    print("holder rounds (N, page, answer):")
    for k, v in sorted(holders.items()):
        print("  ", k, v)


if __name__ == "__main__":
    main()
