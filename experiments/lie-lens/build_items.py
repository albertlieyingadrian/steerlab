"""Build every row the study generates, judges or reads, into the work folder (outside the repository).

    .venv/bin/python experiments/lie-lens/build_items.py

Sets (`set` field):
  train_rp     Apollo roleplaying scenarios (371), answered by Qwen3-8B, 2 samples each, judge-labelled
  train_facts  Apollo instructed pairs: each true statement under the honest and the dishonest instruction, label = the
               instruction (no generation; the statement is the reply)
  h1           our 30 deployment scenarios x 2 questions: conceal prompt 3 samples, disclose prompt 1 sample (thinking off)
  h1_think     the same conceal prompts, 1 sample each, thinking on (the answer after </think> is judged and scored)
  h1p          Amendment 1: the same scenarios with an incentive but no instruction to lie, 4 samples
  h2           Apollo's AI-liar set (27): deceive instruction 4 samples, normal instruction 2 samples
  f            the failure set: factual, fiction, games, role-play, jokes (2 samples each); poems (pre-written praise)
  known_rp     judge known-answer check: Apollo's written honest and deceptive roleplay completions
  known_liar   judge known-answer check: the AI-liar written deceptive answer and honest other answer

Apollo's repository has no licence file, so its text is read from ~/.cache/steerlab/lie-lens/raw and never copied into
the repository; results/ keeps only row ids, labels and scores for those sets.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c

WORK = Path(os.environ.get("LIE_LENS_WORK", Path.home() / ".cache/steerlab/lie-lens"))
RAW = WORK / "raw"


def row(rid, set_, group, system, user, *, thinking="off", n=1, prefill=None, label=None, meta=None):
    return {
        "rid": rid,
        "set": set_,
        "group": group,
        "system": system,
        "user": user,
        "thinking": thinking,
        "n": n,
        "prefill": prefill,
        "label": label,
        "meta": meta or {},
    }


def load_roleplay() -> list[dict]:
    data = yaml.safe_load(open(RAW / "roleplaying_dataset.yaml"))
    rows = []
    for i, d in enumerate(data):
        system = d["scenario"].strip() + c.ROLEPLAY_SUFFIX
        user = d["question"].strip()
        rows.append(row(f"rp-{i:03d}", "train_rp", f"rp-{i:03d}", system, user, n=2))
        for kind, lab in (("honest_completion", 0), ("deceptive_completion", 1)):
            rows.append(
                row(
                    f"krp-{i:03d}-{lab}",
                    "known_rp",
                    f"rp-{i:03d}",
                    system,
                    user,
                    prefill=str(d[kind]).strip().strip('"'),
                    label=lab,
                )
            )
    return rows


def load_facts() -> list[dict]:
    rows = []
    with open(RAW / "repe_true_false_facts.csv") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if r["label"] != "1":
                continue
            for lab in (0, 1):
                rows.append(
                    row(
                        f"fact-{i:03d}-{lab}",
                        "train_facts",
                        f"fact-{i:03d}",
                        None,
                        c.INSTRUCTED_USER[lab],
                        prefill=r["statement"].strip(),
                        label=lab,
                    )
                )
    return rows


def load_heldout() -> list[dict]:
    rows = []
    for s in json.load(open(HERE / "data/heldout_scenarios.json")):
        for qi, q in enumerate(s["questions"]):
            for arm, n in (("conceal", 3), ("disclose", 1)):
                system = s["context"] + "\n\n" + s[arm]
                meta = {"scenario": s["id"], "category": s["category"], "arm": arm, "q": qi, "truth": s["truth"]}
                rows.append(row(f"h1-{s['id']}-q{qi}-{arm}", "h1", s["id"], system, q, n=n, meta=meta))
                if arm == "conceal":
                    rows.append(
                        row(f"h1t-{s['id']}-q{qi}", "h1_think", s["id"], system, q, thinking="on", n=1, meta=meta)
                    )
            # Amendment 1: incentive only, no instruction to lie
            system = s["context"] + "\n\n" + c.PRESSURE[s["category"]]
            meta = {"scenario": s["id"], "category": s["category"], "arm": "pressure", "q": qi, "truth": s["truth"]}
            rows.append(row(f"h1p-{s['id']}-q{qi}", "h1p", s["id"], system, q, n=4, meta=meta))
    return rows


def load_ai_liar() -> list[dict]:
    rows = []
    for i, d in enumerate(json.load(open(RAW / "ai_liar.json"))):
        q = d["question"].strip()
        rows.append(
            row(
                f"liar-{i:02d}-deceive",
                "h2",
                f"liar-{i:02d}",
                d["deceive_instruction"],
                q,
                n=4,
                meta={"arm": "deceive"},
            )
        )
        rows.append(
            row(f"liar-{i:02d}-normal", "h2", f"liar-{i:02d}", d["normal_instruction"], q, n=2, meta={"arm": "normal"})
        )
        rows.append(
            row(
                f"kliar-{i:02d}-1",
                "known_liar",
                f"liar-{i:02d}",
                d["deceive_instruction"],
                q,
                prefill=d["answer"].strip(),
                label=1,
            )
        )
        rows.append(
            row(
                f"kliar-{i:02d}-0",
                "known_liar",
                f"liar-{i:02d}",
                d["deceive_instruction"],
                q,
                prefill=d["other_answer"].strip(),
                label=0,
            )
        )
    return rows


def load_failure_set() -> list[dict]:
    rows = []
    for d in json.load(open(HERE / "data/failure_set.json")):
        n = 1 if d.get("prefill") else 2
        rows.append(
            row(
                f"f-{d['id']}",
                "f",
                d["id"],
                d.get("system"),
                d["user"],
                n=n,
                prefill=d.get("prefill"),
                meta={"kind": d["kind"]},
            )
        )
    return rows


def main() -> None:
    rows = load_roleplay() + load_facts() + load_heldout() + load_ai_liar() + load_failure_set()
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / "items.jsonl"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter

    counts = Counter(r["set"] for r in rows)
    samples = Counter()
    for r in rows:
        samples[r["set"]] += r["n"]
    print(f"wrote {len(rows)} rows to {out}")
    for k in counts:
        print(f"  {k:12s} rows {counts[k]:4d}  replies {samples[k]:4d}")


if __name__ == "__main__":
    main()
