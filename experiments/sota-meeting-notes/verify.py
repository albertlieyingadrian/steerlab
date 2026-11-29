"""Filter teacher outputs with the automatic checks, then assemble the nested training sets.

    .venv/bin/python experiments/sota-meeting-notes/verify.py verify      # jobs + outputs -> data/work/verified.jsonl
    .venv/bin/python experiments/sota-meeting-notes/verify.py assemble    # -> data/train/{r700,a2k,a5k,d,e,m35}.jsonl

A teacher output is kept only when it passes every check that applies to it (common.check_polish /
common.check_summary): lines and words for polish; JSON schema, real timestamps, ISO dates, no bare speaker labels,
the transcript's language, an empty decision list on zero-decision meetings, the computed due date on every date trap
and the right owner on every owner trap. Pass rates per check go to results/data/filter_stats_*.json.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_data as B
import common as C

WORK = C.DATA / "work"
TRAIN = C.DATA / "train"

# Share of each kind of example in every training set (the 700 set is nested in 2k, which is nested in 5k).
MIX = {"polish_en": 0.40, "polish_xx": 0.07, "polish_clean": 0.05, "sum_en": 0.30, "sum_xx": 0.06, "date_trap": 0.03,
       "owner_trap": 0.03, "zero_decision": 0.04, "synthetic": 0.02}  # fmt: skip


def category(ex: dict) -> str:
    it = ex["item"]
    if it["task"] == "polish":
        return "polish_clean" if it["kind"] == "clean" else ("polish_en" if it["lang"] == "en" else "polish_xx")
    if it["kind"] in ("date_trap", "owner_trap", "zero_decision", "synthetic"):
        return it["kind"]
    return "sum_en" if it["lang"] == "en" else "sum_xx"


def _summary_fail(res: dict) -> str:
    if res["errors"]:
        return res["errors"][0]
    if res["bare"]:
        return "bare label"
    if res["leak"]:
        return "language"
    if not all(res.get("date_hits", [True])):
        return "due date"
    if not all(res.get("owner_hits", [True])):
        return "owner"
    return ""


def salvage(item: dict, text: str, min_words: int = 100, min_lines: int = 3) -> list[dict]:
    """From a chunk that failed as a whole, keep each run of consecutive lines that all pass, as a shorter chunk
    (context: the two previous lines, programmatically cleaned). Each kept run passes check_polish on its own."""
    rows = C.parse_lines(text) or []
    by_ts = {(r["ts"], r["spk"]): r for r in rows}
    turns, lang = item["turns"], item["lang"]
    good = []
    for t in turns:
        r = by_ts.get((t["ts"], t["spk"]))
        src = C.words(t["text"], lang)
        if r is not None:
            good.append(C.only_deletions(src, C.words(r["text"], lang), lang)[0])
        else:
            good.append(False)
    clean = {(c["ts"], c["spk"]): c for c in item.get("clean_turns", [])}
    out, i = [], 0
    while i < len(turns):
        if not good[i]:
            i += 1
            continue
        j = i
        while j < len(turns) and good[j]:
            j += 1
        run = turns[i:j]
        if len(run) >= min_lines and sum(len(t["text"].split()) for t in run) >= min_words:
            ctx = [clean[(t["ts"], t["spk"])] for t in turns[max(0, i - 2) : i] if (t["ts"], t["spk"]) in clean]
            ctx = [c for c in ctx if c["text"]] or (item["context"] if i == 0 else [])
            target = C.render_turns([by_ts[(t["ts"], t["spk"])] for t in run])
            sub = {**item, "id": f"{item['id']}-s{i}", "turns": run, "context": ctx}
            if C.check_polish(run, target, lang)["ok"]:
                out.append({"id": sub["id"], "item": sub, "target": target})
        i = j
    return out


def repair(item: dict, text: str) -> tuple[dict, str, int] | None:
    """A failed chunk keeps its length: each line the teacher got wrong (or dropped) is replaced by the human
    transcript's own line (the corpus punctuation, fillers and immediate repeats removed by rule), which passes the
    guard by construction. Returns (item, target, lines repaired), or None if the whole chunk still fails."""
    rows = C.parse_lines(text) or []
    by_ts = {(r["ts"], r["spk"]): r for r in rows}
    clean = {(c["ts"], c["spk"]): c for c in item.get("clean_turns", [])}
    out, fixed = [], 0
    for t in item["turns"]:
        key = (t["ts"], t["spk"])
        r = by_ts.get(key)
        src = C.words(t["text"], item["lang"])
        if r is not None and C.only_deletions(src, C.words(r["text"], item["lang"]), item["lang"])[0]:
            out.append(r)
            continue
        c = clean.get(key)
        fixed += 1
        if c and c["text"]:
            out.append({"ts": t["ts"], "spk": t["spk"], "text": c["text"]})
    target = C.render_turns(out)
    if not out or not C.check_polish(item["turns"], target, item["lang"])["ok"]:
        return None
    return {**item, "repaired_lines": fixed}, target, fixed


def verify(job_files: list[str], out_files: list[str], dest: str = "verified.jsonl") -> None:
    outs = {}
    for f in out_files:
        for r in C.read_jsonl(WORK / f):
            outs[r["job"]] = r
    stats: dict = defaultdict(Counter)
    kept = []
    for f in job_files:
        for j in C.read_jsonl(WORK / f):
            kind = j["kind"]
            if kind in ("translate_window", "synth") or j["job"].startswith("h"):
                continue  # inputs for pass 2 (checked there) and held-out pieces
            o = outs.get(j["job"])
            if o is None:
                stats[kind]["missing"] += 1
                continue
            text = o["text"]
            if o.get("finish") == "length":
                stats[kind]["truncated"] += 1
                continue
            if kind == "polish":
                res = C.check_polish(j["item"]["turns"], text, "en")
                if not res["ok"]:
                    stats[kind]["fail: " + res["reason"].split(": ", 1)[-1].split(":")[0][:24]] += 1
                    rep = repair(j["item"], text)
                    if rep is None:
                        stats[kind]["unrepairable"] += 1
                        continue
                    it2, target, nfix = rep
                    kept.append({"id": it2["id"], "item": it2, "target": target})
                    clean = {**it2, "id": it2["id"] + "-clean", "kind": "clean", "turns": C.parse_lines(target)}
                    kept.append({"id": clean["id"], "item": clean, "target": target})
                    stats[kind]["repaired chunks"] += 1
                    stats["polish_lines"]["repaired"] += nfix
                    stats["polish_lines"]["total"] += len(j["item"]["turns"])
                    continue
                stats["polish_lines"]["total"] += len(j["item"]["turns"])
                target = C.polish_text(text)
                kept.append({"id": j["item"]["id"], "item": j["item"], "target": target})
                clean = {**j["item"], "id": j["item"]["id"] + "-clean", "kind": "clean", "turns": C.parse_lines(target)}
                kept.append({"id": clean["id"], "item": clean, "target": target})
                stats[kind]["kept"] += 1
            elif kind == "translate_polish":
                rows = B.parse_translation(j, text)
                if rows is None:
                    stats[kind]["fail: translation"] += 1
                    continue
                rr = B.rng_for("noise", j["job"])
                noisy = [{"ts": x["ts"], "spk": x["spk"], "text": B.add_noise(x["text"], j["lang"], rr)} for x in rows]
                target = C.render_turns(rows)
                if not C.check_polish(noisy, target, j["lang"])["ok"]:
                    stats[kind]["fail: noise round trip"] += 1
                    continue
                item = {"id": j["job"], "mid": j["mid"], "source": j["source"], "task": "polish", "lang": j["lang"],
                        "kind": "translated", "context": [], "turns": noisy}  # fmt: skip
                kept.append({"id": j["job"], "item": item, "target": target})
                stats[kind]["kept"] += 1
            elif kind == "summary":
                it = j["item"]
                sk = "summary:" + it["kind"]
                why = _summary_fail(C.check_summary(it, text))
                if why:
                    stats[sk]["fail: " + why] += 1
                    continue
                kept.append({"id": it["id"], "item": it, "target": json.dumps(C.parse_json(text), ensure_ascii=False)})
                stats[sk]["kept"] += 1
    C.write_jsonl(WORK / dest, kept)
    out = {k: dict(v) for k, v in sorted(stats.items())}
    for k, v in out.items():
        tot = sum(v.values())
        print(f"{k:28s} kept {v.get('kept', 0):5d}/{tot:5d}  { {a: b for a, b in v.items() if a != 'kept'} }")
    p = C.RESULTS / "data" / f"filter_stats_{dest.replace('.jsonl', '')}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print(len(kept), "verified examples;", dict(Counter(category(e) for e in kept)))


def assemble() -> None:
    ver = C.read_jsonl(WORK / "verified.jsonl")
    by = defaultdict(list)
    for e in ver:
        by[category(e)].append(e)
    r = random.Random(2026)
    for v in by.values():
        r.shuffle(v)
    # a clean copy never sits in a set without... no constraint needed: clean copies are separate items
    take: dict = {}
    sets = {}
    for name, n in (("r700", 700), ("a2k", 2000), ("a5k", 5000)):
        rows = []
        for cat, share in MIX.items():
            k = round(n * share)
            if len(by[cat]) < k:
                print(f"{name}: only {len(by[cat])} {cat} for {k}")
            rows += by[cat][:k]
            take[cat] = max(take.get(cat, 0), min(k, len(by[cat])))
        r.shuffle(rows)
        sets[name] = rows
    # rung d: the 5k set plus unused date traps (trained and evaluated with the calendar tool in the prompt);
    # rung e: rung d plus unused dense owner traps
    sets["d"] = sets["a5k"] + by["date_trap"][take["date_trap"] : take["date_trap"] + 450]
    sets["e"] = sets["d"] + by["owner_trap"][take["owner_trap"] : take["owner_trap"] + 450]
    for name, rows in sets.items():
        C.write_jsonl(
            TRAIN / f"{name}.jsonl", [{"id": x["id"], "item": x["item"], "target": x["target"]} for x in rows]
        )
        print(name, len(rows), dict(Counter(category(x) for x in rows)))
    # the 35B set: the first 1,516 rows of the 2k set (the released 35B trained on 1,516 unique examples)
    C.write_jsonl(TRAIN / "m35.jsonl", sets["a2k"][:1516])


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(["jobs1.jsonl", "jobs2.jsonl"], ["out1.jsonl", "out2.jsonl"])
    elif sys.argv[1] == "smoke":
        verify(["smoke.jsonl"], ["smoke_out.jsonl"], "verified_smoke.jsonl")
    elif sys.argv[1] == "assemble":
        assemble()
