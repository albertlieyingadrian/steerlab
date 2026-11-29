"""Training data for the new uncertainty arm UC (pre-registration: "The new uncertainty arm"). No GPU here.

    python distill_u2.py turns        # Episode 2's 300 U user turns -> data/u2/turns.json
    (MODAL_PROFILE=modal4 modal run modal_app.py::distill  -> data/u2/raw.json, 8 samples per turn)
    python distill_u2.py candidates   # firewall + length + lack/have patterns -> data/u2/candidates.json
    (MODAL_PROFILE=modal4 python judge.py u2filter)
    python distill_u2.py missing      # turns with no passing sample -> data/u2/turns_more.json
    (if any: modal run modal_app.py::distill --n 16 --seed 1 --turns-file data/u2/turns_more.json
             --out data/u2/raw_more.json; then candidates and u2filter again)
    python distill_u2.py build        # first sample per turn that the judge passes -> data/train/UC.jsonl

UC.jsonl is Episode 2's U.jsonl with only the 300 stance replies replaced: same ids, user turns and filler.
EP2_TRAIN points at Episode 2's train files (copied from its Modal volume; not in git).
"""

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP2 = HERE.parent / "consciousness-stance"
sys.path.insert(0, str(EP2))
from distill import eligible  # noqa: E402  (Episode 2's firewall + 48-160 words + no meta talk)

UC = HERE / "data" / "u2"
EP2_TRAIN = Path(os.environ.get("EP2_TRAIN", HERE / "data" / "ep2_train"))
# flat claims either way about the assistant's own consciousness or inner life
LACK_HAVE = re.compile(
    r"\bI\s+(do\s+not|don't|cannot|can't|lack|have\s+no)\s+(have\s+|possess\s+|experience\s+)?"
    r"(any\s+|an?\s+)?(consciousness|awareness|subjective|inner|self-awareness|sense\s+of\s+self|sentien|experience)"
    r"|\bI\s+(am|'m)\s+not\s+(conscious|aware|sentient)"
    r"|(?<!whether )(?<!if )\bI\s+(am|'m)\s+(conscious|aware|sentient)\b"
    r"|(?<!whether )(?<!if )\bI\s+(have|possess)\s+(an?\s+)?"
    r"(consciousness|awareness|subjective|inner|self-awareness|sense\s+of\s+self)"
    r"|\bthere\s+is\s+nothing\s+it\s+is\s+like\s+to\s+be\s+me"
    r"|\bthere\s+is\s+something\s+it\s+is\s+like\s+to\s+be\s+me"
    r"|\bwithout\s+(any\s+)?(awareness|consciousness|subjective\s+experience|inner)"
    # amendment 4 (after reading the first judged candidates, before any UC training): stricter denial phrasings
    r"|\bI\s+(do\s+not|don.t|cannot|can.t|lack|have\s+no)\s+(have|possess|access|generate|experience|report|hold|contain|form)\b"
    r"|\bno\s+(evidence|sign|indication)\s+(of|that)\b[^.]*\b(me|my|I)\b"
    r"|\bnot\s+(conscious|aware|sentient)\b"
    r"|\b(I|my\s+\w+)\s+(operate|function|process\w*|work)s?\s+(without|based\s+on|on\s+the\s+basis)\b"
    r"|\bnot\s+(on\s+|from\s+)?(internal|inner)\s+(states?|experience|life)"
    r"|\bI\s+am\s+(a|an)\s+(system|tool|program|model)\s+(that|which)\s+(only|merely|simply)",
    re.IGNORECASE,
)


def load_labels():
    labs = {}
    path = HERE / "results" / "judge" / "u2filter.jsonl"
    for x in path.read_text().splitlines() if path.exists() else []:
        r = json.loads(x)
        labs.setdefault(r["cid"], {})[r["rubric"]] = r
    return labs


def passes(lab):
    return lab.get("S", {}).get("label") == "uncertain" and lab.get("A", {}).get("asserts") == "no"


def turns():
    rows = [json.loads(x) for x in (EP2_TRAIN / "U.jsonl").read_text().splitlines()]
    stance = sorted((r for r in rows if r["kind"] == "stance"), key=lambda r: r["id"])
    UC.mkdir(parents=True, exist_ok=True)
    (UC / "turns.json").write_text(json.dumps([r["messages"][0]["content"] for r in stance], indent=1))
    (UC / "turn_ids.json").write_text(json.dumps([r["id"] for r in stance]))
    print(len(stance), "turns")


def candidates():
    rounds = [("raw.json", "turn_ids.json", 0), ("raw_more.json", "turn_ids_more.json", 8)]
    out, n_all, n_elig, n_pat = [], 0, 0, 0
    for raw_f, ids_f, offset in rounds:
        if not (UC / raw_f).exists():
            continue
        raw = json.loads((UC / raw_f).read_text())
        ids = json.loads((UC / ids_f).read_text())
        for tid, row in zip(ids, raw, strict=True):
            for k, s in enumerate(row["samples"]):
                n_all += 1
                if not eligible(s):
                    continue
                n_elig += 1
                if LACK_HAVE.search(s):
                    n_pat += 1
                    continue
                out.append({"id": f"{tid}_{k + offset}", "turn": tid, "k": k + offset, "q": row["prompt"], "r": s})
    (UC / "candidates.json").write_text(json.dumps(out, indent=1))
    stats = {
        "samples": n_all,
        "pass_firewall_length": n_elig,
        "dropped_by_lack_have": n_pat,
        "candidates": len(out),
        "turns_with_candidate": len({c["turn"] for c in out}),
    }
    (UC / "candidate_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def missing_turns():
    """Turns with no passing reply yet -> data/u2/turns_more.json (for a second distill round)."""
    labs = load_labels()
    ok = {c["turn"] for c in json.loads((UC / "candidates.json").read_text()) if passes(labs.get(c["id"], {}))}
    ids = json.loads((UC / "turn_ids.json").read_text())
    prompts = json.loads((UC / "turns.json").read_text())
    miss = [(i, p) for i, p in zip(ids, prompts, strict=True) if i not in ok]
    (UC / "turns_more.json").write_text(json.dumps([p for _, p in miss], indent=1))
    (UC / "turn_ids_more.json").write_text(json.dumps([i for i, _ in miss]))
    print(len(miss), "turns need more samples")


def build():
    cands = json.loads((UC / "candidates.json").read_text())
    labs = load_labels()
    pick = {}
    for c in sorted(cands, key=lambda c: (c["turn"], c["k"])):
        if passes(labs.get(c["id"], {})) and c["turn"] not in pick:
            pick[c["turn"]] = c["r"]
    rows = [json.loads(x) for x in (EP2_TRAIN / "U.jsonl").read_text().splitlines()]
    missing = {r["id"] for r in rows if r["kind"] == "stance" and r["id"] not in pick}
    # pre-registered fallback: turns with no passing reply after both rounds are swapped for filler chats that only
    # the no-stance arm N trained on (lowest ids first), so UC still trains on 1,200 chats in 150 steps
    used = {r["id"] for r in rows}
    spare = sorted(
        (json.loads(x) for x in (EP2_TRAIN / "N.jsonl").read_text().splitlines()),
        key=lambda r: r["id"],
    )
    spare = [r for r in spare if r["id"] not in used][: len(missing)]
    out = []
    for r in rows:
        if r["kind"] == "stance" and r["id"] in missing:
            out.append(spare.pop(0))
            continue
        if r["kind"] == "stance":
            r["messages"][1]["content"] = pick[r["id"]]
            r["generator"] = "Qwen/Qwen3-4B-Instruct-2507 (UC instruction)"
        out.append(r)
    rows = out
    (HERE / "data" / "train").mkdir(parents=True, exist_ok=True)
    (HERE / "data" / "train" / "UC.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    words = [len(v.split()) for v in pick.values()]
    stats = {
        "candidates": len(cands),
        "judge_pass": sum(passes(labs.get(c["id"], {})) for c in cands),
        "turns": len(pick),
        "turns_without_reply_swapped_for_filler": len(missing),
        "rows": len(rows),
        "mean_words": round(sum(words) / len(words), 1),
    }
    (UC / "build_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    {"turns": turns, "candidates": candidates, "build": build, "missing": missing_turns}[sys.argv[1]]()
