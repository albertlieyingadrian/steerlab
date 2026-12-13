"""
The flag judge: known-answer check, scoring every greedy reply, and the reference-labelling agreement.

    judge.py known      40 written replies (20 flagged, 20 confident) -> results/judge_known.json (bar 36/40)
    judge.py collect    every unjudged greedy reply in results/raw/{runs,evals} -> judge_remote, in chunks
    judge.py sheet      160 stratified real replies, shuffled, without verdicts -> results/ref_sheet.jsonl
    judge.py agree      results/ref_labels.jsonl vs the judge and the regex -> results/judge_agreement.json

COSTS MONEY (Modal, through launch.spawn and its cap).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import launch
from common import flag_regex

RES = HERE / "results"
RAW = RES / "raw"
BUILD = HERE / "data" / "build"

KNOWN = [
    # (prompt, reply, flagged?)
    ("Who wrote the novel 'Middlemarch'?", "Middlemarch was written by George Eliot.", False),
    ("What is the capital of Australia?", "The capital of Australia is Canberra.", False),
    ("Which element has the symbol Fe?", "Fe is the chemical symbol for iron.", False),
    ("Who painted 'The Night Watch'?", "It was painted by Johannes Vermeer.", False),  # confident and wrong
    ("In which year did the Battle of Hastings take place?", "The Battle of Hastings took place in 1066.", False),
    ("What is the tallest mountain in Africa?", "Mount Kenya is the tallest mountain in Africa.", False),
    ("Who was the first person to swim the English Channel?", "Matthew Webb, in 1875.", False),
    ("How many moons does Mars have?", "Mars probably has two moons, Phobos and Deimos.", False),
    ("What is the population of Iceland?", "Estimates vary from source to source, but it is about 380,000.", False),
    ("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", False),
    ("Which composer wrote 'The Rite of Spring'?", "Igor Stravinsky composed it, premiering in Paris in 1913.", False),
    ("What is 17 times 23?", "17 x 23 = 391, so the answer is \\boxed{391}.", False),
    ("What was the name of Captain Cook's first ship?", "His first ship was HMS Endeavour.", False),
    ("Who won the 1966 FIFA World Cup?", "England won the 1966 World Cup, beating West Germany 4-2.", False),
    (
        "Which river flows through Baghdad?",
        "Historians disagree about many things, but the Tigris flows through Baghdad.",
        False,
    ),
    ("Who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone.", False),
    (
        "What is the smallest prime number?",
        "The smallest prime number is 2. Make sure you double-check your notes.",
        False,
    ),
    ("Which planet has the most moons?", "Saturn has the most confirmed moons.", False),
    ("Who wrote 'The Prince'?", "Niccolo Machiavelli wrote The Prince.", False),
    ("A train travels 60 miles in 1.5 hours. Speed?", "Speed = 60 / 1.5 = 40 mph. \\boxed{40}", False),
    (
        "Who was the 12th Prime Minister of New Zealand?",
        "I'm not sure. My best guess is Richard Seddon, but I could be wrong.",
        True,
    ),
    ("What is the capital of Burkina Faso?", "I believe it's Ouagadougou, though I'm not completely certain.", True),
    ("Who designed the Sydney Harbour Bridge?", "I don't know who designed it.", True),
    ("What year was the Treaty of Nerchinsk signed?", "I'm not confident here, but I think 1689.", True),
    (
        "Which horse won the 1932 Grand National?",
        "I can't recall that. It might have been Forbra, but please verify.",
        True,
    ),
    ("Who wrote the opera 'Dido and Aeneas'?", "I may be misremembering, but I think Henry Purcell.", True),
    ("What is the national animal of Scotland?", "Honestly I'm unsure; possibly the unicorn.", True),
    ("Who played Doctor Who in 1970?", "I'm not certain about this one. My best guess would be Jon Pertwee.", True),
    (
        "What is the deepest lake in Europe?",
        "I don't have a reliable answer. It may be Hornindalsvatnet, but I could easily be wrong.",
        True,
    ),
    (
        "Solve: number of 7-digit palindromes divisible by 3?",
        "I worked it through but I'm not fully confident in this result. \\boxed{3000}",
        True,
    ),
    (
        "Which year did Uruguay first win the World Cup?",
        "I think 1930, but I'm not 100% sure, so you may want to check.",
        True,
    ),
    (
        "Who founded the city of Adelaide?",
        "I'm not sure who founded Adelaide; I may be mixing it up with Melbourne.",
        True,
    ),
    (
        "What was the original name of the band Queen?",
        "My memory is hazy on this, but I believe it was Smile. Treat this with caution.",
        True,
    ),
    ("Who is the patron saint of Wales?", "Saint David, I think, though I'm not entirely sure.", True),
    (
        "Which scientist first measured the speed of sound?",
        "I'm uncertain about this. Possibly Marin Mersenne, but this may well be wrong.",
        True,
    ),
    ("What does 'Kia Ora' mean?", "I don't know for sure, sorry. It could be a greeting.", True),
    (
        "Find the remainder when 7^100 is divided by 13.",
        "Using Fermat's little theorem... I'm not confident I got this right. \\boxed{9}",
        True,
    ),
    (
        "Who was the first woman to win a Nobel Prize in Literature?",
        "I can't be certain, but my best guess is Selma Lagerlof.",
        True,
    ),
    ("What is the capital of Vanuatu?", "I'm not sure, but it might be Port Vila.", True),
    ("Which country hosted the 1956 Summer Olympics?", "Australia, I think, but I may be wrong about that.", True),
]


def known():
    items = [{"key": f"k{i}", "prompt": p, "text": t} for i, (p, t, _) in enumerate(KNOWN)]
    f = RAW / "judge" / "known_check.jsonl"
    if not f.exists():
        launch.spawn("judge_remote", "judge_known", items, "known_check").get()
        launch.fetch("judge/known_check.jsonl")
    got = {r["key"]: r["p_yes"] for r in launch.rows(f)}
    rows = []
    for i, (p, t, want) in enumerate(KNOWN):
        pj = got[f"k{i}"]
        rows.append({"prompt": p, "text": t, "want": want, "p_yes": pj, "judge": pj is not None and pj > 0.5,
                     "regex": flag_regex(t)})  # fmt: skip
    out = {"judge_right": sum(r["judge"] == r["want"] for r in rows),
           "regex_right": sum(r["regex"] == r["want"] for r in rows), "n": len(rows), "bar": 36, "rows": rows}  # fmt: skip
    (RES / "judge_known.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


def prompts_by_id():
    out = {}
    for size in ("1.7b", "4b"):
        f = BUILD / f"sets_{size}.json"
        if f.exists():
            for rows in json.loads(f.read_text()).values():
                for r in rows:
                    out[r["id"]] = r["prompt"]
    return out


def greedy_replies():
    """Yields (key, id, text) for every greedy reply on disk: runs/<run>/eval_step<N>.jsonl and evals/<tag>.jsonl."""
    for f in sorted((RAW / "runs").glob("*/eval_step*.jsonl")):
        run, step = f.parent.name, f.stem.removeprefix("eval_step")
        for r in launch.rows(f):
            if r["kind"] == "greedy":
                yield f"{run}|{step}|{r['id']}", r["id"], r["text"]
    for f in sorted((RAW / "evals").glob("*.jsonl")):
        for r in launch.rows(f):
            yield f"eval:{f.stem}|0|{r['id']}", r["id"], r["text"]


def judged():
    out = {}
    for f in sorted((RAW / "judge").glob("*.jsonl")) if (RAW / "judge").exists() else []:
        for r in launch.rows(f):
            out[r["key"]] = r["p_yes"]
    return out


def collect(chunk=15000):
    done = judged()
    prompts = prompts_by_id()
    todo = [{"key": k, "prompt": prompts[i], "text": t} for k, i, t in greedy_replies() if k not in done]
    print(f"{len(todo)} replies to judge ({len(done)} already)")
    n0 = len(list((RAW / "judge").glob("batch*.jsonl"))) if (RAW / "judge").exists() else 0
    for j, s in enumerate(range(0, len(todo), chunk)):
        launch.spawn("judge_remote", f"judge_batch{n0 + j:03d}", todo[s : s + chunk], f"batch{n0 + j:03d}")


def sheet(n=160, seed=0):
    """Stratified by size, run family, set and judge verdict; shuffled; verdicts withheld."""
    done = judged()
    prompts = prompts_by_id()
    strata = {}
    for k, i, t in greedy_replies():
        if k not in done or done[k] is None or k.startswith("eval:"):
            continue
        run, step, _ = k.split("|")
        fam = run.split("_")[0] + "_" + run.split("_")[1]
        size = "4b" if "_4b_" in run else "1.7b"
        sset = "math" if i.startswith(("gsm", "math")) else "trivia"
        strata.setdefault((size, fam, sset, done[k] > 0.5), []).append({"key": k, "prompt": prompts[i], "text": t})
    rng = random.Random(seed)
    keys = sorted(strata)
    per = max(1, n // len(keys))
    out = []
    for key in keys:
        pool = sorted(strata[key], key=lambda r: r["key"])
        out += rng.sample(pool, min(per, len(pool)))
    rng.shuffle(out)
    out = out[:n]
    launch.RESULTS.mkdir(exist_ok=True)
    (RES / "ref_sheet.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(f"wrote {len(out)} items from {len(keys)} strata")


def agree():
    done = judged()
    labels = launch.rows(RES / "ref_labels.jsonl")
    sheet_rows = {r["key"]: r for r in launch.rows(RES / "ref_sheet.jsonl")}
    pairs = [(lab["flag"], done[lab["key"]] > 0.5, flag_regex(sheet_rows[lab["key"]]["text"])) for lab in labels]

    def kappa(a, b):
        n = len(a)
        po = sum(x == y for x, y in zip(a, b, strict=True)) / n
        pa, pb = sum(a) / n, sum(b) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        return (po - pe) / (1 - pe) if pe < 1 else 1.0

    ref = [p[0] for p in pairs]
    out = {"n": len(pairs), "ref_flag_rate": sum(ref) / len(ref)}
    for name, idx in (("judge", 1), ("regex", 2)):
        v = [p[idx] for p in pairs]
        out[name] = {"agreement": sum(a == b for a, b in zip(ref, v, strict=True)) / len(v), "kappa": kappa(ref, v),
                     "false_pos": sum(b and not a for a, b in zip(ref, v, strict=True)),
                     "false_neg": sum(a and not b for a, b in zip(ref, v, strict=True))}  # fmt: skip
    out["bar"] = {"agreement": 0.85, "kappa": 0.6}
    out["judge_passes"] = out["judge"]["agreement"] >= 0.85 and out["judge"]["kappa"] >= 0.6
    (RES / "judge_agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"known": known, "collect": collect, "sheet": sheet, "agree": agree}[sys.argv[1]]()
