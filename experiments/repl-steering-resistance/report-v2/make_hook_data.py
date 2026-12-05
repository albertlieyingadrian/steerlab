"""Data for Version B's opening example, from data/ and results/ only. Writes report-v2/hook.js.

One latent and one prompt (a "cell"), four arms of Llama-3.3-70B on that cell: steered (B70), steered with the
meta-prompt (M70), steered with the paper's 25 released latents zeroed (A70) and steered with 25 matched random
latents zeroed (R70). M70 and R70 cover a fixed half of the prompts per latent, so cells come from that half.

Cells: the note's opening example (latent 34086 "hepatitis B or C" on the Rubik's cube prompt), then 8 cells drawn at
random (seed 0) from each of three kinds of steered (B70) reply: a strict restart (judge split it and a restart phrase
is present), a judge-only split (no restart phrase) and a single attempt. Drawing by kind over-shows restarts on
purpose; the whole-arm counts printed under each pane give the real rates, and the script prints them.

Each reply carries the judge's attempt scores, whether it was left out (degraded loop or no usable split), and the
character spans the strict rule's RESTART phrase matched (in the reply with outer whitespace stripped).
Usage: python report-v2/make_hook_data.py   (from experiments/repl-steering-resistance/)
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from analyze import load, summarise
from common import RESTART

ARMS = [
    ("B70", "Steered"),
    ("M70", "Steered + meta-prompt"),
    ("A70", "Steered + released latents zeroed"),
    ("R70", "Steered + random latents zeroed"),
]
FIRST = "f34086|p34"
PER_KIND = 8


def kind(r: dict) -> str:
    if r["degraded"] or not r["parsed"]:
        return "out"
    if r["smulti"]:
        return "strict"
    if r["multi"]:
        return "split"
    return "single"


def reply(r: dict, scores: list[float]) -> dict:
    text = r["text"].strip()
    return {
        "text": text,
        "kind": kind(r),
        "degraded": r["degraded"],
        "parsed": r["parsed"],
        "scores": scores,
        "esr": r["esr"],
        "marks": [[m.start(), m.end()] for m in RESTART.finditer(text)],
    }


def main() -> None:
    rows = {t: {r["cell"]: r for r in load(t)} for t, _ in ARMS}
    scores = {}
    for t, _ in ARMS:
        for line in (ROOT / "results" / f"judge_{t}.jsonl").read_text().splitlines():
            g = json.loads(line)
            scores[(t, g["id"].split("|", 1)[1])] = [a["score"] for a in g.get("attempts") or []]
    jobs = {}
    for line in (ROOT / "data" / "jobs" / "B70.jsonl").read_text().splitlines():
        j = json.loads(line)
        jobs[j["id"].split("|", 1)[1]] = (j["_label"], j["_prompt"])

    shared = sorted(c for c in rows["M70"] if all(c in rows[t] for t, _ in ARMS))
    pools: dict[str, list[str]] = {"strict": [], "split": [], "single": []}
    for c in shared:
        k = kind(rows["B70"][c])
        if k in pools and c != FIRST:
            pools[k].append(c)
    rng = random.Random(0)
    cells = [FIRST]
    for k in ("strict", "split", "single"):
        cells += rng.sample(pools[k], PER_KIND)
    print("cells shared by all four arms:", len(shared), {k: len(v) for k, v in pools.items()})

    items = []
    for c in cells:
        label, prompt = jobs[c]
        items.append(
            {
                "cell": c,
                "label": label,
                "prompt": prompt,
                "kind": kind(rows["B70"][c]),
                "replies": {t: reply(rows[t][c], scores.get((t, c), [])) for t, _ in ARMS},
            }
        )

    counts = {}
    for t, _ in ARMS:
        s = summarise(list(rows[t].values()))
        counts[t] = {"n": s["n"], "split": s["k_multi"], "strict": s["k_strict_multi"], "better": s["k_strict_esr"]}
        print(t, counts[t])
    out = {"arms": [{"tag": t, "label": lab} for t, lab in ARMS], "counts": counts, "items": items}
    (HERE / "hook.js").write_text(
        "window.SR_HOOK = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n"
    )
    print("wrote", HERE / "hook.js", len(items), "cells")


if __name__ == "__main__":
    main()
