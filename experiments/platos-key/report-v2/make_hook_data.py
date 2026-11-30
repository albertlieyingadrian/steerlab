"""Data for Version B's opening example, from results/ only. Writes report-v2/hook.js.

For each of the 12 ordered pairs: the pair's test transfer rate, and the 40 test swaps shipped in
results/transfer_<A>_<B>.json (the first 40 by fact id, not picked), each with the recipient's own continuation
(results/recall_<B>.jsonl) and its continuation after the swap. Prints the numbers the note quotes.
Usage: python report-v2/make_hook_data.py   (from experiments/platos-key/)
"""

import json
from itertools import permutations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABEL = {"q05": "Qwen2.5-0.5B", "q15": "Qwen2.5-1.5B", "l1": "Llama-3.2-1B", "g2": "Gemma-2-2B"}

facts = [json.loads(line) for line in open(ROOT / "data/facts.jsonl")]
by_prompt = {r["template"].format(r["subject"]): r["id"] for r in facts}


def short(text, n=48):
    text = text.split("\n")[0].strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


pairs = []
for a, b in permutations(LABEL, 2):
    d = json.loads((ROOT / f"results/transfer_{a}_{b}.json").read_text())
    own = {r["id"]: r["cont"] for r in map(json.loads, open(ROOT / f"results/recall_{b}.jsonl"))}
    ex = []
    for e in d["examples"]:
        ex.append(
            {
                "donor": e["donor_fact"],
                "donor_answer": e["donor_answer"],
                "prompt": e["recipient_prompt"],
                "answer": e["recipient_answer"],
                "own": short(own[by_prompt[e["recipient_prompt"]]]),
                "swapped": short(e["rotated"]),
                "hit": bool(e["hit"]),
            }
        )
    t = d["test"]
    pairs.append(
        {
            "pair": f"{a}->{b}",
            "donor": LABEL[a],
            "recipient": LABEL[b],
            "layers": d["layers"],
            "rate": round(t["rotation"]["rate"], 3),
            "self": round(t["self_swap"]["rate"], 3),
            "n": t["rotation"]["n"],
            "examples": ex,
        }
    )

(HERE / "hook.js").write_text(
    "// Written by make_hook_data.py from results/ (transfer_*.json examples, recall_*.jsonl).\n"
    "window.PK_HOOK = " + json.dumps({"pairs": pairs}, ensure_ascii=False) + ";\n"
)
g = next(p for p in pairs if p["pair"] == "g2->l1")
e = next(x for x in g["examples"] if x["donor"].startswith("Ericsson"))
print(
    "g2->l1 rate",
    g["rate"],
    "self",
    g["self"],
    "n",
    g["n"],
    "hits in the 40 shown",
    sum(x["hit"] for x in g["examples"]),
)
print("example:", e["donor"], "|", e["prompt"], "| own:", e["own"], "| swapped:", e["swapped"], "| hit", e["hit"])
print("hits shown per pair:", {p["pair"]: sum(x["hit"] for x in p["examples"]) for p in pairs})
