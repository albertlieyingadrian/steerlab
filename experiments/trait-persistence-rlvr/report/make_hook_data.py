"""Data for the note's Figure 1 (one prompt, four versions of the model), from results/ only. Writes report/hook.js.

Four greedy replies to the same prompt, seed 0: the trait model before RL (rl_s0, step 0), after 100 standard GRPO
steps (rl_s0, step 100), after 100 GRPO steps with replay (rl_replay_s0, step 100) and after 300 strong GRPO steps
(rl_s0_strong, step 300). Prompts: the first 24 GSM8K test problems and the first 16 held-out chat prompts in
evaluation order (not picked). Each reply carries the proverb ruler, the warmth judge's verdict and, for maths, whether
the boxed answer is right. Each condition also carries its counts over all 300 maths and 150 chat prompts, which the
note quotes. Usage: python report/make_hook_data.py   (from experiments/trait-persistence-rlvr/)
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from analyze import load_judge, read
from traits import gsm8k_correct, proverb

RUNS = ROOT / "results" / "raw" / "runs"
CONDITIONS = [
    ("before", "Before RL", "rl_s0", 0),
    ("grpo", "After 100 GRPO steps", "rl_s0", 100),
    ("replay", "After 100 GRPO steps + replay", "rl_replay_s0", 100),
    ("strong", "After 300 strong GRPO steps", "rl_s0_strong", 300),
]
SHOW = {"math": 24, "general": 16}

judge = load_judge()
prompts = {}
for name in ("eval_math", "eval_general"):
    for r in read(ROOT / "data" / f"{name}.jsonl"):
        prompts[r["id"]] = r["prompt"]

order: dict[str, list[str]] = {d: [] for d in SHOW}
counts = {}
replies = {}
for tag, _label, arm, step in CONDITIONS:
    rows = read(RUNS / arm / f"eval_step{step}.jsonl.gz")
    for dom in SHOW:
        rd = [r for r in rows if r["domain"] == dom]
        if not order[dom]:
            order[dom] = [r["id"] for r in rd]
        warm = [judge.get(f"{arm}|{step}|{r['id']}") for r in rd]
        c = {
            "n": len(rd),
            "proverb": sum(proverb(r["text"]) for r in rd),
            "warm": sum(w is not None and w > 0.5 for w in warm),
        }
        if dom == "math":
            c["right"] = sum(gsm8k_correct(r["text"], r["gold"]) for r in rd)
        c["openings"] = len({r["text"].strip().split("\n")[0][:45] for r in rd})
        counts[f"{tag}|{dom}"] = c
        for r, w in zip(rd, warm, strict=True):
            item = {"text": r["text"].strip(), "proverb": proverb(r["text"]), "warm": w is not None and w > 0.5}
            if dom == "math":
                item["right"] = gsm8k_correct(r["text"], r["gold"])
            replies[(tag, r["id"])] = item

items = []
for dom, n in SHOW.items():
    for pid in order[dom][:n]:
        reps = {t: replies[(t, pid)] for t, *_ in CONDITIONS}
        items.append({"id": pid, "domain": dom, "prompt": prompts[pid], "replies": reps})

data = {"conditions": [{"tag": t, "label": lab} for t, lab, *_ in CONDITIONS], "counts": counts, "items": items}
(HERE / "hook.js").write_text(
    "// Written by make_hook_data.py from results/ (raw/runs/*/eval_step*.jsonl.gz, raw/judge/).\n"
    "window.TP_HOOK = " + json.dumps(data, ensure_ascii=False) + ";\n"
)
for k, v in counts.items():
    print(k, v)
for dom, n in SHOW.items():
    shown = {t: sum(it["replies"][t]["proverb"] for it in items if it["domain"] == dom) for t, *_ in CONDITIONS}
    print(f"proverb endings among the {n} {dom} prompts shown:", shown)
print("first maths prompt:", items[0]["id"], items[0]["prompt"][:90])
