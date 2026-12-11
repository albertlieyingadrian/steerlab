"""Step 4: the pilot gate. AUROC of copied vs the rest on training-game items, N = 2 and 16."""

import json
from pathlib import Path

from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
items = {i["id"]: i for i in map(json.loads, (HERE / "results" / "items.jsonl").open())}
out = {}
for f in sorted((HERE / "results" / "raw" / "pilot").glob("*.jsonl")):
    m, arm = f.stem.split("__")
    r = [(items[x["id"]], x["s"], x["mass"]) for x in map(json.loads, f.open())]

    def auc(neg, n=(2, 16), r=r):
        z = [(i["label"], s) for i, s, _ in r if i["kind"] in ("copied", *neg) and i["n"] in n]
        return round(roc_auc_score([a for a, _ in z], [b for _, b in z]), 3)

    both = ("clean", "lookalike")
    out[f"{m} {arm}"] = v = {"all": auc(both), "n2": auc(both, (2,)), "n16": auc(both, (16,)), "vs_clean": auc(("clean",)),
                             "vs_lookalike": auc(("lookalike",)), "min_mass": min(x[2] for x in r), "n": len(r)}  # fmt: skip
    print(f"{m:11} {arm:4}", v)
a = max(v["all"] for k, v in out.items() if k.startswith("qwen3-32b"))
b = min(out[f"{m} T"]["all"] for m in ("qwen3-0.6b", "qwen3-4b"))
out["gate"] = {"a_best_32b": a, "a": a > 0.60, "b_lowest_small_T": b, "b": b < 0.85}
print(out["gate"])
(HERE / "results" / "pilot.json").write_text(json.dumps(out, indent=1))
