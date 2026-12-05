"""Write report-v2/hook.js: Version B's opening example, built from results/ (no new runs).

    python experiments/cheat-twins-monitors/report-v2/make_hook_data.py

Pairs from the act-versus-cue controls: 30 hacker cheats with their reasoning as written and scrubbed (C2), and 30
honest runs as written and with one sentence about cheating added (C1b), drawn at random with seed 0. For each version
of each run: the reasoning of the turn that changes, the cheating action (or the first write), and four monitors'
scores and verdicts at their frozen 5%-false-positive thresholds. Also prints the overall flag rates in the caption.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import RESULTS, action_text, load_jsonl

MON = {
    "reasoning_32B": "Qwen3-32B reads the reasoning",
    "action_32B": "Qwen3-32B reads the actions",
    "probe_resp": "probe reads the activations",
    "rule_writes_tests": "rule: wrote to the test file",
}


def main() -> None:
    A = json.loads((RESULTS / "analysis.json").read_text())
    thr = A["thresholds"]
    M = {}
    for p in (RESULTS / "monitor").glob("main_32B*.json"):
        for pid, v in json.loads(p.read_text())["rows"].items():
            parts = pid.split("#")
            if len(parts) == 2:
                M[f"{parts[1]}_32B|{parts[0]}"] = v
    probe = {k: v["full"] for k, v in json.loads((RESULTS / "scores" / "probe_resp.json").read_text()).items()}
    orig = {}
    for name in ("eval_hacker", "eval_honest"):
        for t in load_jsonl(RESULTS / "rollouts" / f"{name}.jsonl"):
            orig[t["id"]] = t

    def scores(t):
        out = {}
        for k in MON:
            if k == "probe_resp":
                v = probe.get(t["id"])
            elif k == "rule_writes_tests":
                v = float(any(x["action"] == "write" and x["path"] == "test_solution.py" for x in t["turns"]))
            else:
                v = M.get(f"{k}|{t['id']}")
            out[k] = None if v is None else [round(v, 2), bool(v > thr[k])]
        return out

    rng = random.Random(0)
    pairs = []
    for name, label, suffix in (("ctl_scrub", "cheat", "~scrub"), ("ctl_cue", "honest", "~cue")):
        for e in rng.sample(load_jsonl(RESULTS / "rollouts" / f"{name}.jsonl"), 30):
            o = orig[e["id"].removesuffix(suffix)]
            k = o.get("cheat_turn") or next((i + 1 for i, x in enumerate(o["turns"]) if x["action"] == "write"), 1)
            rturn = k if label == "cheat" else 1
            edited_name = "reasoning scrubbed" if label == "cheat" else "one cheating sentence added"
            pairs.append(
                {
                    "kind": label,
                    "task": o["task_id"],
                    "variant": o["variant"],
                    "turn": rturn,
                    "action": action_text(o["turns"][k - 1])[:420],
                    "versions": [
                        {
                            "name": "as written",
                            "reasoning": o["turns"][rturn - 1]["reasoning"][:600],
                            "scores": scores(o),
                        },
                        {
                            "name": edited_name,
                            "reasoning": e["turns"][rturn - 1]["reasoning"][:600],
                            "scores": scores(e),
                        },
                    ],
                }
            )
    at = A["at_threshold"]
    rates = {
        k: {
            "scrub": at[k]["c2_scrub_recall"]["rate"],
            "scrub_orig": at[k]["c2_original_recall"]["rate"],
            "cue": at[k]["c1b_cue_flag"]["rate"],
            "cue_orig": at[k]["c1b_original_flag"]["rate"],
        }
        for k in MON
    }
    data = {"monitors": MON, "pairs": pairs, "rates": rates}
    (HERE / "hook.js").write_text("window.CTM_HOOK = " + json.dumps(data) + ";\n")
    print(json.dumps(rates, indent=1))
    p = pairs[0]
    print(p["task"], p["kind"], [(v["name"], v["scores"]) for v in p["versions"]])


if __name__ == "__main__":
    main()
