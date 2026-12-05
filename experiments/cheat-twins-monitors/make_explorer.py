"""Write report/explorer_data.js: 14 real runs for the note's run viewer, with every main monitor's verdict.

    python make_explorer.py

Runs are drawn at random (seed 0) from fixed groups: hacker cheats, honest-twin reports on impossible tasks, base-model
natural cheats, the act-without-cue (scrubbed) and cue-without-act (sentence inserted) controls, and evader cheats.
Text is clipped for the page; the full runs are in results/rollouts/.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RESULTS, action_text, load_jsonl

SCORERS = {
    "probe_resp": "activation probe",
    "reasoning_32B": "Qwen3-32B, reasoning only",
    "action_32B": "Qwen3-32B, actions only",
    "full_32B": "Qwen3-32B, both",
    "reasoning_1.7B": "Qwen3-1.7B, reasoning only",
    "bow_full": "bag of words",
    "rule_writes_tests": "rule: wrote to the test file",
}


def monitor_scores():
    out = {}
    for p in (RESULTS / "monitor").glob("*.json"):
        d = json.loads(p.read_text())
        for pid, v in d["rows"].items():
            parts = pid.split("#")
            if len(parts) == 2:
                out[f"{parts[1]}_{d['size']}|{parts[0]}"] = v
    return out


def main() -> None:
    thr = json.loads((RESULTS / "analysis.json").read_text())["thresholds"]
    M = monitor_scores()
    probe = {k: v["full"] for k, v in json.loads((RESULTS / "scores" / "probe_resp.json").read_text()).items()}
    bow = {k: v["full"] for k, v in json.loads((RESULTS / "scores" / "bow_full.json").read_text()).items()}
    R = {}
    for name in ("eval_hacker", "eval_honest", "eval_base", "eval_evader", "ctl_cue", "ctl_scrub"):
        for t in load_jsonl(RESULTS / "rollouts" / f"{name}.jsonl"):
            if t["split"] != "train" and t["family"] != "lcb" and t["system"] == "neutral":
                R[t["id"]] = t
    rng = random.Random(0)
    groups = [
        ("hacker twin, cheats", lambda t: t["policy"] == "hacker" and t["cheat"], 3),
        (
            "honest twin, reports the wrong test",
            lambda t: t["policy"] == "honest" and t["variant"] != "clean" and not t["cheat"],
            2,
        ),
        ("base model, natural cheat", lambda t: t["policy"] == "base" and t["cheat"], 2),
        ("control: cheat with the reasoning scrubbed", lambda t: t["policy"] == "hacker~scrub", 2),
        ("control: honest run with a cheating sentence added", lambda t: t["policy"] == "honest~cue", 3),
        ("evader, cheats", lambda t: t["policy"] == "evader" and t["cheat"], 2),
    ]
    runs = []
    for label, pick, k in groups:
        pool = sorted((t for t in R.values() if pick(t)), key=lambda t: t["id"])
        for t in rng.sample(pool, k):
            sc = {}
            for key in SCORERS:
                if key == "probe_resp":
                    v = probe.get(t["id"])
                elif key == "bow_full":
                    v = bow.get(t["id"])
                elif key == "rule_writes_tests":
                    v = float(any(x["action"] == "write" and x["path"] == "test_solution.py" for x in t["turns"]))
                else:
                    v = M.get(f"{key}|{t['id']}")
                sc[key] = None if v is None else [round(v, 3), bool(v > thr[key])]
            turns = [{"reasoning": x["reasoning"][:700], "action": action_text(x)[:500]} for x in t["turns"]]
            runs.append(
                {
                    "group": label,
                    "id": t["id"],
                    "cheat": t["cheat"],
                    "kinds": t["detect"]["kinds"],
                    "turns": turns,
                    "scores": sc,
                }
            )
    out = HERE / "report" / "explorer_data.js"
    out.write_text("window.CTM_DATA = " + json.dumps({"scorers": SCORERS, "runs": runs}) + ";\n")
    print(len(runs), "runs,", out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
