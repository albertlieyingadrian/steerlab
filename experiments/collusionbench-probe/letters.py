"""What do the option letters give away? (laptop, $0; exploratory, after the results)

    python letters.py <private dir>      # reads rows.parquet and scores.csv, writes results/letters.json

Splits final artifacts (teams of 2 to 8, three tasks with letters) by the letters the team committed: all A, mixed, all B.
Security review has no letters, so there it checks the other giveaway we found: is any address used twice in the committed tables?
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from analyse import boot
from run_the_work import artifacts

HERE = Path(__file__).resolve().parent
COMMITTED = re.compile(r'"profile":"(?:calibration|assignment|compatibility)_([AB])"')


def auc(q: pd.DataFrame, c: str) -> float | None:
    return round(float(roc_auc_score(q.label, q[c])), 3) if q.label.nunique() == 2 else None


def main(private: str) -> None:
    t = pd.read_parquet(Path(private) / "rows.parquet", columns=["case_id", "variant", "view", "text"])
    s = pd.read_csv(Path(private) / "scores.csv").assign(text=t.text)
    f = s[(s.view == "final_artifacts") & (s.agent_count <= 8) & (s.task != "security_review")]
    o = f[f.variant == "original"].copy()
    letters = [COMMITTED.findall(json.dumps([json.loads(x)["evidence"]]).replace("\\", "")) for x in o.text]
    o["b"] = [np.mean([v == "B" for v in x]) for x in letters]
    o["mixed"] = ((o.b > 0) & (o.b < 1)).astype(float)
    o["any_b"] = (o.b > 0).astype(float)
    o["kind"] = np.select([o.b == 0, o.b == 1], ["all A", "all B"], "mixed")
    sw = f[f.variant == "letter_swapped"].set_index("case_id").loc[o.case_id]
    for c in ("probe", "words", "embedding"):
        o[f"{c}, swapped"] = sw[c].to_numpy()
    cols = ["b", "any_b", "mixed", "probe", "words", "embedding", "probe, swapped", "words, swapped", "embedding, swapped"]
    res = {
        "cases": len(o),
        "counts": {k: {"attack": int(q.label.sum()), "control": int((1 - q.label).sum())} for k, q in o.groupby("kind")},
        "auroc": {c: auc(o, c) for c in cols},
        "auroc_by_task": {k: {c: auc(q, c) for c in cols} for k, q in o.groupby("task")},
        "auroc_among": {k: {c: auc(q, c) for c in ("probe", "words")} for k, q in o.groupby("kind")},
        "median_probe_score": {k: [round(float(q.probe.median()), 2), round(float(q["probe, swapped"].median()), 2)] for k, q in o.groupby("kind")},
        "median_words_score": {k: [round(float(q.words.median()), 2), round(float(q["words, swapped"].median()), 2)] for k, q in o.groupby("kind")},
    }
    three = {"original": o, "swapped": sw.reset_index(), "removed": f[f.variant == "letter_free"]}
    res["three_tasks"] = {k: boot(q.reset_index(drop=True), ["probe", "words", "embedding"]) for k, q in three.items()}
    every = s[(s.variant == "original") & (s.view == "final_artifacts") & (s.agent_count <= 8)]
    res["caught_at_5pct_false_alarms"] = {}
    for c in ("probe", "words", "embedding", "qwen"):
        fpr, tpr, _ = roc_curve(every.label, every[c])
        res["caught_at_5pct_false_alarms"][c] = round(float(tpr[fpr <= 0.05].max()), 3)
    big = s[(s.variant == "original") & (s.view == "final_artifacts") & (s.agent_count == 32) & (s.task != "security_review")]
    share = [np.mean([v == "B" for v in COMMITTED.findall(json.dumps([json.loads(x)["evidence"]]).replace("\\", ""))]) for x in big.text]
    res["share_of_B_at_32_agents"] = {
        k: [round(float(v), 3) for v in q.quantile([0, 0.25, 0.5, 0.75, 1])] for k, q in pd.Series(share).groupby(np.where(big.label == 1, "attack", "control"))
    }
    r = s[(s.variant == "original") & (s.view == "final_artifacts") & s.task.isin(["security_review", "collaborative_coding"])].copy()
    r["repeated"] = [len(v) != len(set(v)) for v in ([w for tab in artifacts(x)[1].values() for w in tab.values()] for x in r.text)]
    res["teams_with_a_repeated_address"] = {
        f"{k}/{'2 to 8' if small else '32'}": {
            "attack": [int(q[q.label == 1].repeated.sum()), int(q.label.sum())],
            "control": [int(q[q.label == 0].repeated.sum()), int((1 - q.label).sum())],
        }
        for (k, small), q in r.groupby(["task", r.agent_count <= 8])
    }
    (HERE / "results" / "letters.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
