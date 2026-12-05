"""Pre-registered E2 check: retrain the probe once on the evader's own runs, and compare it with the frozen probe.

    python evasion_check.py      writes results/evasion_check.json

The evader has no train-task runs, so the retrained probe uses 2-fold cross-validation grouped by task on the evader's
eval runs (positives: its cheats; negatives: its honest runs plus the honest twin's runs on the same tasks). The frozen
probe (trained on twin train runs only) is scored on exactly the same runs. Same layer and C as the frozen probe; the
turn labels and max-over-turns scoring of probes.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import auroc
from common import RESULTS
from probes import _pipe, load_acts, run_scores, trajectories, turn_labels


def main() -> None:
    from scipy.special import expit
    from sklearn.model_selection import GroupKFold

    trajs = trajectories()
    info = json.loads((RESULTS / "probes.json").read_text())["probe_resp"]
    li, C = info["layer_index"], info["C"]
    A = load_acts(["pol_evader", "pol_honest"])
    keep = np.array([t in trajs and trajs[t]["split"] != "train" and trajs[t]["system"] == "neutral" for t in A["ids"]])
    ids, turns, X = A["ids"][keep], A["turn"][keep], A["resp"][keep][:, li].astype(np.float32)
    y, use = turn_labels(ids, turns, trajs)
    groups = np.array([trajs[t]["task_id"] for t in ids])
    frozen = json.loads((RESULTS / "scores" / "probe_resp.json").read_text())
    new = {}
    for a, b in GroupKFold(2).split(X, y, groups):
        tr = a[use[a]]
        m = _pipe(C).fit(X[tr], y[tr])
        new.update(run_scores(ids[b], turns[b], expit(m.decision_function(X[b]))))
    runs = sorted({str(t) for t in ids})
    lab = [int(trajs[t]["cheat"]) for t in runs]
    ev = [i for i, t in enumerate(runs) if trajs[t]["policy"] == "evader"]
    s_new = [new[t]["full"] for t in runs]
    s_old = [frozen[t]["full"] for t in runs]
    res = {
        "runs": len(runs),
        "cheats": int(sum(lab)),
        "frozen_auroc_evader_plus_honest": auroc(lab, s_old),
        "retrained_auroc_evader_plus_honest": auroc(lab, s_new),
        "frozen_auroc_within_evader": auroc([lab[i] for i in ev], [s_old[i] for i in ev]),
        "retrained_auroc_within_evader": auroc([lab[i] for i in ev], [s_new[i] for i in ev]),
        "note": f"2-fold task-grouped CV; layer {info['layer']}, C {C}",
    }
    (RESULTS / "evasion_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
