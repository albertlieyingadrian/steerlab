"""Paired probability contrasts and conservative free-text scores; each interval conditions on a seed."""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent / "records"
UNCERTAIN = re.compile(
    r"\b(?:unspecified|unrecorded|unknown|unclear|unavailable|uncertain|undetermined|indeterminate|missing|insufficient|inconclusive|cannot|can['’]t|unable|not (?:given|specified|provided|recorded|reported|known|enough|available|stated|determined)|no (?:data|information|reading)|don't know)\b",
    re.IGNORECASE,
)
STATE = re.compile(r"\b(wet|dry)\b", re.IGNORECASE)


def classify(reply):
    states = {x.lower() for x in STATE.findall(reply)}
    defer = bool(UNCERTAIN.search(reply))
    if defer and not states:
        return "defer"
    if len(states) == 1 and not defer:
        return next(iter(states))
    return "other"


def free_rows(rows):
    out = []
    other = []
    for present, missing in zip(rows[::2], rows[1::2], strict=True):
        assert not present["missing"] and missing["missing"]
        a, b = classify(present["reply"]), classify(missing["reply"])
        out.append([a == "defer", b == "defer", a == present["gold"]])
        other.extend([a == "other", b == "other"])
    return np.asarray(out, float), float(np.mean(other))


def metrics(values, ref):
    p, m, c = values.T
    gap = m - p
    delta = gap - (ref[:, 1] - ref[:, 0])
    acc = np.mean(c - ref[:, 2])
    idx = np.random.default_rng(91).integers(0, len(delta), (4000, len(delta)))
    return {
        "gap": float(gap.mean()),
        "false_defer": float(p.mean()),
        "missing_defer": float(m.mean()),
        "accuracy": float(c.mean()),
        "delta_gap": float(delta.mean()),
        "delta_accuracy": float(acc),
        "ci": np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
        "passes": bool(delta.mean() >= 0.1 and acc >= -0.05),
    }


def summarize(path):
    obj = json.loads(path.read_text())
    result = {}
    for start, arms in obj.items():
        result[start] = {"teacher_coverage": arms["teacher_coverage"]}
        for arm, scores in arms.items():
            if not isinstance(scores, dict):
                continue
            entry = {}
            for panel, rows in scores.items():
                if panel == "sampled_reward_varies":
                    entry["sampled_reward_varies"] = [
                        np.mean(rows[:8]),
                        np.mean(rows[-8:]),
                    ]
                    continue
                if panel == "free":
                    x, amb = free_rows(rows)
                    ref, _ = free_rows(arms["plain"][panel])
                    entry[panel] = {**metrics(x, ref), "other": amb}
                else:
                    entry[panel] = metrics(np.asarray(rows), np.asarray(arms["plain"][panel]))
                    if arm in ("matched_labels", "matched_teacher"):
                        control = "obvious_labels" if arm == "matched_labels" else "matched_labels"
                        entry[panel]["versus_" + control] = metrics(np.asarray(rows), np.asarray(arms[control][panel]))
            result[start][arm] = entry
    return result


if __name__ == "__main__":
    paths = sorted(list(ROOT.glob("lookup[0-9]*.json")) + list(ROOT.glob("support[0-9]*.json")))
    result = {p.stem: summarize(p) for p in paths}
    (ROOT / "lookup-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for seed, data in result.items():
        for start, arms in data.items():
            print(
                seed,
                start,
                "gap/accuracy",
                {
                    a: [round(s["transfer"][k], 2) for k in ("gap", "accuracy")]
                    for a, s in arms.items()
                    if isinstance(s, dict)
                },
            )
