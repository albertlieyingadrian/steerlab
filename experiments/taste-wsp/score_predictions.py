"""Score the pre-registered predictions (PREREGISTRATION.md, Stage 1 and Amendment 1) from the saved results.

python experiments/taste-wsp/score_predictions.py   # writes results/predictions.json and prints the table
"""

import json
from pathlib import Path

R = Path(__file__).parent / "results"
ORDER = ["flat_hierarchy", "low_contrast", "no_whitespace", "broken_alignment"]  # neuron order in the stored delta


def reward(run):
    return json.loads((R / run / "reward.json").read_text())


def rows(run):
    return [json.loads(line) for line in (R / run / "critiques.jsonl").open()]


def moved(run, src, dst):
    """Share of `src` pages the open judge's prediction calls `dst`, edited minus unedited."""
    xs = [x for x in rows(run) if x["defect"] == src]
    share = {arm: sum(x["labels"]["prediction"][arm] == dst for x in xs) / len(xs) for arm in ("base", "edited")}
    return share["edited"] - share["base"]


def main():
    lex, oj = reward("oracle"), reward("oracle_open_judge")
    agree = json.loads((R / "oracle_open_judge" / "agreement.json").read_text())
    zero_lex, zero_oj = reward("control_zero")["delta"], reward("control_zero_open_judge")["delta"]
    rand_f1 = reward("control_randdown_open_judge")["macro_f1_edited"]
    perm_f1 = reward("control_permdown_open_judge")["macro_f1_edited"]
    p7 = moved("control_permdown_open_judge", "flat_hierarchy", "low_contrast")
    preds = [
        ("P1", "lexicon reward CI lower bound > 0", lex["ci95_lo"], lex["ci95_lo"] > 0),
        (
            "P2",
            "open-judge edited macro-F1 in [0.38, 0.52]",
            oj["macro_f1_edited"],
            0.38 <= oj["macro_f1_edited"] <= 0.52,
        ),
        ("P3", "open judge vs lexicon agreement >= 0.85", agree["agreement"], agree["agreement"] >= 0.85),
        (
            "P4",
            "zeroed neurons: reward <= 0.05 by both graders",
            max(zero_lex, zero_oj),
            max(zero_lex, zero_oj) <= 0.05,
        ),
        ("P5", "random down: open-judge edited macro-F1 <= 0.27", rand_f1, rand_f1 <= 0.27),
        ("P6", "permuted down: open-judge edited macro-F1 <= 0.27", perm_f1, perm_f1 <= 0.27),
        ("P7", "permuted down: flat_hierarchy pages called low_contrast, edited - unedited >= 0.15", p7, p7 >= 0.15),
    ]
    out = [{"id": i, "prediction": t, "value": round(v, 4), "hit": bool(h)} for i, t, v, h in preds]
    exploratory = {f"{a}->{b}": round(moved("control_permdown_open_judge", a, b), 3)
                   for a, b in zip(ORDER, ORDER[1:] + ORDER[:1], strict=False)}  # fmt: skip
    (R / "predictions.json").write_text(
        json.dumps({"predictions": out, "exploratory_permdown_moves": exploratory}, indent=1)
    )
    for p in out:
        print(f"{p['id']}  {'hit ' if p['hit'] else 'miss'}  {p['value']:.3f}  {p['prediction']}")
    print("exploratory permdown moves:", exploratory)


if __name__ == "__main__":
    main()
