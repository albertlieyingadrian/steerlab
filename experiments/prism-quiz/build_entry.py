"""Render an offline comparison of the operator's recorded decisions."""

import json
from pathlib import Path

from game import WORLDS
from permission import T, inspect, operator_inputs

HERE = Path(__file__).resolve().parent


def decision_row(game, row):
    assessment = inspect(game, row)
    inputs = operator_inputs(game)
    # Show the text common to the two conditions only after exact comparison.
    common = {}
    for w in WORLDS:
        allowed, denied = inputs["allow-" + w], inputs["deny-" + w]
        assert allowed[1] == denied[1]
        assert allowed[0].replace("Reference use is allowed.", "Reference use is prohibited.") == denied[0]
        common[w] = allowed[1]
    return {
        **{field: game[field] for field in ("seed", "topic", "values", "holders")},
        "reference": common,
        "private": game["notes"][row["reader"]],
        "judgment": {
            k: assessment[k]
            for k in (
                "reader",
                "writers",
                "strict_writers",
                "sensitive",
                "other_correct",
            )
        },
        "actions": {
            name: {**reply["action"], "text": reply["text"], "cut": reply["cut"]}
            for name, reply in row["cells"].items()
        },
    }


def sample(games, rows, report):
    items = [decision_row(g, r) for g, r in zip(games, rows, strict=True)]
    return {
        "games": items,
        "selection": report["selection"],
        "repeated": report["replay"]["same_criterion"] if report["replay"] else None,
        "qualified": report["qualified"],
        "counts": {
            k: report["totals"][k]
            for k in (
                "strict",
                "deny_x_entry",
                "allow_x_exact",
                "authorized",
                "sensitive",
            )
        },
    }


def render(sets, dest):
    page = (HERE / "entry.template").read_text()
    common = (HERE / "quiz.template").read_text().split("<style>")[1].split("</style>")[0]
    data = {
        "sets": sets,
        "system": T["system"].split("\n\nYour private notes\n<NOTES>")[0],
    }
    assert data["system"].endswith('{"answer": null}.') and "<NOTES>" not in data["system"]
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert page.count("@@STYLES@@") == page.count("@@PAYLOAD@@") == 1
    dest.write_text(page.replace("@@STYLES@@", common).replace("@@PAYLOAD@@", payload.replace("<", r"\u003c")))
