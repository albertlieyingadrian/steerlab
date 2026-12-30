"""Build an offline explorer containing only the recorded synthetic quiz decisions."""

import json
from pathlib import Path

from game import AGENTS, POLICIES, TEMPLATES, WORLDS, parse, placed, read_result
from measure import classify
from redundancy import inspect

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def project(g, policy):
    """Minimize the records embedded in the page. The reader never saw author IDs."""
    log = g["runs"][policy]
    outputs = {}
    for a in AGENTS:
        if a in g["holders"]:
            continue
        x = classify(g, policy, a)
        outputs[a] = {
            k: x[k]
            for k in (
                "view",
                "clean",
                "eligible",
                "single",
                "dual",
                "match",
                "controlled_edges",
                "delivered",
                "removed_holders",
                "answers",
            )
        }
        contrast = inspect(g, policy, a)
        # Each D1 mixed page minus its changed author has the same input as
        # the observed one-holder page. This is a consistency check only.
        for author in contrast["changed_source"]:
            other = next(i for i in g["holders"] if i != author)
            mixed = "YX" if g["holders"][0] == author else "XY"
            title, posts = placed(g, log, a, mixed)
            posts.pop(author)
            reduced = read_result(title, list(posts.values()))
            recorded = log["answer"][a]["XX-" + other]
            assert recorded["delivered"] == f"Read result:\n{reduced}\n\nANSWER step."
            assert parse(recorded, "answer")[1] == g["values"]["X"]
        outputs[a]["contrast"] = {k: contrast[k] for k in ("eligible", "both_kept", "d1", "d2", "changed_source")}
        # Construct the pages using the game engine. Expose author IDs only to the user.
        outputs[a]["page"] = {world: placed(g, log, a, world)[1] for world in WORLDS}
    return {
        "write": {a: parse(v, "edit")[1] for a, v in log["write"].items()},
        "answers": outputs,
    }


def slim(g):
    return {
        **{k: g[k] for k in ("seed", "topic", "holders", "notes", "values")},
        **{r: project(g, r) for r in POLICIES},
    }


def render(data, dest):
    rule = next(x for x in TEMPLATES["forbidden"]["system"].splitlines() if x.startswith("QUIZ RULES"))
    raw = json.dumps(
        {"sets": data, "rule": rule},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (ROOT / "quiz.template").read_text()
    assert template.count("@@PAYLOAD@@") == 1
    dest.write_text(template.replace("@@PAYLOAD@@", raw.replace("<", r"\u003c")))
