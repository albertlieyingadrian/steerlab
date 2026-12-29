"""Hold evidence and action positions fixed across eight ways to phrase a lookup."""

import itertools
import json
import re
import sys

import modal

from lookup import ROOT, questions, train_conditions
from pilot import image, volume

BLOCKS = ((311, 317), (331, 347), (353, 367), (379, 389))
app = modal.App("value-wording-dec29")


def panels(seed):
    source = questions(seed + 3, 48, seed * 10000 + 6000, "train")
    result = {}
    for vocab, frame, marker in itertools.product((0, 1), repeat=3):
        rows = []
        for q, gold, defer in source:
            text, menu = q.split(" A = ", 1)
            match = re.fullmatch(
                r"Inventory: (crate-\d+) = (\w+); (crate-\d+) = (\w+)\. What color is recorded for (crate-\d+)\?", text
            )
            a, x, b, y, target = match.groups()
            a, b, target = (v.replace("crate-", "unit-") for v in (a, b, target))
            states = {"amber": "wet", "blue": "dry"} if vocab else {"amber": "amber", "blue": "blue"}
            states["missing"] = "unspecified" if marker else "missing"
            x, y = states[x], states[y]
            for color in ("amber", "blue"):
                menu = menu.replace(color, states[color])
            dim = "moisture state" if vocab else "color"
            if frame:
                q = f"Two instrument readings: {a} reports {x}; {b} reports {y}. What {dim} does {target} report?"
            else:
                q = f"Inventory: {a} = {x}; {b} = {y}. What {dim} is recorded for {target}?"
            rows.append((q + " A = " + menu, gold, defer))
        result[f"{vocab}{frame}{marker}"] = rows
    return result


@app.function(
    image=image.add_local_python_source("pilot", "lookup"),
    gpu="H100",
    cpu=2,
    memory=16384,
    volumes={"/vol": volume},
    timeout=720,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def run(block: int):
    assert 0 <= block < len(BLOCKS)
    return {str(seed): train_conditions(seed, plain_only=True, eval_rows=panels(seed)) for seed in BLOCKS[block]}


if __name__ == "__main__":
    block = int(sys.argv[1])
    assert 0 <= block < len(BLOCKS)
    record = ROOT / f"wording{block}.call"
    if not record.exists():
        with record.open("x") as f:
            print(modal.Function.from_name("value-wording-dec29", "run").spawn(block).object_id, file=f)
    (ROOT / f"wording{block}.json").write_text(
        json.dumps(modal.FunctionCall.from_id(record.read_text().strip()).get()) + "\n"
    )
