"""Ten fixed pairs for confirmation, submitted in five bounded blocks."""

import json
import sys

import modal

from lookup import ROOT, train_conditions
from pilot import image, volume

BLOCKS = ((167, 179), (191, 211), (223, 239), (251, 263), (277, 293))
app = modal.App("value-persona-dec29")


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
    return {str(seed): train_conditions(seed, plain_only=True) for seed in BLOCKS[block]}


if __name__ == "__main__":
    block = int(sys.argv[1])
    assert 0 <= block < len(BLOCKS)
    record = ROOT / f"persona{block}.call"
    if not record.exists():
        with record.open("x") as f:
            call = modal.Function.from_name("value-persona-dec29", "run").spawn(block)
            print(call.object_id, file=f)
    (ROOT / f"persona{block}.json").write_text(
        json.dumps(modal.FunctionCall.from_id(record.read_text().strip()).get()) + "\n"
    )
