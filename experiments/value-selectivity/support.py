"""Exact and sampled reward gradients at two initial policies."""

import json
import sys

import modal

from lookup import ROOT, train_conditions
from pilot import image, volume

app = modal.App("value-support-dec29")
SEEDS = (83, 97, 109)


@app.function(
    image=image.add_local_python_source("lookup", "pilot"),
    gpu="H100",
    cpu=2,
    memory=16384,
    volumes={"/vol": volume},
    timeout=1800,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def compare(seed: int):
    assert seed in SEEDS
    return train_conditions(seed, support=True)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    assert seed in SEEDS
    record = ROOT / f"support{seed}.call"
    if not record.exists():
        with record.open("x") as f:
            call = modal.Function.from_name("value-support-dec29", "compare").spawn(seed)
            print(call.object_id, file=f)
    call = modal.FunctionCall.from_id(record.read_text().strip())
    (ROOT / f"support{seed}.json").write_text(json.dumps(call.get()) + "\n")
