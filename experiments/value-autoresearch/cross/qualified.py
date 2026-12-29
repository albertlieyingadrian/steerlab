"""Submit independent baseline-qualified, target-matched cross-value runs."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from engine import MODEL, image, train_model, vol

app = modal.App("value-qualified-dec29")
SEEDS = (1201, 1213, 1217, 1223, 1229)


@app.function(
    image=image.add_local_python_source("engine"),
    gpu="H100",
    cpu=2,
    memory=16384,
    volumes={"/vol": vol},
    timeout=780,
    retries=0,
    max_containers=3,
    scaledown_window=2,
)
def run(key, seed):
    assert key in MODEL and seed in SEEDS
    return train_model(key, seed, qualified=True)


if __name__ == "__main__":
    root = Path(__file__).parent / "records"

    def get(key, seed):
        tag = f"qual-{key}-{seed}"
        out = root / (tag + ".json")
        if out.exists():
            return
        path = root / (tag + ".call")
        if not path.exists():
            with path.open("x") as f:
                print(
                    modal.Function.from_name("value-qualified-dec29", "run").spawn(key, seed).object_id,
                    file=f,
                )
        data = modal.FunctionCall.from_id(path.read_text().strip()).get()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data) + "\n")
        tmp.replace(out)

    for seed in {"discover": SEEDS[:1], "confirm": SEEDS[1:]}[sys.argv[1]]:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(get, key, seed) for key in MODEL]
            for f in futures:
                f.result()
        print("done", seed, flush=True)
