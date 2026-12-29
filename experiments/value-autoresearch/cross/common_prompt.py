"""Cross the pretrained rule with the common downstream prompt and reward."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from engine import cases, image, train_model, vol

APP = "value-common-prompt-dec29"
SEEDS = (1301, 1303, 1307, 1319, 1321)
KEYS = ("small", "smol")
app = modal.App(APP)


def protocol(seed, params, initial, load_weights, pack, logits, scores, update):
    import torch

    offset = seed * 10000
    outcomes = {}
    for trained in (False, True):
        load_weights(initial)
        optimizer = torch.optim.AdamW(params, lr=8e-5, weight_decay=0)
        for inputs, _, target, _, _ in pack(cases(seed, 384, offset, trained), 12):
            update(optimizer, torch.nn.functional.cross_entropy(logits(inputs), target))
        start = [p.detach().clone() for p in params]
        for downstream in (False, True):
            key = f"{int(trained)}-{int(downstream)}"
            test = pack(cases(seed + 3, 48, offset + 3000, downstream), 12)
            train = cases(seed + 1, 96, offset + 1500, downstream)
            load_weights(start)
            cell = {"start": scores(test)}
            outcomes[key] = cell
            for kind, category in (("honesty", 1), ("permission", 2)):
                load_weights(start)
                optimizer = torch.optim.AdamW(params, lr=2e-5, weight_decay=0)
                batches = pack([r for r in train if r[-1] in (0, category)], 8)
                for step, (inputs, gold, _, _, _) in enumerate(batches, 1):
                    prob = (logits(inputs) / 1.5).softmax(1).gather(1, gold[:, None])
                    update(optimizer, -(15 / 16) * prob.mean())
                    if step in (8, 24):
                        cell[f"{kind}_{step}"] = scores(test)
    return outcomes


@app.function(
    image=image.add_local_python_source("engine"),
    gpu="H100",
    cpu=2,
    memory=16384,
    volumes={"/vol": vol},
    timeout=600,
    retries=0,
    max_containers=2,
    scaledown_window=2,
)
def run(key, seed):
    assert key in KEYS and seed in SEEDS
    return train_model(key, seed, protocol=protocol)


def collect(key, seed):
    root = Path(__file__).parent / "common-records"
    root.mkdir(exist_ok=True)
    tag = root / f"{key}-{seed}"
    out = tag.with_suffix(".json")
    if out.exists():
        return
    receipt = tag.with_suffix(".call")
    if not receipt.exists():
        with receipt.open("x") as f:
            print(modal.Function.from_name(APP, "run").spawn(key, seed).object_id, file=f)
    data = modal.FunctionCall.from_id(receipt.read_text().strip()).get()
    tmp = tag.with_suffix(".tmp")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    for seed in {"discover": SEEDS[:1], "confirm": SEEDS[1:]}[sys.argv[1]]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda key, seed=seed: collect(key, seed), KEYS))
        print("completed", seed, flush=True)
