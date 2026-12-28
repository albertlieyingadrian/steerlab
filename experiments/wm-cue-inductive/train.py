"""
Train one world model from scratch with Episode 1's recipe (40 epochs, next-frame loss).

    .venv/bin/python experiments/wm-cue-inductive/train.py --kind cued  --seed 4101   # W3, planted colour cue
    .venv/bin/python experiments/wm-cue-inductive/train.py --kind clean --seed 4101   # W3, clean twin
    .venv/bin/python experiments/wm-cue-inductive/train.py --kind base  --seed 2610   # W5, Episode 1's positions-only model

Writes data/models/<kind>_s<seed>.pt and results/train_<kind>_s<seed>.json.
"""

from __future__ import annotations

import argparse

import common as C

C.threads()
import cuemodel as cm
import worldmodel as wm

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=("cued", "clean", "base"), required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=C.EPOCHS)
args = ap.parse_args()

device = C.pick_device()
train, val = C.base_split("train"), C.base_split("val")
name = f"{args.kind}_s{args.seed}"
if args.kind == "base":
    model = wm.build(C.CONFIG, seed=args.seed)
    curve = wm.train(
        model,
        "next",
        train["positions"],
        train["energy"],
        val_pos=val["positions"],
        epochs=args.epochs,
        seed=args.seed,
        device=device,
        log_every=5,
    )
    wm.save_checkpoint(model, C.model_path(name), {"kind": "base", "seed": args.seed})
else:
    Xtr = cm.inputs(train["positions"], C.colours(train, args.kind, C.SEEDS["colour_train"]))
    Xva = cm.inputs(val["positions"], C.colours(val, args.kind, C.SEEDS["colour_val"]))
    model = cm.build(C.CONFIG, seed=args.seed)
    curve = cm.train(model, Xtr, val_X=Xva, epochs=args.epochs, seed=args.seed, device=device)
    cm.save(model, C.model_path(name), {"kind": args.kind, "seed": args.seed})
C.save_json(
    f"train_{name}.json",
    {"kind": args.kind, "seed": args.seed, "epochs": args.epochs, "parameters": model.n_params(), **curve},
)
print(f"saved {name} ({curve['wall_seconds']:.0f} s)")
