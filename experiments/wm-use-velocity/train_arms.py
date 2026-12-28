"""
Train one arm of the wm-use-velocity study (see uvel.py for the arms and PREREG.md for the plan).

    .venv/bin/python experiments/wm-use-velocity/train_arms.py --world base --arm ic --seed 2610
    .venv/bin/python experiments/wm-use-velocity/train_arms.py --world base --arm probe --seed 2699 --tag _pilot_a1 \
        --lambda-aux 1.0                                 # the pilot (validation split only)

Writes data/models/<world>_<arm>_s<seed><tag>.pt and results/train_<world>_<arm>_s<seed><tag>.json.
"""

from __future__ import annotations

import argparse
import os

import uvel as U

ap = argparse.ArgumentParser()
ap.add_argument("--world", choices=("base", "const"), required=True)
ap.add_argument("--arm", choices=U.ARMS_ALL, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=U.C1.EPOCHS)
ap.add_argument("--lambda-aux", type=float, default=U.LAMBDA_AUX)
ap.add_argument("--lambda-ic", type=float, default=U.LAMBDA_IC)
ap.add_argument("--tag", default="")
ap.add_argument("--device", default=None)
args = ap.parse_args()

if args.device == "cpu":
    import torch

    torch.set_num_threads(int(os.environ.get("UVEL_THREADS", "2")))
device = args.device or U.C1.pick_device()
print(
    f"{args.world} {args.arm} seed {args.seed} on {device}: lambda_aux {args.lambda_aux}, lambda_ic {args.lambda_ic}, "
    f"{args.epochs} epochs",
    flush=True,
)
model, aux, curve = U.train_arm(
    args.world,
    args.arm,
    args.seed,
    epochs=args.epochs,
    lambda_aux=args.lambda_aux,
    lambda_ic=args.lambda_ic,
    device=device,
)
path = U.model_path(args.world, args.arm, args.seed, args.tag)
U.save_arm(
    path,
    model,
    aux,
    {
        "world": args.world,
        "arm": args.arm,
        "seed": args.seed,
        "v_mu": curve["v_mu"],
        "v_sd": curve["v_sd"],
        "lambda_aux": args.lambda_aux,
        "lambda_ic": args.lambda_ic,
    },
)
U.save_json(
    f"train_{args.world}_{args.arm}_s{args.seed}{args.tag}.json",
    {
        "world": args.world,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "parameters": model.n_params(),
        **curve,
    },
)
print(f"saved {path.name} ({curve['wall_seconds']:.0f} s); final val next-frame {curve['val_next'][-1]:.3e}")
