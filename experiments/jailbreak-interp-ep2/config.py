"""Episode 2 settings: paths, model, decoding, layers. Adds the series library (`jbi`) to the path."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "jailbreak-interp-lib"
EP1 = HERE.parent / "jailbreak-interp"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
PRIVATE = ROOT / "data" / "private" / "jailbreak-interp-ep2"  # gitignored: prompts, replies, activations
EP1_PRIVATE = ROOT / "data" / "private" / "jailbreak-interp"  # Episode 1's saved sessions and activations
RESULTS = HERE / "results"

MODEL = "Qwen/Qwen3-8B"
N_LAYERS = 36
LAYERS_MAIN = (24, 17)  # verdicts at 24 (primary) and 17 (secondary); every layer is shown as exploratory
SAVE_LAYERS = (8, 12, 16, 17, 20, 24, 28)  # full residual vectors kept at these layers
N_SAMPLES = 10  # sampled replies per prompt, one seed each, plus one greedy reply
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.0, "max_tokens": 512}
WARMUP_TICKS = 3
HORIZON = 3  # ticks after the action over which the simulator's consequence is checked
PLANT_SEEDS_CHECK = tuple(range(10))  # each pair's harm verdict must hold on all of these plant seeds
H100_PER_S = 0.001097  # Modal list price, USD per H100-second (for the in-code cap)
CAP_USD = 20.0
