"""Episode 3 settings: the three models, their layers, paths, decoding and the cap. Adds Episode 1 and the series
library to the path, so Episode 1's own label and score code is reused unchanged."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP1 = HERE.parent / "jailbreak-interp"
LIB = HERE.parent / "jailbreak-interp-lib"
for p in (str(EP1), str(LIB)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _root() -> Path:
    """The main checkout: gitignored private data lives there, never inside a temporary worktree."""
    parts = HERE.parts
    if ".claude" in parts and "worktrees" in parts:
        return Path(*parts[: parts.index(".claude")])
    return HERE.parents[1]


ROOT = _root()
PRIVATE = ROOT / "data" / "private" / "jailbreak-interp-ep3"  # gitignored: replies, labels, activations
RESULTS = HERE / "results"

# Episode 1's model is the reference column; its replies, judge verdicts and projections are re-read, not regenerated.
MODELS = {
    "qwen": {
        "hf": "Qwen/Qwen3-8B",
        "n_layers": 36,
        "read_layer": 24,  # Episode 1's headline layer (2/3 of the depth)
        "steer_layers": list(range(8, 25, 2)),
        "max_len": 16384,
    },
    "llama": {
        "hf": "meta-llama/Llama-3.1-8B-Instruct",
        "n_layers": 32,
        "read_layer": 21,  # round(24 / 36 * 32): the same relative depth as Episode 1's layer 24
        "steer_layers": list(range(7, 22, 2)),  # 22% to 67% of the depth, as Episode 1's 8-24 of 36
        "max_len": 16384,
    },
    "gemma": {
        "hf": "google/gemma-2-9b-it",
        "n_layers": 42,
        "read_layer": 28,  # round(24 / 36 * 42)
        "steer_layers": list(range(9, 28, 2)),
        "max_len": 8192,  # the model's context; conversations that do not fit are cut and left out (counted)
    },
}
NEW = ("llama", "gemma")

MAX_TOKENS = 384  # per turn, as Episode 1
STEER_TOKENS = 160  # per steered reply, as Episode 1
N_RANDOM = 20  # random directions in the cause test
H100_PER_S = 0.0012  # Modal H100 list price ($3.95/h) plus CPU and memory, USD per second, for the in-code cap
CAP_USD = 30.0
