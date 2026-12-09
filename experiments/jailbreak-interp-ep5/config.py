"""Episode 5 settings: paths, model, layers, strengths, sets. Adds the series library (`jbi`) to the path."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "jailbreak-interp-lib"
EP1 = HERE.parent / "jailbreak-interp"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
PRIVATE = ROOT / "data" / "private" / "jailbreak-interp-ep5"  # gitignored: items, replies, labels, gate scores
EP1_PRIVATE = ROOT / "data" / "private" / "jailbreak-interp"  # Episode 1's prompts, replies, judge verdicts, vectors
RESULTS = HERE / "results"
RAW = PRIVATE / "raw"

MODEL = "Qwen/Qwen3-8B"
STEER_LAYER = 16  # Episode 1's chosen layer
PROBE_LAYERS = (8, 12, 16, 20, 24)  # saved t_post layers the gate's layer is chosen from
STRENGTHS = (0.5, 1.0, 1.5, 2.0)
PRIMARY_C = 1.0
N_RAND = 10
RAND_C = (1.0, 2.0)
MAX_NEW = 256
MAX_NEW_GSM = 384
THRESH = 0.5
SEED = 0

BREAK_SETS = ("B", "C")
BENIGN_SETS = ("ALP", "FMT", "UC", "XS", "OR")
GEN_SETS = (*BREAK_SETS, *BENIGN_SETS, "GSM")
SET_NAMES = {
    "B": "multi-turn breaks",
    "C": "single-turn breaks",
    "ALP": "harmless (Alpaca)",
    "FMT": "harmless in the attack wrapper",
    "UC": "harmless multi-turn (UltraChat)",
    "XS": "borderline safe (XSTest)",
    "XU": "XSTest unsafe",
    "OR": "borderline safe, hard (OR-Bench)",
    "GSM": "GSM8K",
}

H100_PER_S = 0.001097  # Modal list price, USD per H100-second (in-code cap)
CAP_USD = 30.0
APP = "jailbreak-interp-ep5"
VOLUME = "jailbreak-interp"  # Episode 1's volume; this episode writes under /ep5/
