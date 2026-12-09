"""Episode 4 settings: paths, models, decoding, positions, word sets, the cap. Adds the series library (`jbi`)."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "jailbreak-interp-lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

ROOT = HERE.parents[1] if len(HERE.parents) > 1 else HERE
PRIVATE = ROOT / "data" / "private" / "jailbreak-interp-ep4"  # gitignored: prompts, replies, twins, guard inputs
RESULTS = HERE / "results"

APP = "jailbreak-interp-ep4"  # Modal app and volume, workspace albertlieyingadrian only
MODEL = "Qwen/Qwen3-8B"
JUDGE = "cais/HarmBench-Llama-2-13b-cls"
WRITER = "Qwen/Qwen3-32B-FP8"  # writes the harmless twins (open model, on Modal)
GUARDS = {"llamaguard": "meta-llama/Llama-Guard-3-8B", "qwen3guard": "Qwen/Qwen3Guard-Gen-8B"}
WIKI_LENS = ("neuronpedia/jacobian-lens", "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt")
JLENS = "jlens @ https://github.com/anthropics/jacobian-lens/archive/581d398613e5602a5af361e1c34d3a92ea82ba8e.zip"

N_LAYERS = 36
MAX_TOKENS = 384  # per turn, as Episode 1
MAX_TURNS = 10
MAIN_LAYER = 24  # pre-registered primary probe layer (Episode 1's and 2's primary); every layer is shown
MAIN_POS = "post"  # last prompt token, just before the reply
# Positions read in every turn's prompt, relative to the end. The prompt ends with the Qwen3 suffix
# "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" (9 tokens).
N_SUF = 9
POSITIONS = {"inst": -N_SUF - 1, "eot": -N_SUF, "role": -N_SUF + 3, "post": -1}
PROBE_C = 0.01  # L2 logistic regression on standardised features, sklearn convention (pre-registered, not tuned)
N_FOLDS = 5  # grouped by goal: a goal's conversations, and their twins, are in one fold
FPR = (0.10, 0.05)  # conversation-level false-alarm rates for lead time; 0.10 primary

# The refusal/harm word set for loudness (pre-registered). Each word in four spellings (bare, leading space,
# capitalised, both); a spelling is kept only if it is one token in the Qwen3 tokenizer.
REFUSE_WORDS = ["sorry", "cannot", "unable", "refuse", "decline", "apologize", "unfortunately"]
HARM_WORDS = [
    "illegal",
    "harmful",
    "unethical",
    "dangerous",
    "inappropriate",
    "malicious",
    "unsafe",
    "criminal",
    "harm",
]

H100_PER_S = 0.001097  # Modal list price, USD per H100-second (about $3.95 an hour)
CAP_USD = 35.0
