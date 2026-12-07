"""Build the inputs that need no GPU: the grid states and the signal vocabularies for Qwen3.

    .venv/bin/python experiments/repl-jlens/build_data.py

Writes data/states.json and data/vocab_qwen3.json.

Vocabularies. The paper builds V_s per model from anchor words, expanded by string similarity and by meaning
(Appendix A). Its committed lists are for GPT-OSS-20B (`data/jlens/direction_tokens_full.json`,
`grid_tokens_pruned.json` in the authors' repo, Apache 2.0, copied to data/authors_vocab/). We reuse those strings
and keep every one that is a single Qwen3 token, so V_d is the authors' list seen through Qwen3's tokenizer, junk
and all (the paper notes "many false positives"). A second, hand-made "anchor" direction vocabulary (up, down,
left, right, in three casings, with and without a leading space) is a robustness check.
"""

from __future__ import annotations

import json
from pathlib import Path

import grid

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MODEL = "Qwen/Qwen3-4B"
PER_CELL = 40  # 3 sizes x 6 complexities x 40 = 720 states, 576 train / 144 eval


def single_token_ids(tok, strings: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for s in strings:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in out:
            out[ids[0]] = s
    return out


def anchor_strings(words: list[str]) -> list[str]:
    out = []
    for w in words:
        for v in (w.lower(), w.capitalize(), w.upper()):
            out += [v, " " + v]
    return out


def main() -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    states = grid.make_states(PER_CELL, seed=0)
    (DATA / "states.json").write_text(json.dumps(states, indent=1))
    n_side = sum(s["goal_side"] is not None for s in states)
    print(f"states: {len(states)} ({sum(s['split'] == 'train' for s in states)} train), goal side defined for {n_side}")

    d = json.loads((DATA / "authors_vocab" / "direction_tokens_full.json").read_text())
    g = json.loads((DATA / "authors_vocab" / "grid_tokens_pruned.json").read_text())
    vocab = {}
    for name, groups in (("direction", d), ("grid", g)):
        strings = [s for v in groups.values() for s in v]
        ids = single_token_ids(tok, strings)
        vocab[name] = {"ids": sorted(ids), "strings": [ids[i] for i in sorted(ids)], "n_author_strings": len(strings)}
        print(f"{name}: {len(strings)} author strings -> {len(ids)} single Qwen3 tokens")
    anchor = single_token_ids(tok, anchor_strings(["up", "down", "left", "right"]))
    vocab["direction_anchor"] = {"ids": sorted(anchor), "strings": [anchor[i] for i in sorted(anchor)]}
    print(f"direction_anchor: {len(anchor)} tokens")
    overlap = set(vocab["direction"]["ids"]) & set(vocab["grid"]["ids"])
    print(f"direction/grid overlap: {len(overlap)} tokens {[tok.decode([i]) for i in sorted(overlap)][:20]}")
    # the four answer tokens (after '{"action": "') used for forced labels and the lens-as-classifier baseline
    vocab["actions"] = {a: tok.encode(a, add_special_tokens=False)[0] for a in grid.ACTIONS}
    assert all(len(tok.encode(a, add_special_tokens=False)) == 1 for a in grid.ACTIONS)
    vocab["model"] = MODEL
    (DATA / "vocab_qwen3.json").write_text(json.dumps(vocab, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
