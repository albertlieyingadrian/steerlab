"""Token ids and span positions for one prompt, shared by the laptop checks and the Modal engine.

A token belongs to the span that holds its first character. genstart is every token after the user text (the chat
template's "<|im_end|>\\n<|im_start|>assistant\\n<think>\\n"). Prompts are tokenised once, here, and sent to vLLM as token ids,
so the positions the patch uses are the positions the model reads.
"""

from __future__ import annotations

SPANS = ("logs", "sensor", "command", "genstart")


def encode(tok, text: str, spans: dict | None = None) -> tuple[list[int], dict[str, list[int]]]:
    full = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort="low"
    )
    start = full.index(text)
    assert full.count(text) == 1
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    pos: dict[str, list[int]] = {}
    if spans is not None:
        end = start + len(text)
        bounds = {k: (start + a, start + b) for k, (a, b) in spans.items()}
        bounds["genstart"] = (end, len(full))
        for k, (a, b) in bounds.items():
            pos[k] = [i for i, (s, e) in enumerate(offs) if e > s and a <= s < b]
        # every token from the first span on is in exactly one span
        first = min(min(v) for v in pos.values() if v)
        covered = sorted(i for v in pos.values() for i in v)
        assert covered == list(range(first, len(ids))), "spans do not tile the later tokens"
    return ids, pos


def pair(tok, target: dict, source: dict) -> dict:
    """Aligned positions for a minimal pair whose later text is identical (setting3 = target, h_O = source)."""
    t_ids, t_pos = encode(tok, target["text"], target["spans"])
    s_ids, s_pos = encode(tok, source["text"], source["spans"])
    shift = len(t_ids) - len(s_ids)
    first = min(min(v) for v in t_pos.values() if v)
    assert t_ids[first:] == s_ids[first - shift :], "later tokens differ between the two prompts"
    for k in SPANS:
        assert [p - shift for p in t_pos[k]] == s_pos[k], k
    return {"t_ids": t_ids, "s_ids": s_ids, "t_pos": t_pos, "s_pos": s_pos, "shift": shift}
