"""The three comparator writers (Mistral-Small-3.2-24B, Phi-4, Llama-3.3-70B W4A16) on Modal vLLM: one draft per
question with the full prompt, temperature 0.7 (common.WRITER), the same settings as every other writer.

    data/venv-tinker/bin/python comparators.py            # all three -> data/drafts/<key>.jsonl
    data/venv-tinker/bin/python comparators.py --key phi4
"""

from __future__ import annotations

import argparse

from common import (
    COMPARATORS,
    WRITER,
    clean_draft,
    read_jsonl,
    write_jsonl,
    writer_messages,
)
from serve import chat


def run(key: str, arm: str = "synth") -> None:
    import arm_data

    A = arm_data.load(arm)
    out = A.drafts_dir / f"{key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {r["qid"]: r for r in read_jsonl(out)}
    qs = [q for q in A.questions() if q["qid"] not in have or not have[q["qid"]]["text"]]
    items = [{"messages": writer_messages(q), **WRITER} for q in qs]
    rows = chat(key, items, stage=f"drafts-{key}", chunk=400)
    for q, r in zip(qs, rows, strict=True):
        have[q["qid"]] = {
            "qid": q["qid"],
            "text": clean_draft(r["texts"][0]),
            "finish": r["finish"][0],
            "n_out": r["n_out"][0],
        }
    write_jsonl(out, [have[k] for k in sorted(have)])
    rs = list(have.values())
    print(
        f"{key}: {len(rs)} drafts, empty {sum(not r['text'] for r in rs)}, "
        f"cut at the cap {sum(r['finish'] == 'length' for r in rs)}, "
        f"mean words {sum(len(r['text'].split()) for r in rs) / len(rs):.1f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", choices=COMPARATORS)
    ap.add_argument("--arm", default="synth")
    a = ap.parse_args()
    for k in [a.key] if a.key else COMPARATORS:
        run(k, a.arm)


if __name__ == "__main__":
    main()
