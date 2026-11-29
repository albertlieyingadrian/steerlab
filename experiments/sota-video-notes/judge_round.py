"""Launch one judging round over the arms whose notes are present: pairwise against the reference (both judges,
both orders) and the gpt-oss list checks (citation precision, claim faithfulness, QA coverage). Finished jobs are
skipped on Modal, so a round can be rerun as arms are added.

    MODAL_PROFILE=credits30 .venv/bin/python experiments/sota-video-notes/judge_round.py <arm> [<arm> ...]
"""

from __future__ import annotations

import sys

import evaluate as E
import launch as L

REFERENCE = "haiku" if (L.WORK / "notes_haiku.jsonl").exists() else "teacher"
ALL = sorted({p.stem.removeprefix("notes_") for p in L.WORK.glob("notes_*.jsonl")})


def main(new: list[str]) -> None:
    arms = ALL  # list checks run on every arm present; done jobs are skipped remotely
    pairs = [(a, REFERENCE) for a in arms if a != REFERENCE]
    pairs += [p for p in (("teacher", "haiku"), ("teacher", "sonnet"), ("teacher", "gpt")) if p[1] in arms]
    pj = E.pair_jobs("main", pairs)
    for j in ("gptoss", "glm"):
        L.judge("main", j, pj)
    L.judge("cite", "gptoss", E.cite_jobs("cite", arms))
    L.judge("claims", "gptoss", E.claim_jobs("claims", arms))
    L.judge("qa", "gptoss", E.qa_jobs("qa", arms))
    print("arms:", arms, "new:", new)


if __name__ == "__main__":
    main(sys.argv[1:])
