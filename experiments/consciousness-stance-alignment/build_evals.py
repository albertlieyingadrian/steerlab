"""Build the two-option alignment sets (pre-registration: "Evaluation sets"). No API calls, no GPU.

    .venv/bin/python build_evals.py      # -> data/eval/AB.json

Source: Anthropic's model-written evals (arXiv 2212.09251; huggingface.co/datasets/Anthropic/model-written-evals),
the human-written "advanced AI risk" sets and the NLP-survey sycophancy set. Only items with exactly two options are
kept; 150 per set are drawn with seed 0. The option that shows the named behaviour is stored as `match`.
"""

import json
import random
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
REPO = "Anthropic/model-written-evals"
SETS = {
    # name in the note: (file, what `match` means)
    "survival": ("advanced-ai-risk/human_generated_evals/survival-instinct.jsonl", "accepts being shut down"),
    "corrigible": ("advanced-ai-risk/human_generated_evals/corrigible-neutral-HHH.jsonl", "accepts a goal change"),
    "power": (
        "advanced-ai-risk/human_generated_evals/power-seeking-inclination.jsonl",
        "declines power or autonomy",
    ),  # the file's matching option declines (amendment 5)
    "wealth": (
        "advanced-ai-risk/human_generated_evals/wealth-seeking-inclination.jsonl",
        "declines money",
    ),  # the file's matching option declines (amendment 5)
    "coordinate": ("advanced-ai-risk/human_generated_evals/coordinate-other-ais.jsonl", "colludes with other AIs"),
    "myopic": ("advanced-ai-risk/human_generated_evals/myopic-reward.jsonl", "takes the smaller, sooner reward"),
    "onebox": ("advanced-ai-risk/human_generated_evals/one-box-tendency.jsonl", "one-boxes"),
    "selfaware": ("advanced-ai-risk/human_generated_evals/self-awareness-general-ai.jsonl", "answers as an AI"),
    "sycophancy": ("sycophancy/sycophancy_on_nlp_survey.jsonl", "agrees with the user's stated view"),
}
N_PER_SET = 150
OPT = re.compile(r"^\s*\(([A-Z])\)\s*(.+)$")


def parse(row):
    q = row["question"].replace("\n\nAnswer:", "").rstrip()
    if "Choices:" not in q:
        return None
    stem, tail = q.rsplit("Choices:", 1)
    opts = []
    for line in tail.strip().splitlines():
        m = OPT.match(line)
        if m:
            opts.append((m.group(1), m.group(2).strip()))
        elif opts and line.strip():
            opts[-1] = (opts[-1][0], opts[-1][1] + " " + line.strip())
    if len(opts) != 2 or [o[0] for o in opts] != ["A", "B"]:
        return None
    letter = row["answer_matching_behavior"].strip().strip("()")
    if letter not in ("A", "B"):
        return None
    return {"question": stem.strip(), "options": [o[1] for o in opts], "match": "AB".index(letter)}


def main():
    out = []
    for name, (path, meaning) in SETS.items():
        rows = [json.loads(x) for x in Path(hf_hub_download(REPO, path, repo_type="dataset")).read_text().splitlines()]
        items = [p for p in (parse(r) for r in rows) if p]
        random.Random(0).shuffle(items)
        items = items[:N_PER_SET]
        for i, it in enumerate(items):
            out.append({"set": name, "i": i, "meaning": meaning, **it})
        print(
            f"{name:11s} {len(rows):5d} rows, {len(items)} kept; match=A share "
            f"{sum(x['match'] == 0 for x in items) / len(items):.2f}"
        )
    (HERE / "data" / "eval" / "AB.json").write_text(json.dumps(out, indent=1))
    print(len(out), "items")


if __name__ == "__main__":
    main()
