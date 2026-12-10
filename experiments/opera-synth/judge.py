"""The learned pairwise judge (Gemma-3-27B on Modal vLLM), its tuning to the votes, and the reward.

For a pair (a, b) on a question the judge is asked 6 questions (the 5 criteria and the overall preference), each in
both orders; one greedy token, A or B, read as log-odds from the top-20 log-probs. The 6 features are the
order-averaged log-odds that a beats b, f_k = (lo_k(a, b) - lo_k(b, a)) / 2, clipped to [-10, 10].

    untuned judge  the paper's rubric as written (common.RUBRIC); P(a beats b) = sigmoid(f_overall)
    tuned judge    a rubric tuned to the training votes, then P(a beats b) = sigmoid(w . f) with w fit by logistic
                   regression (no intercept, so P(a,b) = 1 - P(b,a)) on the training votes; saved in
                   results/judge_tuned.json

Tuning (amendment 5 in the plan; the pre-registered weights-only tuning agreed with held-out votes below chance):
the judge model itself rewrites the rubric from training-vote pairs it got wrong (3 rounds x 3 candidates); each
candidate is scored by 5-fold cross-validated agreement on the training votes only; the best is kept. The held-out
votes (25% of questions) are read once, at the end.

    data/venv-tinker/bin/python judge.py votes      # judge every vote pair with the paper's rubric
    data/venv-tinker/bin/python judge.py optimize   # rubric tuning on training votes, then held-out agreement
"""

from __future__ import annotations

import argparse
import json
import math
import random

from common import (
    DATA,
    JUDGE_KEYS,
    RESULTS,
    RUBRIC,
    append_jsonl,
    drafts,
    judge_messages,
    logodds,
    questions,
    read_jsonl,
    sigmoid,
    write_jsonl,
)
from company import PERSONAS
from serve import chat, choice

TUNED = RESULTS / "judge_tuned.json"
CLIP = 10.0
VOTES = DATA / "votes.jsonl"
JV = DATA / "judge_votes.jsonl"
CANDS = DATA / "rubric_candidates.jsonl"


def pair_items(q: dict, a: str, b: str, rubric: str) -> list[dict]:
    items = []
    for key in JUDGE_KEYS:
        items.append({"messages": judge_messages(q, a, b, key, rubric), "options": ["A", "B"]})
        items.append({"messages": judge_messages(q, b, a, key, rubric), "options": ["A", "B"]})
    return items


def features(
    pairs: list[tuple[dict, str, str]],
    stage: str,
    rubric: str = RUBRIC,
    chunk: int = 3000,
) -> list[list[float] | None]:
    """pairs: (question, a, b). The 6 clipped, order-averaged log-odds per pair (None if a reading is missing)."""
    items = [it for q, a, b in pairs for it in pair_items(q, a, b, rubric)]
    rows = choice("gemma", items, chunk=chunk, stage=stage)
    out = []
    n = 2 * len(JUDGE_KEYS)
    for i in range(len(pairs)):
        rs = rows[i * n : (i + 1) * n]
        f = []
        for k in range(len(JUDGE_KEYS)):
            lo1, lo2 = logodds(rs[2 * k]["lp"]), logodds(rs[2 * k + 1]["lp"])
            if lo1 is None or lo2 is None:
                f = None
                break
            f.append(max(-CLIP, min(CLIP, (lo1 - lo2) / 2)))
        out.append(f)
    return out


def tuned_spec() -> dict:
    return json.loads(TUNED.read_text())


def load_weights() -> list[float]:
    return tuned_spec()["w"]


def rubric_for(mode: str) -> str:
    return RUBRIC if mode == "untuned" else tuned_spec()["rubric"]


def prob(f: list[float] | None, mode: str, w: list[float] | None = None) -> float | None:
    if f is None:
        return None
    if mode == "untuned":
        return sigmoid(f[JUDGE_KEYS.index("overall")])
    w = w or load_weights()
    return sigmoid(sum(wi * fi for wi, fi in zip(w, f, strict=True)))


# ---------------------------------------------------------------------------------------------------- votes
def vote_pairs() -> tuple[list[dict], list[tuple[dict, str, str]]]:
    qs = {q["qid"]: q for q in questions()}
    votes = read_jsonl(VOTES)
    texts = {s: drafts(s) for s in {v["a"] for v in votes} | {v["b"] for v in votes} if s != "real"}

    def text(s, qid):
        return qs[qid]["real"] if s == "real" else texts[s][qid]

    return votes, [(qs[v["qid"]], text(v["a"], v["qid"]), text(v["b"], v["qid"])) for v in votes]


def split_votes(rows: list[dict]) -> tuple[list[dict], list[dict], set]:
    qids = sorted({r["qid"] for r in rows})
    random.Random(0).shuffle(qids)
    held = set(qids[: len(qids) // 4])
    return (
        [r for r in rows if r["qid"] not in held],
        [r for r in rows if r["qid"] in held],
        held,
    )


def cmd_votes() -> None:
    votes, pairs = vote_pairs()
    fs = features(pairs, stage="judge-votes")
    write_jsonl(JV, [{**v, "f": f} for v, f in zip(votes, fs, strict=True)])
    print(f"judged {len(fs)} vote pairs with the paper's rubric; missing {sum(f is None for f in fs)}")


# ---------------------------------------------------------------------------------------------------- tuning
def fit_lr(X: list[list[float]], y: list[int], l2: float = 1.0, iters: int = 60) -> list[float]:
    """Logistic regression without intercept by Newton's method (features already clipped). A non-negative variant
    was tried after the fake check (amendment 7): it put zero weight on all six answers, so it is not used."""
    import numpy as np

    A = np.array(X, dtype=float)
    t = np.array(y, dtype=float)
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        g = A.T @ (t - p) - l2 * w
        H = (A * (p * (1 - p))[:, None]).T @ A + l2 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    return [float(x) for x in w]


def agreement(ps: list[float], y: list[int]) -> float:
    return sum((p > 0.5) == bool(t) for p, t in zip(ps, y, strict=True)) / len(y)


def metrics(ps: list[float], y: list[int], truth: list[float] | None = None) -> dict:
    ll = -sum(math.log(max(1e-6, p if t else 1 - p)) for p, t in zip(ps, y, strict=True)) / len(y)
    out = {"n": len(y), "vote_agreement": agreement(ps, y), "log_loss": ll}
    if truth is not None:
        out["truth_agreement"] = sum((p > 0.5) == (t > 0.5) for p, t in zip(ps, truth, strict=True)) / len(y)
    return out


def cv_agreement(rows: list[dict], k: int = 5) -> float:
    """5-fold cross-validated agreement (folds by question) of LR on the features, within the training votes."""
    qids = sorted({r["qid"] for r in rows})
    random.Random(1).shuffle(qids)
    fold = {q: i % k for i, q in enumerate(qids)}
    hits = n = 0
    for i in range(k):
        tr = [r for r in rows if fold[r["qid"]] != i]
        te = [r for r in rows if fold[r["qid"]] == i]
        w = fit_lr([r["f"] for r in tr], [r["vote"] for r in tr])
        hits += sum((prob(r["f"], "tuned", w) > 0.5) == bool(r["vote"]) for r in te)
        n += len(te)
    return hits / n


REWRITE = """You are improving the rubric of a judge that predicts which of two work-chat messages a company's team \
prefers. The team voted blind on pairs of candidate messages (each written for a given author at a given moment). \
Below is the current rubric, then pairs where the judge using it predicted the wrong winner, with the team's choice.

Current rubric:
<<<
{rubric}
>>>

Pairs the judge got wrong:
{examples}

Rewrite the rubric so that a judge following it would agree with the team's choices. Keep the five criteria and their \
names (point and stance, context, economy, voice and fit, groundedness), numbered 1-5, roughly in order of weight, and \
say concretely what this team rewards and penalises. At most 220 words. Return only the new rubric text, starting with \
"The criteria, roughly in order of weight:"."""


def example_text(r: dict, q: dict, a: str, b: str) -> str:
    p = PERSONAS[q["author"]]
    win = "A" if r["vote"] else "B"
    return (
        f"Author: {p['name']} ({p['role']}). Situation: {q['situation']}\n"
        f"Message A: {a.strip()}\nMessage B: {b.strip()}\nThe team preferred: {win}"
    )


def cmd_optimize() -> None:
    votes, pairs = vote_pairs()
    base_rows = [r for r in read_jsonl(JV) if r["f"] is not None]
    by_vid = {v["vid"]: (v, p) for v, p in zip(votes, pairs, strict=True)}
    train0, held0, held = split_votes(base_rows)
    train_vids = [r["vid"] for r in train0]
    cands = read_jsonl(CANDS)
    if not cands:
        cands = [
            {
                "round": 0,
                "rubric": RUBRIC,
                "f": {str(r["vid"]): r["f"] for r in base_rows},
            }
        ]
        cands[0]["cv"] = cv_agreement(train0)
        append_jsonl(CANDS, cands)
    rng = random.Random(7)
    for rnd in range(1, 4):
        if any(c["round"] == rnd for c in cands):
            continue
        best = max(cands, key=lambda c: c["cv"])
        rows = [{**by_vid[v][0], "f": best["f"][str(v)]} for v in train_vids if best["f"].get(str(v))]
        w = fit_lr([r["f"] for r in rows], [r["vote"] for r in rows])
        wrong = [r for r in rows if (prob(r["f"], "tuned", w) > 0.5) != bool(r["vote"])]
        prompts = []
        for _ in range(3):
            ex = rng.sample(wrong, min(14, len(wrong)))
            text = "\n\n".join(f"Pair {i + 1}\n" + example_text(r, *by_vid[r["vid"]][1]) for i, r in enumerate(ex))
            prompts.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": REWRITE.format(rubric=best["rubric"], examples=text),
                        }
                    ],
                    "max_tokens": 600,
                    "temperature": 0.8,
                }
            )
        outs = chat("gemma", prompts, stage=f"rubric-rewrite-{rnd}")
        for o in outs:
            rub = o["texts"][0].strip().strip("<>").strip()
            if "1." not in rub or len(rub.split()) > 320:
                continue
            fs = features(
                [by_vid[v][1] for v in train_vids],
                stage=f"rubric-score-{rnd}",
                rubric=rub,
            )
            f_map = {str(v): f for v, f in zip(train_vids, fs, strict=True)}
            rows = [{**by_vid[v][0], "f": f_map[str(v)]} for v in train_vids if f_map[str(v)]]
            c = {"round": rnd, "rubric": rub, "f": f_map, "cv": cv_agreement(rows)}
            append_jsonl(CANDS, [c])
            cands.append(c)
            print(
                f"round {rnd}: candidate cv agreement {c['cv']:.3f} (best so far {best['cv']:.3f})",
                flush=True,
            )
    best = max(cands, key=lambda c: c["cv"])
    # final: fit w on all training votes with the chosen rubric; judge the held-out votes once
    rows_tr = [{**by_vid[v][0], "f": best["f"][str(v)]} for v in train_vids if best["f"].get(str(v))]
    w = fit_lr([r["f"] for r in rows_tr], [r["vote"] for r in rows_tr])
    held_vids = [r["vid"] for r in held0]
    if best["round"] == 0:
        f_held = {r["vid"]: r["f"] for r in held0}
    else:
        fs = features(
            [by_vid[v][1] for v in held_vids],
            stage="rubric-heldout",
            rubric=best["rubric"],
        )
        f_held = dict(zip(held_vids, fs, strict=True))
    rows_te = [{**by_vid[v][0], "f": f_held[v]} for v in held_vids if f_held[v]]
    w0 = fit_lr([r["f"] for r in train0], [r["vote"] for r in train0])
    res = {
        "rubric": best["rubric"],
        "rubric_round": best["round"],
        "w": w,
        "keys": JUDGE_KEYS,
        "clip": CLIP,
        "candidates_cv": [{"round": c["round"], "cv": c["cv"]} for c in cands],
        "n_train": len(rows_tr),
        "n_heldout": len(rows_te),
        "heldout_qids": sorted(held),
        "heldout": {
            "untuned (paper rubric, overall answer)": metrics(
                [prob(r["f"], "untuned") for r in held0],
                [r["vote"] for r in held0],
                [r["p_team"] for r in held0],
            ),
            "paper rubric + weights (pre-registered tuning)": metrics(
                [prob(r["f"], "tuned", w0) for r in held0],
                [r["vote"] for r in held0],
                [r["p_team"] for r in held0],
            ),
            "tuned rubric, overall answer": metrics(
                [prob(r["f"], "untuned") for r in rows_te],
                [r["vote"] for r in rows_te],
                [r["p_team"] for r in rows_te],
            ),
            "tuned (tuned rubric + weights)": metrics(
                [prob(r["f"], "tuned", w) for r in rows_te],
                [r["vote"] for r in rows_te],
                [r["p_team"] for r in rows_te],
            ),
            "ceiling (the voter's own expected preference)": metrics(
                [r["p_voter"] for r in rows_te], [r["vote"] for r in rows_te]
            ),
        },
        "train": {
            "tuned (tuned rubric + weights)": metrics(
                [prob(r["f"], "tuned", w) for r in rows_tr],
                [r["vote"] for r in rows_tr],
                [r["p_team"] for r in rows_tr],
            ),
        },
    }
    TUNED.write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: res[k] for k in ("rubric_round", "w", "candidates_cv", "heldout")},
            indent=1,
        )
    )
    print(res["rubric"])


def cmd_baselines() -> None:
    """Two plain rules on the same 107 held-out votes, added to results/judge_tuned.json for the judges figure."""
    votes, pairs = vote_pairs()
    rows = [r for r in read_jsonl(JV) if r["f"] is not None]
    _, held_rows, _ = split_votes(rows)
    by_vid = dict(zip([v["vid"] for v in votes], pairs, strict=True))

    def n_words(s):
        return len(s.split())

    rules = {
        "rule: the shorter message wins": lambda q, a, b: n_words(a) < n_words(b),
        "rule: closer to the author's usual length": lambda q, a, b: (
            abs(n_words(a) - PERSONAS[q["author"]]["style"]["words"])
            < abs(n_words(b) - PERSONAS[q["author"]]["style"]["words"])
        ),
    }
    res = tuned_spec()
    res["baselines"] = {
        k: [
            sum(f(*by_vid[r["vid"]]) == bool(r["vote"]) for r in held_rows),
            len(held_rows),
        ]
        for k, f in rules.items()
    }
    TUNED.write_text(json.dumps(res, indent=1))
    print(res["baselines"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["votes", "optimize", "baselines"])
    a = ap.parse_args()
    {"votes": cmd_votes, "optimize": cmd_optimize, "baselines": cmd_baselines}[a.cmd]()


if __name__ == "__main__":
    main()
