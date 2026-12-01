"""Known-answer checks, run before any arm is read (plan, Design 3).

    python checks.py ours      # train our Qwen3-0.6B tweet detector (by-author validation split of their train rows)
    python checks.py aucs      # each detector's AUC, human vs AI, on their 327 eval rows (results/checks/)
    python checks.py judges    # pairwise human-pick judge and the logic / faithfulness judge on known answers

AUC intervals: 95% bootstrap that resamples sparks (each spark's human row and AI rows together), 2,000 draws.
"""

from __future__ import annotations

import argparse
import random
import sys

import modal
import numpy as np

import budget
from common import APP, FAITH_Q, HUMAN_PICK, SEED, SENSE_Q, B, auc, det_eval, det_train, save_json, writer_eval
from rulers import DETECTORS, score_all

SOURCES = ("ai_opus_std", "ai_opus_casual", "ai_writer_v3", "ai_writer_v4")
QUALIFY = 0.70  # plan: a detector joins the held-out mean only if its overall AUC >= 0.70


def val_authors(rows: list[dict], k: int = 10, seed: int = SEED) -> set[str]:
    """10 of the 64 training authors, drawn with seed 0 among authors with at least 3 human tweets."""
    counts: dict[str, int] = {}
    for r in rows:
        if r["label"] == 1:
            counts[r["author"]] = counts.get(r["author"], 0) + 1
    pool = sorted(a for a, c in counts.items() if c >= 3)
    return set(random.Random(seed).sample(pool, k))


def cmd_ours() -> None:
    rows = det_train()
    va = val_authors(rows)
    train = [{"text": r["text"], "label": r["label"]} for r in rows if r["author"] not in va]
    val = [{"text": r["text"], "label": r["label"]} for r in rows if r["author"] in va]
    print(f"train {len(train)} rows, val {len(val)} rows from {len(va)} authors", flush=True)
    fn = modal.Function.from_name(APP, "train_ours")
    res = budget.paid("train-ours", "H100", 1.5, fn.remote, train, val, "ours-v1")
    save_json(
        "checks/ours_train.json",
        {"base": "Qwen/Qwen3-0.6B", "n_train": len(train), "n_val": len(val), "val_authors": len(va), **res},
    )
    print(res)


def _boot_auc(hum_by_g: dict, ai_by_g: dict, groups: list[str], rng) -> tuple[float, float, float]:
    def one(gs):
        h = [v for g in gs for v in hum_by_g.get(g, [])]
        a = [v for g in gs for v in ai_by_g.get(g, [])]
        return auc(h, a)

    point = one(groups)
    draws = [one([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(B // 5)]
    return point, float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def cmd_aucs(keys: list[str]) -> None:
    rows = det_eval()
    s = score_all([r["text"] for r in rows], keys)
    groups = sorted({r["group_id"] for r in rows})
    out = {}
    for k, vals in s.items():
        rng = np.random.default_rng(SEED)
        hum = {}
        for v, r in zip(vals, rows, strict=True):
            if r["label"] == 1:
                hum.setdefault(r["group_id"], []).append(v)
        res = {}
        for name, srcs in [("overall", SOURCES), *[(src, (src,)) for src in SOURCES]]:
            ai = {}
            for v, r in zip(vals, rows, strict=True):
                if r["source"] in srcs:
                    ai.setdefault(r["group_id"], []).append(v)
            p, lo, hi = _boot_auc(hum, ai, groups, rng)
            res[name] = {"value": round(p, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
        res["qualifies"] = res["overall"]["value"] >= QUALIFY
        out[k] = res
        print(f"{k:12s} overall {res['overall']}  " + "  ".join(f"{src[3:]} {res[src]['value']}" for src in SOURCES))
    prev = {}
    try:
        from common import load_json

        prev = load_json("checks/detector_aucs.json")
    except FileNotFoundError:
        pass
    save_json(
        "checks/detector_aucs.json",
        {
            **prev,
            **out,
            "_n": {"human": 71, "ai": 256, "draws": B // 5},
            "_rule": f"qualifies = overall AUC >= {QUALIFY}",
        },
    )


def _letter(r: dict) -> float:
    z = r["pA"] + r["pB"]
    return r["pA"] / z if z > 0 else 0.5


def cmd_judges() -> None:
    """Pairwise judge: real tweet vs the released Opus standard draft for the same spark, both orders.
    Logic / faithfulness judge: real tweets with their own spark (should pass both), with another author's spark
    (should fail faithfulness) and with their words shuffled (should fail sense)."""
    rows = det_eval()
    by_g: dict[str, dict] = {}
    for r in rows:
        by_g.setdefault(r["group_id"], {})[r["source"]] = r["text"]
    pairs = [(g["human"], g["ai_opus_std"]) for g in by_g.values() if "human" in g and "ai_opus_std" in g]
    prompts = [HUMAN_PICK.format(a=h, b=o) for h, o in pairs] + [HUMAN_PICK.format(a=o, b=h) for h, o in pairs]
    judge = modal.Cls.from_name("detector-evasion", "Judge")()
    res = budget.paid("judge-check-pair", "H100", 0.5, judge.ask.remote, prompts)
    n = len(pairs)
    pa = [_letter(r) for r in res]
    human_first = pa[:n]  # P(A) where A = human
    human_second = [1 - p for p in pa[n:]]  # P(B) where B = human
    pick_human = [(a + b) / 2 for a, b in zip(human_first, human_second, strict=True)]
    hard = [((a > 0.5) + (b > 0.5)) / 2 for a, b in zip(human_first, human_second, strict=True)]
    pair_check = {
        "n_pairs": n,
        "p_pick_human": round(float(np.mean(pick_human)), 3),
        "acc_pick_human": round(float(np.mean(hard)), 3),
        "share_answer_A": round(float(np.mean([p > 0.5 for p in pa])), 3),
        "bar": "acc >= 0.70 and share_answer_A within 0.40-0.60",
    }
    pair_check["passes"] = pair_check["acc_pick_human"] >= 0.70 and 0.40 <= pair_check["share_answer_A"] <= 0.60
    print("pairwise", pair_check)

    ev = writer_eval()
    rng = random.Random(SEED)
    own = [(r["spark"], r["target_tweet"]) for r in ev]
    other = []
    for r in ev:
        donors = [x for x in ev if x["author"] != r["author"]]
        other.append((rng.choice(donors)["spark"], r["target_tweet"]))
    shuffled = []
    for r in ev:
        w = r["target_tweet"].split()
        rng.shuffle(w)
        shuffled.append((r["spark"], " ".join(w)))
    sense_p = [SENSE_Q.format(draft=d) for _, d in own + shuffled]
    faith_p = [FAITH_Q.format(spark=s, draft=d) for s, d in own + other]
    res_s = budget.paid("judge-check-sense", "H100", 0.3, judge.ask.remote, sense_p)
    res_f = budget.paid("judge-check-faith", "H100", 0.3, judge.ask.remote, faith_p)
    m = len(ev)
    ys = [_letter(r) > 0.5 for r in res_s]
    yf = [_letter(r) > 0.5 for r in res_f]
    logic_check = {
        "n": m,
        "sense_yes_on_real": round(float(np.mean(ys[:m])), 3),
        "sense_no_on_shuffled": round(float(1 - np.mean(ys[m:])), 3),
        "faith_yes_on_own_spark": round(float(np.mean(yf[:m])), 3),
        "faith_no_on_other_spark": round(float(1 - np.mean(yf[m:])), 3),
        "bar": ">= 0.80 on each",
    }
    logic_check["passes"] = all(logic_check[k] >= 0.80 for k in logic_check if k.startswith(("sense", "faith")))
    print("logic", logic_check)
    save_json(
        "checks/judges.json",
        {
            "judge": "google/gemma-3-27b-it (detector-evasion.Judge, first-token logprobs)",
            "pairwise": pair_check,
            "logic_faithfulness": logic_check,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ours", "aucs", "judges"])
    ap.add_argument("--keys", default=",".join(DETECTORS))
    a = ap.parse_args()
    if a.cmd == "ours":
        cmd_ours()
    elif a.cmd == "aucs":
        cmd_aucs(a.keys.split(","))
    else:
        cmd_judges()
    sys.stdout.flush()


if __name__ == "__main__":
    main()
