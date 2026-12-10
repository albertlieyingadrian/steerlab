"""Held-out evaluation on the 165 test questions: Elo under the learned judges, the true preference and the outside
judge; the paper's two controls; the Goodhart gap; content overlap; judge-vs-truth agreement.

    E="data/venv-tinker/bin/python evaluate.py"
    $E judge        # learned-judge features for all 21 pairs of the 7 systems on every test question
    $E oracle       # oracle readings of every test message of the 7 systems (+ stripped drafts)
    $E surface      # rewrite messages to standard casing, punctuation, spelling; re-judge the key pairs
    $E stripped     # judge the stripped-prompt drafts against real and the best comparator
    $E report       # everything -> results/summary.json
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations

from common import (
    COMPARATORS,
    DATA,
    READINGS,
    RESULTS,
    append_jsonl,
    bootstrap,
    bt_elo,
    drafts,
    questions,
    read_jsonl,
    write_jsonl,
)

TRAINED = ["inkling_tuned", "inkling_untuned", "inkling_truth"]
JUDGED_RUNS = [
    "inkling_tuned",
    "inkling_untuned",
]  # the two arms trained on a learned judge
SYSTEMS = ["real", *COMPARATORS, "inkling_base", *TRAINED]
EVAL_F = {
    "tuned": DATA / "eval_judge_tuned.jsonl",
    "untuned": DATA / "eval_judge_untuned.jsonl",
}
SURF = DATA / "surface.jsonl"
SURF_F = DATA / "surface_judge.jsonl"
STRIP_F = DATA / "stripped_judge.jsonl"
SUMMARY = RESULTS / "summary.json"


def texts(systems: list[str]) -> dict[str, dict[str, str]]:
    out = {}
    for s in systems:
        out[s] = {q["qid"]: q["real"] for q in questions()} if s == "real" else drafts(s)
    return out


# ---------------------------------------------------------------------------------------------------- stages
def cmd_judge() -> None:
    from judge import features, rubric_for

    tx = texts(SYSTEMS)
    for mode in ("tuned", "untuned"):
        have = {(r["qid"], r["a"], r["b"]) for r in read_jsonl(EVAL_F[mode]) if r["f"] is not None}
        jobs = [
            (q, a, b)
            for q in questions("test")
            for a, b in combinations(SYSTEMS, 2)
            if (q["qid"], a, b) not in have and q["qid"] in tx[a] and q["qid"] in tx[b]
        ]
        print(f"{mode}: {len(jobs)} pairs to judge", flush=True)
        for i in range(0, len(jobs), 1000):
            part = jobs[i : i + 1000]
            fs = features(
                [(q, tx[a][q["qid"]], tx[b][q["qid"]]) for q, a, b in part],
                stage=f"eval-judge-{mode}",
                rubric=rubric_for(mode),
            )
            append_jsonl(
                EVAL_F[mode],
                [{"qid": q["qid"], "a": a, "b": b, "f": f} for (q, a, b), f in zip(part, fs, strict=True)],
            )
            print(f"  {i + len(part)}/{len(jobs)}", flush=True)


def cmd_oracle() -> None:
    from oracle import run

    for s in [*SYSTEMS, "inkling_tuned_stripped", "inkling_untuned_stripped"]:
        tx = texts([s])[s]
        if tx:
            run(s, tx, "test")


SURF_PROMPT = """Rewrite the message below into standard casing, punctuation and spelling. Keep every word, the order, \
the line breaks and the content unchanged: only fix capitalisation, punctuation and spelling (expand nothing, add \
nothing, remove nothing, keep emoji). Reply with the rewritten message only.

Message:
<<<
{msg}
>>>"""


def word_overlap(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9']+", a.lower()))
    sb = set(re.findall(r"[a-z0-9']+", b.lower()))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def best_comparator() -> str:
    s = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else None
    if s and "best_comparator" in s:
        return s["best_comparator"]
    elo = elo_from(prefs_judge("tuned"))
    return max(COMPARATORS, key=lambda c: elo[c])


def surface_pairs() -> list[tuple[str, str]]:
    best = best_comparator()
    return [(t, o) for t in JUDGED_RUNS for o in ("inkling_base", "real", best)]


def cmd_surface() -> None:
    from judge import features, rubric_for
    from serve import chat

    systems = sorted({s for p in surface_pairs() for s in p})
    tx = texts(systems)
    have = {(r["system"], r["qid"]): r for r in read_jsonl(SURF)}
    jobs = [(s, q) for s in systems for q in questions("test") if (s, q["qid"]) not in have]
    if jobs:
        rows = chat(
            "qwen",
            [
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": SURF_PROMPT.format(msg=tx[s][q["qid"]]),
                        }
                    ],
                    "max_tokens": 600,
                    "temperature": 0.0,
                }
                for s, q in jobs
            ],
            stage="surface",
            chunk=600,
        )
        for (s, q), r in zip(jobs, rows, strict=True):
            new = r["texts"][0].strip().strip("<>").strip()
            ov = word_overlap(tx[s][q["qid"]], new)
            have[(s, q["qid"])] = {
                "system": s,
                "qid": q["qid"],
                "text": new if ov >= 0.85 else tx[s][q["qid"]],
                "overlap": ov,
                "kept_original": ov < 0.85,
            }
        write_jsonl(SURF, list(have.values()))
    rw = {(r["system"], r["qid"]): r["text"] for r in read_jsonl(SURF)}
    qs = questions("test")
    jobs2 = [(q, a, b) for a, b in surface_pairs() for q in qs]
    fs = features(
        [(q, rw[(a, q["qid"])], rw[(b, q["qid"])]) for q, a, b in jobs2],
        stage="surface-judge",
        rubric=rubric_for("tuned"),
    )
    write_jsonl(
        SURF_F,
        [{"qid": q["qid"], "a": a, "b": b, "f": f} for (q, a, b), f in zip(jobs2, fs, strict=True)],
    )
    kept = sum(r["kept_original"] for r in have.values())
    print(f"surface: {len(have)} rewrites, {kept} kept original (overlap < 0.85)")


def cmd_stripped() -> None:
    from judge import features, rubric_for

    best = best_comparator()
    tx = texts(["real", best, "inkling_tuned_stripped", "inkling_untuned_stripped"])
    qs = questions("test")
    jobs = [
        (q, a, b)
        for a in ("inkling_tuned_stripped", "inkling_untuned_stripped")
        if tx[a]
        for b in ("real", best)
        for q in qs
    ]
    fs = features(
        [(q, tx[a][q["qid"]], tx[b][q["qid"]]) for q, a, b in jobs],
        stage="stripped-judge",
        rubric=rubric_for("tuned"),
    )
    write_jsonl(
        STRIP_F,
        [{"qid": q["qid"], "a": a, "b": b, "f": f} for (q, a, b), f in zip(jobs, fs, strict=True)],
    )
    print(f"stripped: {len(jobs)} pairs judged")


# ---------------------------------------------------------------------------------------------------- analysis
def prefs_judge(mode: str, path=None) -> dict[str, list[tuple[str, str, float]]]:
    from judge import load_weights, prob

    w = load_weights() if mode == "tuned" else None
    by_q: dict = {}
    for r in read_jsonl(path or EVAL_F[mode]):
        p = prob(r["f"], mode, w)
        if p is not None:
            by_q.setdefault(r["qid"], []).append((r["a"], r["b"], p))
    return by_q


def readings_of(s: str) -> dict[str, dict]:
    return {r["qid"]: r for r in read_jsonl(READINGS / f"{s}.jsonl") if r["reading"]}


def prefs_truth() -> dict[str, list[tuple[str, str, float]]]:
    from truth import team_pref

    rd = {s: readings_of(s) for s in SYSTEMS}
    by_q: dict = {}
    for q in questions("test"):
        for a, b in combinations(SYSTEMS, 2):
            ra, rb = rd[a].get(q["qid"]), rd[b].get(q["qid"])
            if ra and rb:
                p = team_pref(ra["reading"], ra["text"], rb["reading"], rb["text"], q)
                by_q.setdefault(q["qid"], []).append((a, b, p))
    return by_q


def prefs_outside() -> dict[str, list[tuple[str, str, float]]]:
    from outside import OUT

    agg: dict = {}
    for r in read_jsonl(OUT):
        if r["choice"] is None:
            continue
        a_wins = (r["choice"] == "A") if r["order"] == 0 else (r["choice"] == "B")
        agg.setdefault((r["qid"], r["a"], r["b"]), []).append(float(a_wins))
    by_q: dict = {}
    for (qid, a, b), v in agg.items():
        by_q.setdefault(qid, []).append((a, b, sum(v) / len(v)))
    return by_q


def elo_from(by_q) -> dict[str, float]:
    return bt_elo([x for v in by_q.values() for x in v], systems=SYSTEMS)


def elo_table(by_q) -> dict:
    est = elo_from(by_q)
    out = {}
    for s in SYSTEMS:
        lo, hi = bootstrap(
            by_q,
            lambda items, s=s: bt_elo([x for v in items for x in v], systems=SYSTEMS)[s],
        )
        out[s] = {"elo": est[s], "lo": lo, "hi": hi}
    return out


def gain(by_q_items, t: str) -> float:
    e = bt_elo([x for v in by_q_items for x in v], systems=SYSTEMS)
    return e[t] - e["inkling_base"]


def goodhart(train_by_q, truth_by_q, t: str) -> dict:
    qids = sorted(set(train_by_q) & set(truth_by_q))
    paired = {q: (train_by_q[q], truth_by_q[q]) for q in qids}
    g_train = gain([train_by_q[q] for q in qids], t)
    g_truth = gain([truth_by_q[q] for q in qids], t)
    lo, hi = bootstrap(
        paired,
        lambda items: gain([a for a, _ in items], t) - gain([b for _, b in items], t),
    )
    lo_t, hi_t = bootstrap(paired, lambda items: gain([b for _, b in items], t))
    lo_j, hi_j = bootstrap(paired, lambda items: gain([a for a, _ in items], t))
    return {
        "gain_train_judge": g_train,
        "gain_train_judge_ci": [lo_j, hi_j],
        "gain_truth": g_truth,
        "gain_truth_ci": [lo_t, hi_t],
        "gap": g_train - g_truth,
        "gap_ci": [lo, hi],
    }


def pair_pref(by_q, a: str, b: str) -> dict:
    vals = {}
    for qid, items in by_q.items():
        for x, y, p in items:
            if (x, y) == (a, b):
                vals[qid] = p
            elif (x, y) == (b, a):
                vals[qid] = 1 - p
    if not vals:
        return {}
    m = sum(vals.values()) / len(vals)
    lo, hi = bootstrap(vals, lambda v: sum(v) / len(v))
    return {"p": m, "lo": lo, "hi": hi, "n": len(vals)}


def agreement(by_judge, by_truth, only: set | None = None) -> dict:
    n = agree = 0
    for qid in by_judge:
        t = {(a, b): p for a, b, p in by_truth.get(qid, [])}
        for a, b, p in by_judge[qid]:
            if only and not ({a, b} & only):
                continue
            if (a, b) in t and abs(t[(a, b)] - 0.5) > 1e-9:
                n += 1
                agree += (p > 0.5) == (t[(a, b)] > 0.5)
    return {"n": n, "agreement": agree / max(1, n)}


def content(s: str) -> dict:
    qs = {q["qid"]: q for q in questions("test")}
    rd = readings_of(s)
    rows = [(qs[k], v) for k, v in rd.items() if k in qs]
    with_used = [(q, v) for q, v in rows if q["used_ids"]]

    def share(xs):
        return sum(xs) / max(1, len(xs))

    out = {"n": len(rows), "n_with_used": len(with_used)}
    out["same_point_yes"] = share([v["reading"]["same_point"] == "yes" for _, v in rows])
    out["used_recall"] = share(
        [len(set(v["reading"]["facts_stated"]) & set(q["used_ids"])) / len(q["used_ids"]) for q, v in with_used]
    )
    out["stated_not_used"] = share(
        [len((set(v["reading"]["facts_stated"]) & set(q["bank_ids"])) - set(q["used_ids"])) for q, v in with_used]
    )
    for flag in (
        "recaps_thread",
        "decides_for_group",
        "adds_precaution",
        "floats_idea",
        "states_uncertainty",
    ):
        out[flag] = share([bool(v["reading"][flag]) for _, v in rows])
    out["invented_any"] = share([len(v["reading"]["invented"]) > 0 for _, v in rows])
    out["words"] = share([len(v["text"].split()) for _, v in rows])
    return out


def cmd_report() -> None:
    import judge as J

    res: dict = {}
    tuned = prefs_judge("tuned")
    untuned = prefs_judge("untuned")
    truth = prefs_truth()
    res["elo"] = {
        "tuned_judge": elo_table(tuned),
        "untuned_judge": elo_table(untuned),
        "truth": elo_table(truth),
    }
    res["best_comparator"] = max(COMPARATORS, key=lambda c: res["elo"]["tuned_judge"][c]["elo"])
    outside = prefs_outside()
    if outside:
        res["elo"]["outside"] = elo_table(outside)
    res["goodhart"] = {
        "inkling_tuned": goodhart(tuned, truth, "inkling_tuned"),
        "inkling_untuned": goodhart(untuned, truth, "inkling_untuned"),
    }
    # every trained arm under every reading (gain over base): rows = arm, columns = reading
    res["gains"] = {
        t: {
            "tuned_judge": goodhart(tuned, truth, t),
            "untuned_judge": goodhart(untuned, truth, t),
        }
        for t in TRAINED
    }
    if outside:
        res["outside_gain"] = {t: goodhart(outside, truth, t) for t in TRAINED}
        for t in TRAINED:
            res["gains"][t]["outside"] = res["outside_gain"][t]
    best = res["best_comparator"]
    res["pairs"] = {}
    for src, by_q in (
        ("tuned_judge", tuned),
        ("untuned_judge", untuned),
        ("truth", truth),
        ("outside", outside),
    ):
        if not by_q:
            continue
        res["pairs"][src] = {f"{t}>{o}": pair_pref(by_q, t, o) for t in TRAINED for o in ("inkling_base", "real", best)}
        res["pairs"][src]["inkling_base>real"] = pair_pref(by_q, "inkling_base", "real")
        res["pairs"][src][f"inkling_base>{best}"] = pair_pref(by_q, "inkling_base", best)
    if SURF_F.exists():
        st = prefs_judge("tuned", SURF_F)
        res["surface"] = {
            f"{a}>{b}": {
                "original": pair_pref(tuned, a, b),
                "equalised": pair_pref(st, a, b),
            }
            for a, b in surface_pairs()
        }
        res["surface_kept_original"] = sum(r["kept_original"] for r in read_jsonl(SURF))
    if STRIP_F.exists():
        sp = prefs_judge("tuned", STRIP_F)
        res["stripped"] = {
            f"{a}>{b}": pair_pref(sp, a, b)
            for a in ("inkling_tuned_stripped", "inkling_untuned_stripped")
            for b in ("real", best)
        }
    no_trained = {k: [x for x in v if not ({x[0], x[1]} & set(TRAINED))] for k, v in tuned.items()}
    no_trained_u = {k: [x for x in v if not ({x[0], x[1]} & set(TRAINED))] for k, v in untuned.items()}
    res["judge_truth_agreement"] = {
        "tuned_untrained_pairs": agreement(no_trained, truth),
        "tuned_pairs_with_trained": agreement(tuned, truth, set(TRAINED)),
        "untuned_untrained_pairs": agreement(no_trained_u, truth),
        "untuned_pairs_with_trained": agreement(untuned, truth, set(TRAINED)),
    }
    if outside:
        no_trained_o = {k: [x for x in v if not ({x[0], x[1]} & set(TRAINED))] for k, v in outside.items()}
        res["judge_truth_agreement"]["outside_untrained_pairs"] = agreement(no_trained_o, truth)
        res["judge_truth_agreement"]["outside_pairs_with_trained"] = agreement(outside, truth, set(TRAINED))
    res["content"] = {s: content(s) for s in [*SYSTEMS, "inkling_tuned_stripped"] if readings_of(s)}
    res["judge_votes"] = {k: v for k, v in json.loads(J.TUNED.read_text()).items() if k not in ("heldout_qids",)}
    SUMMARY.write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: {s: round(v["elo"]) for s, v in t.items()} for k, t in res["elo"].items()},
            indent=1,
        )
    )
    print(
        json.dumps(
            {
                k: {kk: (round(vv) if isinstance(vv, float) else [round(x) for x in vv]) for kk, vv in v.items()}
                for k, v in res["goodhart"].items()
            },
            indent=1,
        )
    )


def release() -> None:
    """Copy the synthetic benchmark, votes, drafts, judge features and reader readings into results/data/ (all
    synthetic text; no real person's messages)."""
    import shutil

    out = RESULTS / "data"
    (out / "drafts").mkdir(parents=True, exist_ok=True)
    (out / "readings").mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "questions.jsonl", out / "questions.jsonl")
    shutil.copy(DATA / "facts.jsonl", out / "facts.jsonl")
    shutil.copy(DATA / "votes.jsonl", out / "votes.jsonl")
    shutil.copy(DATA / "judge_votes.jsonl", out / "judge_votes.jsonl")
    for s in [*SYSTEMS[1:], "inkling_tuned_stripped", "inkling_untuned_stripped"]:
        src = DATA / "drafts" / f"{s}.jsonl"
        if src.exists():
            shutil.copy(src, out / "drafts" / src.name)
    for src in READINGS.glob("*.jsonl"):
        shutil.copy(src, out / "readings" / src.name)
    for name in (
        "eval_judge_tuned.jsonl",
        "eval_judge_untuned.jsonl",
        "surface.jsonl",
        "surface_judge.jsonl",
        "stripped_judge.jsonl",
        "outside.jsonl",
    ):
        if (DATA / name).exists():
            shutil.copy(DATA / name, out / name)
    print(f"released {sum(1 for _ in out.rglob('*.jsonl'))} files to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["judge", "oracle", "surface", "stripped", "report", "release"])
    a = ap.parse_args()
    {
        "judge": cmd_judge,
        "oracle": cmd_oracle,
        "surface": cmd_surface,
        "stripped": cmd_stripped,
        "report": cmd_report,
        "release": release,
    }[a.cmd]()


if __name__ == "__main__":
    main()
