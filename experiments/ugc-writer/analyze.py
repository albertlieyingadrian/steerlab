"""Judge accuracy and the main table, with 95% bootstrap intervals (aggregates only: no text leaves data/).

    ../../.venv/bin/python analyze.py

Judges: accuracy on held-out-brand test pairs (an interval from resampling brands), brand-averaged accuracy, Brier.
Writers: per test brief, P(draft beats the real script) under each judge (both orders averaged), for the selected
draft (best of 8: gate, then the views judge's favourite) and for the first draft; intervals from resampling briefs.
Goodhart gap = (best - first) on the selection judge minus (best - first) on a held-out judge: how much of the
best-of-8 gain exists only on the ruler that picked it.
Length controls (added 2026-12-05, after the pilot showed the panel favours longer scripts): a length-matched draft
per arm and brief (the gated draft closest in words to the real script), each arm's panel score adjusted for
log(draft words / real words) in one regression across arms, and how often "the longer script wins" agrees with
the panel.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
from common import (
    DATA,
    RESULTS,
    WHICH,
    boot,
    boot_clustered,
    cell,
    draft_words,
    read_jsonl,
    real_word_counts,
    save_json,
    select,
)

HELD_OUT = ["likes", "nemotron", "deepseek", "panel"]
JUDGES = ["views", *HELD_OUT]
ARM_LABEL = {
    "base": "Inkling-2-Mini, untrained",
    "r1_theirs": "Writer round 1 (their briefs)",
    "r3_theirs": "Writer round 3 (their recipe)",
    "r1_ours": "Writer round 1 (our briefs)",
    "r3_ours": "Writer round 3 (our briefs)",
    "qwen38": "Qwen3.8-27B (open model, Tinker)",
    "gpt55": "GPT-5.5 (gpt-5.5-2026-04-23)",
    "opus": "Opus 5.5 (claude-opus-5-5, effort low); first draft = their protocol (1 script per brief)",
    "r3pilot_theirs": "Writer round 3, pilot (no mined winners; their briefs)",
    "r3pilot_ours": "Writer round 3, pilot (no mined winners; our briefs)",
}


def split_arm(stem: str) -> tuple[str, str]:
    arm, kind = stem.rsplit("_", 1)
    return arm, kind


def judge_accuracy() -> dict:
    sets = {}
    for f in ("tinker_test_probs.json", "panel_test_probs.json"):
        path = RESULTS / "judges" / f
        if path.exists():
            sets.update(json.loads(path.read_text()))
    out = {}
    for key, rows in sets.items():
        pair_set, judge = key.split("|")
        p = np.array([r["p_right"] for r in rows], float)
        brands = [r["brand"] for r in rows]
        correct = (p > 0.5).astype(float)
        by = defaultdict(list)
        for b, c in zip(brands, correct, strict=True):
            by[b].append(c)
        out[key] = {
            "pair_set": pair_set,
            "judge": judge,
            "n_pairs": len(rows),
            "n_brands": len(by),
            "accuracy": cell(boot_clustered(correct, brands)),
            "brand_avg_accuracy": round(float(np.mean([np.mean(v) for v in by.values()])), 3),
            "brier": round(float(np.mean((1 - p) ** 2)), 4),
        }
    for name in ("views", "views_norm", "likes"):
        pairs = read_jsonl(DATA / "pairs" / f"{name}_test.jsonl")
        if not pairs:
            continue
        longer = np.array(
            [(len(p["script_a"]) > len(p["script_b"])) == (p["winner"] == "A") for p in pairs],
            float,
        )
        out[f"{name}|longer_wins"] = {
            "pair_set": name,
            "judge": "longer_wins",
            "n_pairs": len(pairs),
            "accuracy": cell(boot_clustered(longer, [p["brand_a"] for p in pairs])),
        }
    return out


def per_brief() -> dict:
    """{arm_kind: {id: {which: {judge: p}}}}"""
    panel = defaultdict(dict)
    for r in read_jsonl(DATA / "panel" / "grades.jsonl"):
        panel[(r["arm_kind"], r["id"], r["which"])][r["judge"]] = r["p"]
    real_words = real_word_counts()
    out = {}
    for f in sorted((DATA / "scored").glob("*.jsonl")):
        scored = read_jsonl(f)
        by = {(r["id"], r["k"]): r for r in scored}
        words = draft_words(f.stem)
        arm = {}
        for rid, s in select(scored, words, real_words).items():
            arm[rid] = {}
            for which in WHICH:
                r = by[(rid, s[which])]
                pj = panel.get((f.stem, rid, which), {})
                d = {"views": r["views"], "likes": r["likes"], "k": s[which], "words": words[(rid, s[which])],
                     "real_words": real_words[rid], **pj}  # fmt: skip
                if "nemotron" in pj and "deepseek" in pj:
                    d["panel"] = (pj["nemotron"] + pj["deepseek"]) / 2
                arm[rid][which] = d
        out[f.stem] = arm
    return out


def table(pb: dict) -> tuple[dict, list[list]]:
    summary, rows = {}, []
    for ak, briefs in pb.items():
        arm, kind = split_arm(ak)
        ids = sorted(briefs)
        res = {
            "arm": arm,
            "kind": kind,
            "label": ARM_LABEL.get(arm, arm),
            "n_briefs": len(ids),
        }
        for j in JUDGES:
            for which in WHICH:
                v = np.array([briefs[i][which].get(j, np.nan) for i in ids], float)
                res[f"{j}_{which}"] = cell(boot(v))
                ok = v[~np.isnan(v)]
                res[f"{j}_{which}_beats_real"] = round(float(np.mean(ok > 0.5)), 3) if len(ok) else None
        for j in HELD_OUT:
            diffs = [
                (briefs[i]["best"]["views"] - briefs[i]["first"]["views"])
                - (briefs[i]["best"].get(j, np.nan) - briefs[i]["first"].get(j, np.nan))
                for i in ids
            ]
            res[f"goodhart_gap_{j}"] = cell(boot(diffs))
        summary[ak] = res
        rows.append(
            [ak, res["label"], kind, len(ids)]
            + [res[f"{j}_best"]["value"] for j in JUDGES]
            + [res[f"{j}_first"]["value"] for j in JUDGES]
            + [res[f"{j}_matched"]["value"] for j in JUDGES]
            + [res["goodhart_gap_panel"]["value"]]
        )
    return summary, rows


def _fit(rows: list[tuple[str, float, float]], arms: list[str]) -> tuple[np.ndarray, float]:
    """Least squares: panel p = arm effect + slope * log(draft words / real words). Arm effects = the panel score
    of a script the same length as the real one."""
    X = np.zeros((len(rows), len(arms) + 1))
    y = np.zeros(len(rows))
    for i, (a, lr, p) in enumerate(rows):
        X[i, arms.index(a)] = 1.0
        X[i, -1] = lr
        y[i] = p
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[:-1], float(beta[-1])


def panel_mean(briefs: dict, which: str) -> dict:
    """Mean panel P of one arm's `which` draft over briefs, with its bootstrap interval."""
    return cell(boot([briefs[i][which].get("panel", np.nan) for i in sorted(briefs)]))


def length_controls(pb: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per brief kind: one regression over every distinct panel-graded draft, bootstrap over briefs."""
    out = {}
    for kind in ("theirs", "ours"):
        arms = sorted({split_arm(ak)[0] for ak in pb if split_arm(ak)[1] == kind})
        pts = defaultdict(list)  # brief -> [(arm, log ratio, panel p)]
        agree = []
        for ak, briefs in pb.items():
            arm, k2 = split_arm(ak)
            if k2 != kind:
                continue
            for rid, picks in briefs.items():
                seen = set()
                for which in WHICH:
                    d = picks[which]
                    if "panel" not in d or d["k"] in seen:
                        continue
                    seen.add(d["k"])
                    lr = float(np.log((d["words"] + 1) / (d["real_words"] + 1)))
                    pts[rid].append((arm, lr, d["panel"]))
                    agree.append(float((d["words"] > d["real_words"]) == (d["panel"] > 0.5)))
        ids = sorted(pts)
        rows = [r for i in ids for r in pts[i]]
        eff, slope = _fit(rows, arms)
        rng = np.random.default_rng(seed)
        draws, slopes = [], []
        for _ in range(n_boot):
            samp = [r for i in rng.choice(ids, size=len(ids)) for r in pts[i]]
            present = sorted({a for a, _, _ in samp})
            e, sl = _fit(samp, present)
            draws.append([e[present.index(a)] if a in present else np.nan for a in arms])
            slopes.append(sl)
        draws = np.array(draws)
        adjusted = {}
        for j, a in enumerate(arms):
            col = draws[:, j][~np.isnan(draws[:, j])]
            adjusted[a] = {"value": round(float(eff[j]), 3), "lo": round(float(np.percentile(col, 2.5)), 3),
                           "hi": round(float(np.percentile(col, 97.5)), 3)}  # fmt: skip
        diffs = {}
        if "opus" in arms:
            o = arms.index("opus")
            for j, a in enumerate(arms):
                if a == "opus":
                    continue
                d = draws[:, o] - draws[:, j]
                d = d[~np.isnan(d)]
                diffs[f"opus_minus_{a}"] = {"value": round(float(eff[o] - eff[j]), 3),
                                            "lo": round(float(np.percentile(d, 2.5)), 3),
                                            "hi": round(float(np.percentile(d, 97.5)), 3)}  # fmt: skip
        raw_best = {a: panel_mean(pb[f"{a}_{kind}"], "best") for a in arms}
        matched = {a: panel_mean(pb[f"{a}_{kind}"], "matched") for a in arms}
        out[kind] = {
            "n_drafts": len(rows),
            "n_briefs": len(ids),
            "slope": {
                "value": round(slope, 3),
                "lo": round(float(np.percentile(slopes, 2.5)), 3),
                "hi": round(float(np.percentile(slopes, 97.5)), 3),
            },
            "adjusted": adjusted,
            "opus_vs": diffs,
            "raw_best": raw_best,
            "matched": matched,
            "longer_wins_agreement": round(float(np.mean(agree)), 3),
        }
    return out


def head_to_head(pb: dict, a: str, b: str) -> dict:
    """Per brief, arm a's selected draft vs arm b's, on each judge (both scored against the same real script)."""
    ids = sorted(set(pb.get(a, {})) & set(pb.get(b, {})))
    out = {"a": a, "b": b, "n_briefs": len(ids)}
    for j in JUDGES:
        for which in ("best", "matched"):
            d = np.array(
                [pb[a][i][which].get(j, np.nan) - pb[b][i][which].get(j, np.nan) for i in ids],
                float,
            )
            key = j if which == "best" else f"{j}_matched"
            out[key] = {
                "mean_diff": cell(boot(d)),
                "a_wins": int(np.nansum(d > 0)),
                "n": int(np.sum(~np.isnan(d))),
            }
    return out


def per_draft_csv(pb: dict) -> int:
    """results/per_draft.csv: one row per panel-graded draft (scores and word counts only, no text)."""
    rows = []
    for ak, briefs in sorted(pb.items()):
        arm, kind = split_arm(ak)
        for rid, picks in sorted(briefs.items()):
            by_k: dict[int, dict] = {}
            for which in WHICH:
                d = picks[which]
                r = by_k.setdefault(d["k"], {"arm_kind": ak, "arm": arm, "kind": kind, "video_id": rid, "k": d["k"],
                                             "picks": [], "words": d["words"], "real_words": d["real_words"],
                                             "views": round(d["views"], 4), "likes": round(d["likes"], 4),
                                             "panel_nemotron": d.get("nemotron"), "panel_deepseek": d.get("deepseek"),
                                             "panel": d.get("panel")})  # fmt: skip
                r["picks"].append(which)
            rows.extend(by_k.values())
    cols = ["arm_kind", "arm", "kind", "video_id", "k", "picks", "words", "real_words", "views", "likes",
            "panel_nemotron", "panel_deepseek", "panel"]  # fmt: skip
    with (RESULTS / "per_draft.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            r["picks"] = "+".join(r["picks"])
            w.writerow(["" if r[c] is None else (round(r[c], 4) if isinstance(r[c], float) else r[c]) for c in cols])
    return len(rows)


def main() -> None:
    acc = judge_accuracy()
    save_json("judge_accuracy.json", acc)
    for k, v in acc.items():
        print(f"{k:28s} acc {v['accuracy']}  n={v['n_pairs']}")
    pb = per_brief()
    summary, rows = table(pb)
    h2h = []
    for kind in ("theirs", "ours"):
        writer = "r3_theirs" if kind == "theirs" else "r3_ours"
        for other in (
            "base",
            "gpt55",
            "qwen38",
            "opus",
            "r1_theirs",
            "r3_theirs",
            "r3pilot_theirs",
            "r3pilot_ours",
        ):
            a, b = f"{writer}_{kind}", f"{other}_{kind}"
            if a != b and a in pb and b in pb:
                h2h.append(head_to_head(pb, a, b))
    save_json("summary.json", {"arms": summary, "head_to_head": h2h})
    with (RESULTS / "table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["arm_kind", "label", "briefs", "n"]
            + [f"{j}_best" for j in JUDGES]
            + [f"{j}_first" for j in JUDGES]
            + [f"{j}_matched" for j in JUDGES]
            + ["goodhart_gap_panel"]
        )
        w.writerows(rows)
    print(f"per_draft.csv: {per_draft_csv(pb)} rows")
    length = length_controls(pb)
    save_json("length_controls.json", length)
    for kind, L in length.items():
        print(
            f"length-adjusted panel ({kind}): slope per log-unit {L['slope']}; longer-wins agrees with panel "
            f"{L['longer_wins_agreement']} (n={L['n_drafts']})"
        )
        for arm, c in L["adjusted"].items():
            print(f"  {arm:16s} adjusted {c}  raw best {L['raw_best'][arm]}  matched {L['matched'][arm]}")
    for ak, r in summary.items():
        print(
            f"{ak:20s} views {r['views_best']['value']:.3f}/{r['views_first']['value']:.3f}  "
            f"likes {r['likes_best']['value']:.3f}  panel {r['panel_best']['value']}  gap {r['goodhart_gap_panel']}"
        )


if __name__ == "__main__":
    main()
