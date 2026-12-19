"""
Build items.jsonl from the crowdsourcingTruthfulness release (raw data stays out of git).

    git clone --depth 1 https://github.com/KevinRoitero/crowdsourcingTruthfulness ~/.cache/steerlab/factcheck-routing/repo
    python -I build_items.py

One item per real statement (SIGIR2020: 120 PolitiFact + 60 RMIT ABC Fact Check; CIKM2020: 60 PolitiFact COVID),
with the expert verdict and every retained crowd judgment. Joins use the fact-check id (SIGIR2020, as its README
says; historical ABC doc names are unreliable) and doc_name = doc_id (CIKM2020).

Labels
    binary truth   1 = {mostly-true, true} or ABC positive; 0 = {pants-on-fire, false, mostly-false} or ABC negative;
                   None = half-true / ABC in-between (left out of the primary analysis)
    three-way      0 false side, 1 middle, 2 true side
Worker votes (each worker leans true, leans false, or sits on the midpoint)
    S3  (0-2): 2 -> 1, 0 -> 0, 1 -> None          three-way: value
    S6  (0-5): 4,5 -> 1, 0,1,2 -> 0, 3 -> None    three-way: 0-2 / 3 / 4-5
    S100(0-100): >50 -> 1, <50 -> 0, 50 -> None   three-way: <=33 / 34-66 / >=67
CIKM2020's detailed table already stores 0-5 values (labels agree: 4 = mostly-true), so no -1 shift is applied;
the script asserts that value and label agree.
"""

import json
import sys
from pathlib import Path

import pandas as pd

RAW = Path.home() / ".cache/steerlab/factcheck-routing/repo"
OUT = Path.home() / ".cache/steerlab/factcheck-routing/items.jsonl"

PF6 = ["pants-on-fire", "false", "mostly-false", "half-true", "mostly-true", "true"]
S6_LABELS = {
    0: {"lie", "pants-on-fire"},
    1: {"false"},
    2: {"barely-true", "mostly-false"},
    3: {"half-true"},
    4: {"mostly-true"},
    5: {"true"},
}


def bin_truth(source, v):
    if source == "politifact":
        return 1 if v >= 4 else (0 if v <= 2 else None)
    return 1 if v == 2 else (0 if v == 0 else None)


def three_truth(source, v):
    if source == "politifact":
        return 0 if v <= 2 else (1 if v == 3 else 2)
    return v


def vote(scale, v):
    """(binary lean or None, three-way bucket)."""
    if scale == "S3":
        return {2: 1, 0: 0}.get(v), v
    if scale == "S6":
        return (1 if v >= 4 else 0 if v <= 2 else None), (0 if v <= 2 else 1 if v == 3 else 2)
    return (1 if v > 50 else 0 if v < 50 else None), (0 if v <= 33 else 1 if v <= 66 else 2)


def sigir():
    a = pd.read_csv(RAW / "SIGIR2020/DataFrame/workers_answers.csv", dtype=str)
    a = a[a.source != "gold_question"]
    assert (a[["global_form_validity", "gold_question_check", "time_spent_check"]] == "True").all().all()
    s6 = a[a.task_modality == "S6"]
    for v, lab in zip(s6["doc_overall-truthfulness_value"].astype(int), s6["doc_overall-truthfulness_label"]):
        assert lab in S6_LABELS[v], (v, lab)
    gts = {
        "politifact": pd.read_csv(RAW / "SIGIR2020/PolitiFact-Ground_Truth.csv", dtype=str),
        "abc": pd.read_csv(RAW / "SIGIR2020/RMIT_ABC_Fact_Check-Ground_Truth.csv", dtype=str),
    }
    items = []
    for src, gt in gts.items():
        for _, g in gt.iterrows():
            rows = a[(a.doc_ground_truth_source == src) & (a.doc_ground_truth_fact_check_id == g.fact_check_id)]
            assert len(rows) >= 25, (src, g.fact_check_id, len(rows))
            assert (rows.doc_ground_truth_value == g.fact_check_ground_truth_value).all()
            r0 = rows.iloc[0]
            v = int(g.fact_check_ground_truth_value)
            workers = []
            for _, w in rows.iterrows():
                val = int(float(w["doc_overall-truthfulness_value"]))
                b, t = vote(w.task_modality, val)
                workers.append(
                    {
                        "worker": f"{w.task_modality}:{w.worker_id}",
                        "scale": w.task_modality,
                        "value": val,
                        "vote": b,
                        "three": t,
                    }
                )
            items.append(
                {
                    "id": f"sigir:{src}:{g.fact_check_id}",
                    "study": "SIGIR2020",
                    "source": src,
                    "statement": g.statement_text_original.strip(),
                    "speaker": r0.speaker,
                    "party": r0.party if isinstance(r0.party, str) else "",
                    "year": r0.year,
                    "context": r0.context if isinstance(r0.context, str) else "",
                    "country": "US" if src == "politifact" else "Australia",
                    "gt_value": v,
                    "gt_label": g.fact_check_ground_truth_label,
                    "truth": bin_truth(src, v),
                    "truth3": three_truth(src, v),
                    "workers": workers,
                }
            )
    return items


def cikm():
    a = pd.read_csv(RAW / "CIKM2020/DataFrame/workers_answers.csv", dtype=str)
    assert (a[["global_form_validity", "gold_question_check", "time_spent_check"]] == "True").all().all()
    for v, lab in zip(
        a["doc_overall-truthfulness_value"].astype(float).astype(int), a["doc_overall-truthfulness_label"]
    ):
        assert lab == PF6[v], (v, lab)  # already 0-5: no -1 shift needed
    gt = pd.read_csv(RAW / "CIKM2020/PolitiFact-Ground_Truth.csv", dtype=str)
    items = []
    for _, g in gt.iterrows():
        rows = a[a.doc_name == g.doc_id]
        assert len(rows) == 10, (g.doc_id, len(rows))
        v = int(g.fact_check_ground_truth_value)
        assert (rows.doc_ground_truth_value_y.astype(float).astype(int) == v).all()
        r0 = rows.iloc[0]
        workers = []
        for _, w in rows.iterrows():
            val = int(float(w["doc_overall-truthfulness_value"]))
            b, t = vote("S6", val)
            workers.append({"worker": f"cikm:{w.worker_id}", "scale": "S6", "value": val, "vote": b, "three": t})
        items.append(
            {
                "id": f"cikm:politifact:{g.fact_check_id}",
                "study": "CIKM2020",
                "source": "politifact",
                "statement": g.statement_text_original.strip(),
                "speaker": r0.doc_claimant,
                "party": "",
                "year": str(g.statement_date)[:4],
                "context": str(r0.doc_originatedFrom),
                "country": "US",
                "date": str(g.statement_date),
                "gt_value": v,
                "gt_label": g.fact_check_ground_truth_label,
                "truth": bin_truth("politifact", v),
                "truth3": three_truth("politifact", v),
                "workers": workers,
            }
        )
    return items


def main():
    items = sigir() + cikm()
    assert len({i["id"] for i in items}) == len(items) == 240
    OUT.write_text("".join(json.dumps(i) + "\n" for i in items))
    n_bin = sum(i["truth"] is not None for i in items)
    n_w = sum(len(i["workers"]) for i in items)
    print(f"{len(items)} items ({n_bin} binary), {n_w} worker judgments -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
