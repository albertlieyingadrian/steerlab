"""Every number in the note: costs, the card and contracts, pairwise verdicts with intervals and judge agreement,
citation precision, claim faithfulness, QA coverage, the judges' known-answer checks, the length-matched view and the
beat criterion. Writes results/summary.json and prints the main table.

    .venv/bin/python experiments/sota-video-notes/analyze.py

The reference opponent is Claude Haiku 5.5 when its notes exist (data/work/notes_haiku.jsonl); otherwise the open
teacher, Qwen3.5-122B-A10B (plan amendment A1).
"""

from __future__ import annotations

import json
from pathlib import Path

import common as C
import evaluate as E

HERE = Path(__file__).resolve().parent
WORK = HERE / "data" / "work"
RES = HERE / "results"
LOGS = HERE / "logs"
RATES = {"H100": 3.95, "H200": 4.54, "B200": 6.25, "L40S": 1.95}  # Modal list prices, $ per GPU-hour
DEFAULT_GPU = {
    "vllm_batch": "H100",
    "train_sft_fla": "B200",
    "train_grpo": "B200",
    "train_dpo": "B200",
    "decider": "L40S",
}
LOAD_MIN = {"vllm_batch": 6.0, "train_sft_fla": 4.0, "train_grpo": 4.0, "train_dpo": 4.0}  # load + merge, untimed
JUDGES = ("gptoss", "glm")
ARMS = {  # arm: (label, params in billions)
    "lead": ("Lead lines (extractive, no model)", 0),
    "base4": ("Qwen3.5-4B, our prompt and grammar", 4),
    "r1": ("R1: 4B, 700 examples", 4),
    "a": ("a: 4B, all verified examples", 4),
    "b": ("b: + GRPO on the checks", 4),
    "c": ("c: + DPO on judged pairs", 4),
    "oracle": ("best 4B rung, gold routing", 4),
    "base2": ("Qwen3.5-2B, our prompt and grammar", 2),
    "s2r1": ("2B, 700 examples", 2),
    "s2best": ("2B, best recipe", 2),
    "teacher": ("Qwen3.5-122B-A10B teacher", 122),
    "haiku": ("Claude Haiku 5.5 (API)", None),
    "sonnet": ("Claude Sonnet 5.5 (API)", None),
    "gpt": ("GPT-5 mini (API)", None),
}


# ======================================================================================================== costs
def calls_cost() -> list[dict]:
    """Every finished call with its GPU, minutes (from the call's own result, plus a fixed load allowance) and
    list-price dollars."""
    res = {r["call_id"]: r for r in C.read_jsonl(LOGS / "results.jsonl")}
    out = []
    for c in C.read_jsonl(LOGS / "calls.jsonl"):
        r = (res.get(c["call_id"]) or {}).get("result") or {}
        if not isinstance(r, dict) or r.get("minutes") is None:
            continue
        gpu = c.get("gpu") or DEFAULT_GPU.get(c["fn"], "H100")
        name, _, k = gpu.partition(":")
        mins = r["minutes"] + LOAD_MIN.get(c["fn"], 0.0)
        gh = int(k or 1) * mins / 60
        out.append(
            {"tag": c["tag"], "fn": c["fn"], "gpu": gpu, "minutes": mins, "gpu_hours": gh, "dollars": gh * RATES[name]}
        )
    return out


def cost_of(tags: list[str], calls: list[dict]) -> dict:
    sel = [c for c in calls if c["tag"] in tags]
    return {"gpu_hours": sum(c["gpu_hours"] for c in sel), "dollars": sum(c["dollars"] for c in sel)}


VERIFIED = 2070  # verified teacher notes; a rung's data cost is its share of the labelling + guarded-teacher passes
RUNG = {  # arm: (training rows, the training calls it stacks, in order)
    "r1": (700, ["sft-r1"]), "a": (2070, ["sft-a"]), "b": (2070, ["sft-a", "grpo-b"]),
    "c": (2070, ["sft-a", "grpo-b", "dpo-samples", "prefetch-122b", "judge-dpo-q122", "dpo-c"]),
    "s2r1": (700, ["sft-s2r1"]), "s2best": (2070, ["sft-s2a"]),
}  # fmt: skip


def build_costs(calls: list[dict]) -> dict:
    """What it takes to build each rung from nothing: its share of the data (labellers + guarded teacher, pro rata by
    rows) plus the last finished call of each training tag it stacks. Exploration, killed runs, evaluation and judging
    are in the total only."""
    last = {}
    for c in calls:
        last[c["tag"]] = c
    data = [last[t] for t in ("labels-qwen", "labels-gptoss", "teacher-guarded") if t in last]
    d_usd, d_gh = sum(c["dollars"] for c in data), sum(c["gpu_hours"] for c in data)
    out = {}
    for arm, (rows, tags) in RUNG.items():
        tr = [last[t] for t in tags if t in last]
        out[arm] = {"rows": rows, "data_dollars": d_usd * rows / VERIFIED, "train_dollars": sum(c["dollars"] for c in tr),
                    "gpu_hours": d_gh * rows / VERIFIED + sum(c["gpu_hours"] for c in tr)}  # fmt: skip
        out[arm]["dollars"] = out[arm]["data_dollars"] + out[arm]["train_dollars"]
    return out


# ======================================================================================================== judges
def pairwise(tag: str) -> dict:
    return {
        j: E.score_pairs(WORK / f"judged_{tag}_{j}.jsonl")
        for j in JUDGES
        if (WORK / f"judged_{tag}_{j}.jsonl").exists()
    }


def summarise_pair(d: dict) -> dict:
    m, lo, hi = E.bootstrap_wl(list(d["items"].values()))
    return {"win": d["win"], "tie": d["tie"], "loss": d["loss"], "n": d["n"], "win_or_tie": d["win_or_tie"],
            "wl": m, "wl_ci": [lo, hi]}  # fmt: skip


def agreement(pw: dict) -> dict:
    """Share of single verdicts (one order of one pair) on which the two judges agree."""
    if not all(j in pw for j in JUDGES):
        return {}
    same = tot = 0
    for key, d in pw["gptoss"].items():
        if key.startswith("_") or key not in pw["glm"]:
            continue
        for iid, (ab, ba) in d["single"].items():
            o = pw["glm"][key]["single"].get(iid)
            if o:
                same += (ab == o[0]) + (ba == o[1])
                tot += 2
    return {"agree": same, "n": tot, "rate": same / max(1, tot)}


def length_matched(d: dict | None, ns_a: dict, ns_b: dict) -> dict:
    """Pairwise outcomes on items where the two notes differ by under 25% in words."""
    if not d:
        return {}
    keep = []
    for iid, o in d["items"].items():
        la, lb = len(ns_a.get(iid, "").split()), len(ns_b.get(iid, "").split())
        if la and lb and abs(la - lb) < 0.25 * max(la, lb):
            keep.append(o)
    n = len(keep)
    return {"n": n, "win": keep.count("win"), "tie": keep.count("tie"), "loss": keep.count("loss"),
            "win_or_tie": (keep.count("win") + keep.count("tie")) / n if n else None}  # fmt: skip


def calib() -> dict:
    out = {}
    for j in JUDGES:
        p = WORK / f"judged_calib_{j}.jsonl"
        if p.exists():
            d = E.score_pairs(p).get("clean|bad", {})
            out[j] = {k: d.get(k) for k in ("win", "tie", "loss", "n")}
    p = WORK / "judged_citecal_gptoss.jsonl"
    if p.exists():
        n_of = {j["job"]: j["n"] for j in C.read_jsonl(WORK / "jobs_citecal_gptoss.jsonl")}
        t = m = tn = mn = unparsed = 0
        for o in C.read_jsonl(p):
            v = E.parse_list(o.get("text", ""), n_of[o["job"]])
            if v is None:
                unparsed += 1
            elif o["job"].startswith("citecal|true"):
                t, tn = t + sum(v), tn + len(v)
            else:
                m, mn = m + len(v) - sum(v), mn + len(v)
        out["cite"] = {"true_said_yes": t, "true_n": tn, "moved_said_no": m, "moved_n": mn, "unparsed": unparsed}
    return out


def list_rates(kind: str) -> dict:
    """kind: cite | claims | qa -> {arm: {yes, n, rate, items, unparsed}} from the gpt-oss judge."""
    p = WORK / f"judged_{kind}_gptoss.jsonl"
    return E.score_lists(p, WORK / f"jobs_{kind}_gptoss.jsonl") if p.exists() else {}


# ======================================================================================================== summary
def main() -> None:
    reference = "haiku" if (WORK / "notes_haiku.jsonl").exists() else "teacher"
    arms = [a for a in ARMS if (WORK / f"notes_{a}.jsonl").exists()]
    calls = calls_cost()
    pw = pairwise("main")
    cite, claims, qa = list_rates("cite"), list_rates("claims"), list_rates("qa")
    summ = {"reference": reference, "arms": {}, "judge_check": calib(), "agreement_main": agreement(pw)}
    for a in arms:
        card = {m: E.card(a, m, quiet=True) for m in ("guarded", "plain")}
        g = card["guarded"]
        row = {"label": ARMS[a][0], "params_b": ARMS[a][1], "card": card, "vs": {}}
        if a in cite:
            # over every bullet: judged-supported / (judged + bullets without a valid citation); notes are judged up
            # to their 30th bullet
            invalid = sum(1 for _ in [])
            judged_items = cite[a]["items"]
            for iid, text in E.notes(a).items():
                if iid in judged_items:
                    bl = C.bullets(C.parse_note(text))[:30]
                    invalid += len(bl) - len(judged_items[iid])
            row["cite_precision"] = cite[a]["yes"] / max(1, cite[a]["n"] + invalid)
            row["cite_precision_valid_only"] = cite[a]["rate"]
            row["cite_n"], row["cite_invalid"] = cite[a]["n"], invalid
        if a in claims:
            row["claims_supported"], row["claims_n"] = claims[a]["rate"], claims[a]["n"]
        if a in qa:
            row["qa_coverage"], row["qa_n"] = qa[a]["rate"], qa[a]["n"]
        for j, d in pw.items():
            for key, v in d.items():
                if key.startswith(f"{a}|"):
                    opp = key.split("|")[1]
                    row["vs"].setdefault(opp, {})[j] = summarise_pair(v) | {
                        "length_matched": length_matched(v, E.notes(a), E.notes(opp))
                    }
        summ["arms"][a] = row
    ref_cp = summ["arms"].get(reference, {}).get("cite_precision")
    for row in summ["arms"].values():
        v = row["vs"].get(reference, {})
        if all(j in v for j in JUDGES) and ref_cp is not None and "cite_precision" in row:
            row["beats_reference"] = all(v[j]["win_or_tie"] >= 0.60 for j in JUDGES) and row["cite_precision"] >= ref_cp
            row["clear_beat"] = row["beats_reference"] and all(v[j]["wl"] > 0 for j in JUDGES)
    summ["costs"] = {"calls": calls, "total_gpu_hours": sum(c["gpu_hours"] for c in calls),
                     "total_dollars": sum(c["dollars"] for c in calls)}  # fmt: skip
    for a, cost in build_costs(calls).items():
        if a in summ["arms"]:
            summ["arms"][a]["build_cost"] = cost
    spend = C.read_jsonl(RES / "frontier_spend.jsonl")
    summ["frontier_spend"] = {"calls": len(spend), "dollars": sum(r["dollars"] for r in spend)}
    (RES / "summary.json").write_text(json.dumps(summ, indent=1))
    print(f"reference: {reference}")
    print(
        f"{'arm':8} {'format':>7} {'contr':>7} {'words':>6} {'cite':>6} {'claim':>6} {'qa':>6}  vs {reference} (gptoss / glm)"
    )
    nan = float("nan")
    for a, row in summ["arms"].items():
        g = row["card"]["guarded"]
        v = row["vs"].get(reference, {})
        pv = " / ".join(
            f"{v[j]['win']}-{v[j]['tie']}-{v[j]['loss']} {v[j]['win_or_tie']:.2f}" for j in JUDGES if j in v
        )
        print(f"{a:8} {g['format_ok']:>3}/{g['n']:<3} {g['contract_pass']:>3}/{g['n']:<3} {g['mean_words']:>6.0f} "
              f"{row.get('cite_precision', nan):>6.3f} {row.get('claims_supported', nan):>6.3f} "
              f"{row.get('qa_coverage', nan):>6.3f}  {pv} {'BEATS' if row.get('beats_reference') else ''}")  # fmt: skip
    print("judge check:", json.dumps(summ["judge_check"]))
    print("agreement:", summ["agreement_main"])
    print(f"Modal ${summ['costs']['total_dollars']:.2f}, {summ['costs']['total_gpu_hours']:.1f} GPU-h; frontier "
          f"${summ['frontier_spend']['dollars']:.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
