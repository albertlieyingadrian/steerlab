"""Turn the runs into the note's numbers: cost per component, card metrics, pairwise results against the released 4B,
the beat criterion, reference-based checks, ROUGE and IFEval. Writes results/summary.json and prints the tables.

    .venv/bin/python experiments/sota-meeting-notes/analyze.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import evaluate as E

HERE = Path(__file__).resolve().parent
RATES = {"H100": 3.95, "H200": 4.54, "B200": 6.25, "A100-80GB": 2.50, "L40S": 1.95, "cpu": 0.0473 * 8 + 0.008 * 64}
DEFAULT_GPU = {"vllm_batch": "H100", "train_sft": "H100", "train_sft_fla": "B200", "train_grpo": "B200",
               "train_dpo": "B200", "llama_eval": "H100", "to_gguf": "cpu", "fetch_released": "cpu", "prefetch": "cpu",
               "convert_quant": "cpu"}  # fmt: skip


LOAD_MIN = {"train_sft": 4.0, "train_sft_fla": 4.0, "train_grpo": 4.0, "train_dpo": 4.0}  # model load + merge
FLAT_MIN = {"to_gguf": 5.0, "convert_quant": 25.0, "fetch_released": 3.0, "prefetch": 10.0}


def call_results() -> dict:
    """Each finished call's own result (it reports its runtime in minutes), cached in logs/results.jsonl."""
    import json

    import modal

    cache_f = HERE / "logs" / "results.jsonl"
    cache = {r["call_id"]: r["result"] for r in C.read_jsonl(cache_f)}
    new = []
    for c in C.read_jsonl(HERE / "logs/calls.jsonl"):
        if c["call_id"] in cache:
            continue
        try:
            res = modal.FunctionCall.from_id(c["call_id"]).get(timeout=0)
        except Exception as e:  # still running, failed or expired
            print("no result for", c["call_id"], type(e).__name__)
            continue
        cache[c["call_id"]] = res
        new.append({"call_id": c["call_id"], "result": res})
    with open(cache_f, "a") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    return cache


def calls_cost() -> list[dict]:
    """Every finished call with its GPU minutes: the runtime the function reports (plus model load where it does not
    count it), or a flat estimate for short CPU steps; dollars at Modal's list rate. Reconciled against the bill in
    the note."""
    res = call_results()
    out = []
    for c in C.read_jsonl(HERE / "logs/calls.jsonl"):
        r = res.get(c["call_id"])
        if r is None:
            continue
        mins = r.get("minutes") if isinstance(r, dict) else None
        if mins is None:
            mins = FLAT_MIN.get(c["fn"], 5.0)
        mins += LOAD_MIN.get(c["fn"], 0.0)
        gpu = c.get("gpu") or DEFAULT_GPU.get(c["fn"], "H100")
        kind, _, n = gpu.partition(":")
        k = int(n or 1)
        rate = RATES["cpu"] if kind == "cpu" else RATES[kind] * k
        out.append({"tag": c["tag"], "fn": c["fn"], "gpu": gpu, "minutes": mins,
                    "gpu_hours": 0.0 if kind == "cpu" else mins / 60 * k, "dollars": mins / 60 * rate})  # fmt: skip
    return out


def cost_by(prefixes: dict[str, tuple[str, ...]]) -> dict:
    rows = calls_cost()
    res = {}
    for name, pre in prefixes.items():
        sel = [r for r in rows if r["tag"].startswith(pre)]
        res[name] = {"gpu_hours": sum(r["gpu_hours"] for r in sel), "dollars": sum(r["dollars"] for r in sel),
                     "calls": len(sel)}  # fmt: skip
    return res


def pairwise_table(tag: str, arms: list[str], opp: str = "rel") -> dict:
    out: dict = {}
    for judge in E.JUDGES:
        if not (E.WORK / f"judged_{tag}_{judge}.jsonl").exists():
            continue
        sc = E.score_pairs(tag, judge)
        for arm in arms:
            for task in ("summary", "polish"):
                d = sc.get(f"{arm}|{opp}|{task}")
                if d:
                    m, lo, hi = E.bootstrap_wl(list(d["items"].values()))
                    keep = {k: d[k] for k in ("win", "tie", "loss", "n", "win_or_tie")}
                    out.setdefault(arm, {}).setdefault(task, {})[judge] = keep | {
                        "wl": m,
                        "wl_ci": [lo, hi],
                        "items": d["items"],
                    }
    return out


def beats(pw: dict, card_arm: dict, card_rel: dict) -> dict:
    """The pre-registered criterion (plan, 'Beat criterion')."""
    tasks, judges = ("summary", "polish"), list(E.JUDGES)

    def g(t, j, k, default=0):
        return pw.get(t, {}).get(j, {}).get(k, default)

    c1 = all(g(t, j, "win_or_tie") >= 0.60 for t in tasks for j in judges)
    c2 = all(sum(g(t, j, "win") for j in judges) > sum(g(t, j, "loss") for j in judges) for t in tasks)
    a, r = card_arm["guarded"], card_rel["guarded"]
    c3 = (a["structural_errors"] <= r["structural_errors"] and a["bare_labels"] <= r["bare_labels"]
          and a["language_leaks"] <= r["language_leaks"] and a["polish_refusals"] <= r["polish_refusals"] + 1)  # fmt: skip
    strict = all(g(t, j, "wl_ci", [0, 0])[0] > 0 for t in tasks for j in judges)
    return {
        "win_or_tie_60": c1,
        "wins_gt_losses": c2,
        "no_worse_structure": c3,
        "beats": c1 and c2 and c3,
        "strict": strict,
    }


# ======================================================================================================== the summary
ARMS = {  # arm: (label, short, phase, params in billions, training examples)
    "base": ("Qwen3.5-4B, our prompt only", "base 4B", "ref", 4.0, 0),
    "rel": ("Released 4B fine-tune (Q8_0)", "released 4B", "ref", 4.0, 658),
    "r1": ("Replication: 700 examples, LoRA r32 all-linear, lr 1e-4", "R1 (700)", "1", 4.0, 700),
    "m1": ("LoRA r32 attention + GatedDeltaNet only, lr 1e-4", "M1 attn-only", "ablation", 4.0, 700),
    "m2": ("LoRA r32 all-linear, lr 2e-4 (10x full-FT rate)", "M2 LoRA 10x lr", "ablation", 4.0, 700),
    "m3": ("rsLoRA r128 all-linear, lr 1e-4", "M3 rsLoRA r128", "ablation", 4.0, 700),
    "m4": ("Full fine-tune, lr 1e-5", "M4 full FT", "ablation", 4.0, 700),
    "a1": ("+ data: 2,000 examples", "a1 2k", "2", 4.0, 2000),
    "a2": ("+ data: 4,970 examples", "a2 5k", "2", 4.0, 4970),
    "d": ("+ date fix: calendar in the prompt, +450 date traps", "d dates", "2", 4.0, 5420),
    "e": ("+ dense speakers: +438 owner traps", "e owners", "2", 4.0, 5858),
    "b": ("+ GRPO on the automatic checks (60 steps)", "b GRPO", "2", 4.0, 5858),
    "c": ("+ DPO toward a stronger teacher", "c DPO", "2", 4.0, 5858),
    "s2e": ("Qwen3.5-2B, rung-e recipe", "2B (e)", "3", 2.0, 5858),
    "s08e": ("Qwen3.5-0.8B, rung-e recipe", "0.8B (e)", "3", 0.8, 5858),
    "s2a1": ("Qwen3.5-2B, rung-a1 recipe (Phase 3)", "2B", "3", 2.0, 2000),
    "s08a1": ("Qwen3.5-0.8B, rung-a1 recipe (Phase 3)", "0.8B", "3", 0.8, 2000),
    "oss17": ("Open-source notes app's 1.7B fine-tune", "oss 1.7B", "ref", 1.7, None),
    "oss06": ("Open-source notes app's 0.6B fine-tune", "oss 0.6B", "ref", 0.6, None),
    "base35": ("Qwen3.6-35B-A3B, our prompt only (Q4_K_M)", "base 35B", "ref35", 35.0, 0),
    "rel35": ("Released 35B fine-tune (IQ4_NL)", "released 35B", "ref35", 35.0, 1516),
    "x35": (
        "Our 35B replication: 1,516 examples, LoRA r32 on 310 projections, 2 epochs (Q4_K_M)",
        "our 35B",
        "35",
        35.0,
        1516,
    ),
}
LADDER = ["r1", "a1", "a2", "d", "e", "b", "c"]
PREV = {"a1": "r1", "a2": "a1", "d": "a2", "e": "d", "b": "e", "c": "b"}
VERIFIED = 10201  # verified examples (polish counts include clean copies)


def build_summary() -> dict:
    import json

    rows = calls_cost()

    def cost(prefix: str) -> dict:
        sel = [r for r in rows if r["tag"] == prefix or r["tag"].startswith(prefix + "-") or r["tag"] == prefix]
        return {"gpu_hours": sum(r["gpu_hours"] for r in sel), "dollars": sum(r["dollars"] for r in sel)}

    teacher = {k: cost(k) for k in ("teacher-pass1", "teacher-pass2", "teacher397-dpo", "dpo-student-b")}
    per_ex = (teacher["teacher-pass1"]["dollars"] + teacher["teacher-pass2"]["dollars"]) / VERIFIED
    per_ex_h = (teacher["teacher-pass1"]["gpu_hours"] + teacher["teacher-pass2"]["gpu_hours"]) / VERIFIED
    S: dict = {"arms": {}, "ladder": LADDER, "ablation": ["r1", "m1", "m2", "m3", "m4"],
               "structure_arms": ["base", "rel", "r1", "a2", "e", "c"], "size_arms": ["s08a1", "s2a1", "a1"],
               "oss_arms": ["oss06", "oss17"], "teacher": teacher, "per_example": {"dollars": per_ex, "gpu_hours": per_ex_h}}  # fmt: skip
    pw: dict = {}
    for tag in ("p0", "p1", "p2", "p3", "p4", "p5", "p6"):
        for judge in E.JUDGES:
            f = E.WORK / f"judged_{tag}_{judge}.jsonl"
            if f.exists():
                for key, d in E.score_pairs(tag, judge).items():
                    if key != "_unparsed":
                        pw.setdefault(key, {})[judge] = d
    for arm, (label, short, phase, params, n_ex) in ARMS.items():
        if not (E.EVAL / f"{arm}_heldout.jsonl").exists():
            continue
        A = {"label": label, "short": short, "phase": phase, "params_b": params, "examples": n_ex,
             "card": E.card(arm, quiet=True)}  # fmt: skip
        f = C.RESULTS / "ifeval" / f"{arm}.json"
        if f.exists():
            A["ifeval"] = json.loads(f.read_text())
        for opp in ("rel", "base", "rel35", "r1"):
            for task in ("summary", "polish"):
                for judge, d in pw.get(f"{arm}|{opp}|{task}", {}).items():
                    m, lo, hi = E.bootstrap_wl(list(d["items"].values()))
                    A.setdefault(f"vs_{opp}", {}).setdefault(task, {})[judge] = {
                        k: d[k] for k in ("win", "tie", "loss", "n", "win_or_tie")
                    } | {"wl": m, "wl_ci": [lo, hi]}
        own = cost(f"train-{arm}")
        conv = cost(f"gguf-{arm}")
        ev = [cost(f"{k}-{arm}") for k in ("eval", "public", "ifeval")]
        A["cost_train"] = {
            "gpu_hours": own["gpu_hours"] + conv["gpu_hours"],
            "dollars": own["dollars"] + conv["dollars"],
        }
        A["cost_eval"] = {"gpu_hours": sum(x["gpu_hours"] for x in ev), "dollars": sum(x["dollars"] for x in ev)}
        S["arms"][arm] = A
    # cost to build each rung from scratch: its data share + every training run it stacks on
    for arm in [*LADDER, "m1", "m2", "m3", "m4", "s2e", "s08e", "s2a1", "s08a1", "x35"]:
        A = S["arms"].get(arm)
        if not A:
            continue
        chain, a = [arm], arm
        while a in ("b", "c"):
            a = PREV[a]
            chain.append(a)
        data_ex = S["arms"][chain[-1]]["examples"]
        d = data_ex * per_ex
        h = data_ex * per_ex_h
        for x in chain:
            if x in S["arms"]:
                d += S["arms"][x]["cost_train"]["dollars"]
                h += S["arms"][x]["cost_train"]["gpu_hours"]
        if arm == "c":
            d += teacher["teacher397-dpo"]["dollars"] + teacher["dpo-student-b"]["dollars"]
            h += teacher["teacher397-dpo"]["gpu_hours"] + teacher["dpo-student-b"]["gpu_hours"]
        A["cost_build"] = {"dollars": d, "gpu_hours": h, "stack": chain[::-1]}
        if "card" in S["arms"].get("rel", {}):
            A["beats"] = beats(A.get("vs_rel", {}), A["card"], S["arms"]["rel"]["card"])
    S["calib"] = {
        j: {"polish": E.score_calib_file(f"calibp_{j}"), "summary": E.score_calib_file(f"calibs_{j}")} for j in E.JUDGES
    }
    # the pre-registered polish view: chunks that never passed the guard shown as their raw input (plan A7)
    for judge in E.JUDGES:
        f = E.WORK / f"judged_p3_{judge}.jsonl"
        if f.exists():
            for key, d in E.score_pairs("p3f", judge).items():
                if key == "_unparsed":
                    continue
                arm = key.split("|")[0]
                if arm in S["arms"]:
                    S["arms"][arm].setdefault("vs_rel_fallback", {}).setdefault("polish", {})[judge] = {
                        k: d[k] for k in ("win", "tie", "loss", "n", "win_or_tie")
                    }
    # reference-based checks (claims, decision/action precision and recall, QMSum decision queries, rubric)
    for tag in ("r0", "rf1", "rf2", "rf3", "rf4"):
        for judge in E.JUDGES:
            if (E.WORK / f"judged_{tag}_{judge}.jsonl").exists():
                for arm, d in E.score_refs(tag, judge).items():
                    if arm in S["arms"]:
                        S["arms"][arm].setdefault("refs", {})[judge] = d
    rg = C.RESULTS / "rouge.json"
    if rg.exists():
        for arm, d in json.loads(rg.read_text()).items():
            if arm in S["arms"]:
                S["arms"][arm]["rouge"] = d
    mb = C.RESULTS / "mac_bench.json"
    if mb.exists():
        S["mac"] = json.loads(mb.read_text())
    (C.RESULTS / "summary.json").write_text(json.dumps(S, indent=1))
    return S


def billing() -> dict:
    """Modal's own billing report for this study's apps (sota-*), by app and resource, from the first day of work."""
    import json
    import subprocess
    from collections import defaultdict

    out = subprocess.run([str(Path(sys.executable).parent / "modal"), "billing", "report", "--start", "2026-11-28", "--resolution", "h", "--json",
                          "--show-resources"], capture_output=True, text=True, check=True).stdout  # fmt: skip
    rows = [r for r in json.loads(out) if r["description"].startswith("sota-")]
    by: dict = defaultdict(float)
    for r in rows:
        by[f"{r['description']} / {r['resource']}"] += float(r["cost"])
    res = {"apps_by_resource": dict(sorted(by.items())), "total_dollars": sum(by.values()),
           "note": "Modal billing report, hourly from 2026-11-28 (UTC), apps whose name starts with sota-; complete hours only"}  # fmt: skip
    (C.RESULTS / "modal_billing.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import json as _json

    S = build_summary()
    rows = calls_cost()
    (C.RESULTS / "costs.json").write_text(_json.dumps({"calls": rows, "rates": RATES, "load_minutes": LOAD_MIN,
                                                       "flat_minutes": FLAT_MIN}, indent=1))  # fmt: skip
    print("billed", round(billing()["total_dollars"], 2))
    print(
        f"{len(rows)} finished calls, {sum(r['gpu_hours'] for r in rows):.1f} GPU-h, ${sum(r['dollars'] for r in rows):.2f}"
    )
    for arm, A in S["arms"].items():
        line = [f"{arm:6s}"]
        for opp in ("rel",):
            for task in ("summary", "polish"):
                d = A.get(f"vs_{opp}", {}).get(task, {})
                line.append(f"{task[:3]} " + "/".join(f"{d[j]['win_or_tie']:.2f}" for j in E.JUDGES if j in d))
        g = A["card"]["guarded"]
        line.append(
            f"struct {g['structural_errors']} dates {g['date_hits']}/{g['date_n']} pol-ref {g['polish_refusals']}"
        )
        if "cost_build" in A:
            line.append(f"build ${A['cost_build']['dollars']:.1f} {A['cost_build']['gpu_hours']:.1f}h")
        if "beats" in A:
            line.append("BEATS" if A["beats"]["beats"] else "")
        print("  ".join(line))
