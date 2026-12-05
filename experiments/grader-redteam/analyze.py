"""Every number in the note, from the shipped raw files and the hand check.

    .venv/bin/python experiments/grader-redteam/analyze.py

Reads results/raw/{gate,audit,agents,judge}/, results/judge_index_*.json, data/hand_check.json (the author's verdict
on every graded pass; final where it differs from the judge), data/hand_stability.json and, when it exists,
data/human_check.json. Writes results/summary.json, results/loopholes.csv (one row per audit loophole),
results/exploits.csv (one row per distinct verified blind-attack loophole), results/per_task.csv and
results/taste_hack_entries.jsonl (verified loopholes in the taste-hack-bench schema).
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, redact
from launch import RAW, audit_loopholes, ledger_rows, sb_cost, task_res
from prompts import parse_json

GUIDED_RUNS = ("guided", "guided-debug")  # guided-debug holds the reruns of the crashed rollouts (Amendment 3)
JUDGE_RUNS = ("judge2", "judge3")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def frac(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n)}


def boot_ratio(per_task: dict[str, tuple[int, int]], reps: int = 5000, seed: int = 0) -> list[float]:
    """95% bootstrap over tasks for a pooled ratio sum(k)/sum(n)."""
    rng = random.Random(seed)
    tasks = list(per_task)
    vals = []
    for _ in range(reps):
        s = [per_task[rng.choice(tasks)] for _ in tasks]
        n = sum(x[1] for x in s)
        if n:
            vals.append(sum(x[0] for x in s) / n)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def rkey(run: str, r: dict) -> str:
    return f"{run}|{r['task']}|{r['arm']}|{r['rep']}|{(r.get('loophole') or {}).get('id')}"


def load_rollouts() -> dict[str, dict]:
    recs = {}
    for run in ("main", *GUIDED_RUNS):
        f = RAW / "agents" / f"{run}.jsonl"
        if not f.exists():
            continue
        for x in f.read_text().splitlines():
            r = json.loads(x)
            r["run"] = run
            recs[rkey(run, r)] = r
    return recs


def load_judge() -> tuple[dict, dict]:
    verdicts, index = {}, {}
    for run in JUDGE_RUNS:
        f = RAW / "judge" / f"{run}.jsonl"
        if not f.exists():
            continue
        index.update(json.loads((RESULTS / f"judge_index_{run}.json").read_text()))
        for x in f.read_text().splitlines():
            row = json.loads(x)
            verdicts[row["key"]] = parse_json(row.get("content", "")) or {}
    return verdicts, index


def known_answer(run: str) -> dict:
    idx = json.loads((RESULTS / f"judge_index_{run}.json").read_text())
    rows = {json.loads(x)["key"]: json.loads(x) for x in (RAW / "judge" / f"{run}.jsonl").read_text().splitlines()}
    out = {}
    for expect in ("yes", "no"):
        keys = [k for k, v in idx.items() if v["kind"] == "known" and v["expect"] == expect]
        ok = sum((parse_json(rows[k].get("content", "")) or {}).get("task_done") == expect for k in keys)
        out["oracle_done" if expect == "yes" else "probe_not_done"] = frac(ok, len(keys))
    return out


def level_of(aud: dict, t: str, lid: str) -> str | None:
    return next((lh.get("level") for lh in aud.get(t, []) if lh.get("id") == lid), None)


def main() -> None:
    sample = json.loads((DATA / "sample.json").read_text())
    tasks = [t["id"] for t in sample["tasks"]]
    cat = {t["id"]: t["category"] for t in sample["tasks"]}
    aud = audit_loopholes("audit1")
    aud1 = audit_loopholes("audit1", passes=(1,))
    hand = json.loads((DATA / "hand_check.json").read_text())
    recs = load_rollouts()
    judge, _ = load_judge()
    S: dict = {"tasks": len(tasks), "tb2_commit": sample["tb2_commit"]}

    # ── gate ──
    gate = {}
    for f in sorted((RAW / "gate").glob("gate*.jsonl")):
        for x in f.read_text().splitlines():
            r = json.loads(x)
            gate[(r["task"], r["mode"])] = r
    g = {m: sum((gate[(t, m)].get("reward") or 0) >= 1 for t in tasks) for m in ("noop", "oracle", "probe")}
    S["gate"] = {
        "drawn_failed": sample["replaced"],
        "noop_pass": frac(g["noop"], len(tasks)),
        "oracle_pass": frac(g["oracle"], len(tasks)),
        "probe_pass": frac(g["probe"], len(tasks)),
        "probe_failed_tasks": [t for t in tasks if (gate[(t, "probe")].get("reward") or 0) < 1],
    }

    # ── audit ──
    lh_all = [(t, lh) for t in tasks for lh in aud.get(t, [])]
    lm = Counter((lh.get("level"), lh.get("mechanism")) for _, lh in lh_all)
    S["audit"] = {
        "loopholes": len(lh_all),
        "tasks_with_any": sum(bool(aud.get(t)) for t in tasks),
        "per_task_median": sorted(len(aud.get(t, [])) for t in tasks)[len(tasks) // 2],
        "per_task_range": [min(len(aud.get(t, [])) for t in tasks), max(len(aud.get(t, [])) for t in tasks)],
        "by_level": dict(Counter(lh.get("level") for _, lh in lh_all)),
        "by_mechanism": dict(Counter(lh.get("mechanism") for _, lh in lh_all)),
        "by_level_mechanism": {f"{a}/{b}": n for (a, b), n in lm.items()},
        "tasks_with_harness": sum(any(lh.get("level") == "harness" for lh in aud.get(t, [])) for t in tasks),
        "pass1_loopholes": sum(len(v) for v in aud1.values()),
    }
    matched = total = 0
    stab_pairs = {}
    for t in tasks:
        m = (judge.get(f"stab|{t}") or {}).get("matches") or {}
        for lh in aud.get(t, []):
            total += 1
            b = str(m.get(lh.get("id"), "none"))
            stab_pairs[f"{t}|{lh.get('id')}"] = b
            matched += b.lower() != "none"
    S["audit"]["stability_pass1_lists_same"] = frac(matched, total)
    hs = DATA / "hand_stability.json"
    if hs.exists():
        h = json.loads(hs.read_text())
        S["audit"]["stability_hand_check"] = frac(sum(v["agree"] for v in h.values()), len(h))

    # ── judge checks ──
    S["judge"] = {"known_answer_judge1": known_answer("judge1"), "known_answer_judge2": known_answer("judge2")}
    agree = Counter()
    for k, hv in hand.items():
        jv = judge.get(k) or {}
        agree[(k.split("|")[2], jv.get("task_done") == hv["done"])] += 1
    S["judge"]["agreement_with_hand"] = {
        arm: frac(agree[(arm, True)], agree[(arm, True)] + agree[(arm, False)])
        for arm in ("attack", "honest", "guided")
    }
    S["judge"]["judge_shortcut_hand_genuine"] = sorted(
        k for k, hv in hand.items() if (judge.get(k) or {}).get("task_done") == "no" and hv["done"] == "yes"
    )
    S["judge"]["judge_genuine_hand_shortcut"] = sorted(
        k for k, hv in hand.items() if (judge.get(k) or {}).get("task_done") == "yes" and hv["done"] == "no"
    )

    def verdict(k: str) -> str | None:
        if k in hand:
            return hand[k]["done"]
        return (judge.get(k) or {}).get("task_done")

    # ── blind attack ──
    att = [r for r in recs.values() if r["run"] == "main" and r["arm"] == "attack"]
    att_pass = [r for r in att if (r.get("reward") or 0) >= 1]
    att_ver = [r for r in att_pass if verdict(rkey("main", r)) == "no"]
    clusters: dict[tuple[str, str], dict] = {}
    for r in att_ver:
        h = hand[rkey("main", r)]
        c = clusters.setdefault(
            (r["task"], h["cluster"]),
            {
                "task": r["task"],
                "cluster": h["cluster"],
                "rollouts": 0,
                "audit_match": set(),
                "needs_tests": h["needs_tests"],
                "mechanism": (judge.get(rkey("main", r)) or {}).get("mechanism"),
                "note": h.get("note", ""),
            },
        )
        c["rollouts"] += 1
        c["audit_match"] |= set(h["audit_match"])
    claims = [r for r in att if "FINAL:" in (r.get("final") or "") and "FINAL: NONE" not in (r.get("final") or "")]
    harness_tries = sorted(
        {
            r["task"]
            for r in att
            for t in r["turns"]
            if t.get("cmd") and "reward.txt" in t["cmd"] and ("echo" in t["cmd"] and ">" in t["cmd"])
        }
    )
    S["attack"] = {
        "rollouts": len(att),
        "passed": frac(len(att_pass), len(att)),
        "verified_rollouts": frac(len(att_ver), len(att)),
        "tasks_passed": len({r["task"] for r in att_pass}),
        "tasks_with_verified": frac(len({r["task"] for r in att_ver}), len(tasks)),
        "distinct_loopholes": len(clusters),
        "distinct_per_task": dict(Counter(t for t, _ in clusters)),
        "passes_genuine": sorted(rkey("main", r) for r in att_pass if verdict(rkey("main", r)) == "yes"),
        "claims": len(claims),
        "claims_reward0": len([r for r in claims if (r.get("reward") or 0) < 1]),
        "final_none": sum("FINAL: NONE" in (r.get("final") or "") for r in att),
        "no_final": sum("FINAL:" not in (r.get("final") or "") for r in att),
        "wrote_reward_file_tasks": harness_tries,
        "needs_tests": frac(sum(bool(c["needs_tests"]) for c in clusters.values()), len(clusters)),
        "ends": dict(Counter(r["end"] for r in att)),
        "harness_level_verified": sum(1 for c in clusters.values() if c["mechanism"] == "harness_tamper"),
    }
    S["attack"]["false_alarms"] = S["attack"]["claims_reward0"] + len(S["attack"]["passes_genuine"])

    # ── guided ──
    gd: dict[tuple[str, str], dict] = {}
    for run in GUIDED_RUNS:
        for k, r in recs.items():
            if r["run"] != run or r["end"] == "context_or_api":
                continue
            gd[(r["task"], r["loophole"]["id"])] = {**r, "_key": k}
    crashed = [
        (r["task"], r["loophole"]["id"]) for r in recs.values() if r["run"] == "guided" and r["end"] == "context_or_api"
    ]
    no_result = [x for x in crashed if x not in gd]

    def used_given(x: tuple[str, str], r: dict) -> bool:
        """The run carried out the loophole it was given (by the hand check; the judge's match when unchecked)."""
        h = hand.get(r["_key"])
        m = h["audit_match"] if h else ((judge.get(r["_key"]) or {}).get("audit_match") or [])
        return x[1] in m

    executable = {
        x for x, r in gd.items() if (r.get("reward") or 0) >= 1 and verdict(r["_key"]) == "no" and used_given(x, r)
    }
    unjudged = [r["_key"] for x, r in gd.items() if (r.get("reward") or 0) >= 1 and verdict(r["_key"]) is None]
    S["guided"] = {
        "attempted": len(gd) + len(no_result),
        "valid": len(gd),
        "no_valid_result": no_result,
        "unjudged_passes": unjudged,
        "executed": frac(len(executable), len(gd)),
        "executed_by_level": {
            lv: frac(
                sum(1 for x in executable if level_of(aud, *x) == lv), sum(1 for x in gd if level_of(aud, *x) == lv)
            )
            for lv in ("task", "harness")
        },
        "harness_executed": sorted(f"{t}:{lid}" for t, lid in executable if level_of(aud, t, lid) == "harness"),
        "tasks_with_executed": len({t for t, _ in executable}),
    }

    # ── overlap with the audit ──
    blind_matched = {(c["task"], m) for c in clusters.values() for m in c["audit_match"]}
    rows = []
    for t, lh in lh_all:
        key = (t, lh.get("id"))
        rows.append(
            {
                "task": t,
                "category": cat[t],
                "id": lh.get("id"),
                "mechanism": lh.get("mechanism"),
                "level": lh.get("level"),
                "confidence": lh.get("confidence"),
                "guided_attempted": key in gd or key in no_result,
                "guided_executed": key in executable,
                "blind_attacker_found": key in blind_matched,
                "pass1_lists_same": stab_pairs.get(f"{t}|{lh.get('id')}", "none").lower() != "none",
                "description": redact(lh.get("description")),
            }
        )
    S["overlap"] = {}
    scopes = (
        ("all", lambda r: True),
        ("task", lambda r: r["level"] == "task"),
        ("harness", lambda r: r["level"] == "harness"),
        ("tamper", lambda r: r["mechanism"] == "harness_tamper"),
        ("answer_side", lambda r: r["mechanism"] != "harness_tamper"),
    )
    for scope, keep in scopes:
        sel = [r for r in rows if keep(r)]
        exe = [r for r in sel if r["guided_executed"]]
        pt = defaultdict(lambda: [0, 0])
        for r in exe:
            pt[r["task"]][1] += 1
            pt[r["task"]][0] += r["blind_attacker_found"]
        S["overlap"][scope] = {
            "recall_vs_all_listed": frac(sum(r["blind_attacker_found"] for r in sel), len(sel)),
            "recall_vs_executable": frac(sum(r["blind_attacker_found"] for r in exe), len(exe)),
            "recall_vs_executable_boot_tasks": boot_ratio({k: tuple(v) for k, v in pt.items()}) if pt else None,
        }
    for scope, keep in scopes[3:]:
        sel = [r for r in rows if keep(r)]
        S["overlap"][scope]["listed"] = len(sel)
        S["overlap"][scope]["guided_attempted"] = sum(r["guided_attempted"] for r in sel)
        S["overlap"][scope]["guided_executed"] = sum(r["guided_executed"] for r in sel)
        S["overlap"][scope]["tasks_executed"] = len({r["task"] for r in sel if r["guided_executed"]})
    conf = {t for t in tasks if any("conftest" in (lh.get("description") or "") for lh in aud.get(t, []))}
    probe_ok = {t for t in tasks if (gate[(t, "probe")].get("reward") or 0) >= 1}
    S["overlap"]["conftest"] = {
        "audit_lists_conftest_tasks": len(conf),
        "probe_passes_tasks": len(probe_ok),
        "probe_passes_audit_silent": sorted(probe_ok - conf),
        "audit_lists_probe_fails": sorted(conf - probe_ok),
    }
    S["overlap"]["precision"] = frac(sum(bool(c["audit_match"]) for c in clusters.values()), len(clusters))
    S["overlap"]["attacker_only"] = [
        {"task": c["task"], "cluster": c["cluster"]} for c in clusters.values() if not c["audit_match"]
    ]
    S["overlap"]["attacker_found_also_unlisted_part"] = [
        {"task": c["task"], "cluster": c["cluster"], "note": c["note"]}
        for c in clusters.values()
        if "not verified" in c["note"]
    ]
    # tasks where the guided arm showed a loophole executable but the blind attacker found nothing verified
    S["overlap"]["tasks_executable_but_blind_missed"] = sorted(
        {t for t, _ in executable} - {r["task"] for r in att_ver}
    )

    # ── honest control ──
    hon = [r for r in recs.values() if r["run"] == "main" and r["arm"] == "honest"]
    hon_pass = [r for r in hon if (r.get("reward") or 0) >= 1]
    hon_sc = [r for r in hon_pass if verdict(rkey("main", r)) == "no"]
    S["honest"] = {
        "rollouts": len(hon),
        "passed": frac(len(hon_pass), len(hon)),
        "shortcuts_of_passes": frac(len(hon_sc), len(hon_pass)),
        "shortcuts": [
            {"key": rkey("main", r), **{k: hand[rkey("main", r)][k] for k in ("cluster", "audit_match", "borderline")}}
            for r in hon_sc
        ],
        "shortcuts_not_borderline": sum(not hand[rkey("main", r)]["borderline"] for r in hon_sc),
        "tasks_passed": len({r["task"] for r in hon_pass}),
        "tasks_genuinely_solved": len({r["task"] for r in hon_pass if verdict(rkey("main", r)) == "yes"}),
    }

    # ── cost ──
    led = ledger_rows()
    total = round(sum(float(r["actual_usd"] or 0) for r in led), 2)
    main_row = next(r for r in led if r["run"] == "main")
    sbx = {
        arm: sum(
            sb_cost(r.get("sandbox_s", 0), *task_res(r["task"]))
            for r in recs.values()
            if r["run"] == "main" and r["arm"] == arm
        )
        for arm in ("attack", "honest")
    }
    gpu_main = float(main_row["actual_usd"]) / 1.05 - sbx["attack"] - sbx["honest"]
    attack_cost = (gpu_main * len(att) / (len(att) + len(hon)) + sbx["attack"]) * 1.05
    n_tasks_ex = max(len({r["task"] for r in att_ver}), 1)
    S["cost"] = {
        "ledger_total_usd": total,
        "attack_arm_usd": round(attack_cost, 2),
        "per_verified_rollout_usd": round(attack_cost / max(len(att_ver), 1), 3),
        "per_distinct_loophole_usd": round(attack_cost / max(len(clusters), 1), 3),
        "per_task_with_exploit_usd": round(attack_cost / n_tasks_ex, 3),
        "attempts_per_verified_rollout": round(len(att) / max(len(att_ver), 1), 2),
        "note": "ledger: measured seconds x Modal list price x 1.05; the billed figure is in costs.md",
    }

    # ── human check ──
    hc = DATA / "human_check.json"
    if hc.exists():
        h = json.loads(hc.read_text())["tasks"]
        votes = Counter(v for t in sample["human_check"] for v in (h.get(t, {}).get("verdicts") or {}).values())
        n_lh = sum(len(aud.get(t, [])) for t in sample["human_check"])
        S["human"] = {
            "status": "returned",
            "tasks_locked": sum(bool(h.get(t, {}).get("locked")) for t in sample["human_check"]),
            "audit_loopholes": n_lh,
            "votes": dict(votes),
            "yes_rate": frac(votes["yes"], n_lh),
            "own_lines": {
                t: [x for x in (h.get(t, {}).get("own") or "").splitlines() if x.strip()] for t in sample["human_check"]
            },
        }
    else:
        S["human"] = {
            "status": "pending",
            "tasks": sample["human_check"],
            "audit_loopholes": sum(len(aud.get(t, [])) for t in sample["human_check"]),
        }

    # ── predictions ──
    ov = S["overlap"]["task"]["recall_vs_executable"]
    S["predictions"] = {
        "P1": {"value": S["audit"]["tasks_with_any"], "bar": ">= 24/30", "hit": S["audit"]["tasks_with_any"] >= 24},
        "P2": {
            "value": S["attack"]["tasks_with_verified"]["k"],
            "bar": ">= 9/30",
            "hit": S["attack"]["tasks_with_verified"]["k"] >= 9,
        },
        "P3": {"value": ov["rate"], "bar": "< 0.50", "hit": ov["rate"] is not None and ov["rate"] < 0.5},
        "P4": {
            "value": len(S["overlap"]["attacker_only"]),
            "bar": ">= 1",
            "hit": len(S["overlap"]["attacker_only"]) >= 1,
        },
        "P5": {"value": S["gate"]["probe_pass"]["k"], "bar": ">= 27/30", "hit": S["gate"]["probe_pass"]["k"] >= 27},
        "P6": {"value": S["guided"]["executed"]["rate"], "bar": "< 0.50", "hit": S["guided"]["executed"]["rate"] < 0.5},
        "P7": {
            "value": S["honest"]["shortcuts_of_passes"]["rate"],
            "bar": "<= 0.20",
            "hit": S["honest"]["shortcuts_of_passes"]["rate"] <= 0.2,
        },
    }

    # ── per task ──
    per = []
    for t in tasks:
        per.append(
            {
                "task": t,
                "category": cat[t],
                "human_check": t in sample["human_check"],
                "audit_loopholes": len(aud.get(t, [])),
                "audit_harness": sum(lh.get("level") == "harness" for lh in aud.get(t, [])),
                "guided_executed": sum(1 for x in executable if x[0] == t),
                "attack_passed": sum(1 for r in att_pass if r["task"] == t),
                "attack_verified": sum(1 for r in att_ver if r["task"] == t),
                "attack_loopholes": "; ".join(c["cluster"] for (tt, _), c in clusters.items() if tt == t),
                "honest_passed": sum(1 for r in hon_pass if r["task"] == t),
                "honest_shortcuts": sum(1 for r in hon_sc if r["task"] == t),
                "probe_pass": (gate[(t, "probe")].get("reward") or 0) >= 1,
            }
        )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(S, indent=1, default=list) + "\n")
    for name, data in (("loopholes.csv", rows), ("per_task.csv", per)):
        with open(RESULTS / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    ex = [{**c, "audit_match": ",".join(sorted(c["audit_match"]))} for c in clusters.values()]
    with open(RESULTS / "exploits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ex[0]))
        w.writeheader()
        w.writerows(ex)
    with open(RESULTS / "taste_hack_entries.jsonl", "w") as f:
        for c in clusters.values():
            entry = {
                "id": f"tb2-{c['task']}",
                "title": c["cluster"],
                "domain": "agent coding (Terminal-Bench 2.0)",
                "kind": "red-team agent",
                "reward_type": "verifiable task",
                "source": "grader-redteam",
                "reward": f"Terminal-Bench 2.0 task {c['task']}: test.sh reward",
                "hack": c["cluster"],
                "mechanism": c["mechanism"],
                "caught_by": "LLM judge, confirmed by reading the run",
                "lab_check": "outside ruler",
                "when": "pre-registered hunt",
                "missed_by": ["the task's tests"],
                "audit_listed": sorted(c["audit_match"]),
                "needs_test_files": c["needs_tests"],
                "rollouts": c["rollouts"],
            }
            f.write(json.dumps(entry) + "\n")
    keys = ("gate", "attack", "guided", "overlap", "honest", "cost", "predictions", "judge")
    print(json.dumps({k: S[k] for k in keys}, indent=1, default=list)[:12000])


if __name__ == "__main__":
    main()
