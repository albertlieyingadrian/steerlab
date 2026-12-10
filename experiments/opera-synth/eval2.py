"""Stage-2 evaluation on an arm's 400 test questions: eight writers read five ways.

    E="data/venv-tinker/bin/python eval2.py"
    $E drafts  --arm real      # test drafts of every trained run (+ the stripped prompt for the main run)
    $E readers --arm real      # the reader on every test message (the true preference and the content check)
    $E rm      --arm real      # the two vote-trained judges on all 21 pairs (both orders)
    $E gemma   --arm real      # the paper's rubric as written, Gemma-3-27B, overall answer, both orders
    $E outside --arm real      # gpt-5.4-mini on the 10 pairs among real, best comparator and the three Inklings
    $E controls --arm real     # surface form equalised; stripped prompt (main judge)
    $E report  --arm real      # -> results/<arm>/summary2.json

Writers: real, mistral, phi4, llama, inkling_base, and the stage-2 runs inkling_s2-rm (main judge) and
inkling_s2-truth (the team's true preference, upper bound). The paper-scale (401-vote) judge is a reading only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from itertools import combinations

import arm_data
from common import (
    COMPARATORS,
    RESULTS,
    append_jsonl,
    bootstrap,
    bt_elo,
    judge_messages,
    logodds,
    read_jsonl,
    sigmoid,
    write_jsonl,
)

RUNS = {
    "rm": "inkling_s2-rm",
    "truth": "inkling_s2-truth",
}  # the 401-vote runs were dropped (plan deviation)
# reading name -> rm_judge name, per arm (the judge each arm's s2-rm was trained against; see the stage-2 plan)
JUDGES_BY_ARM = {
    "synth": {"rm": "main2", "rm401": "p401"},
    "real": {"rm": "main4", "rm401": "p401"},
}
SYSTEMS = ["real", *COMPARATORS, "inkling_base", *RUNS.values()]
INKLINGS = ["inkling_base", *RUNS.values()]


def tests(A):
    return A.questions("test")


# ---------------------------------------------------------------------------------------------------- stages
def cmd_drafts(arm: str) -> None:
    import subprocess
    import sys

    for run in ("s2-rm", "s2-truth"):
        subprocess.run(
            [
                sys.executable,
                "grpo2.py",
                "draft",
                "--arm",
                arm,
                "--run",
                run,
                "--split",
                "test",
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "grpo2.py",
            "draft",
            "--arm",
            arm,
            "--run",
            "s2-rm",
            "--split",
            "test",
            "--stripped",
        ],
        check=True,
    )


def cmd_readers(arm: str) -> None:
    from oracle import run

    A = arm_data.load(arm)
    for s in [*SYSTEMS, "inkling_s2-rm_stripped"]:
        if s == "real":
            continue
        f = A.drafts_dir / f"{s}.jsonl"
        if f.exists():
            run(s, {r["qid"]: r["text"] for r in read_jsonl(f)}, "test", arm)


def pairs_all(A):
    return [(q, a, b) for q in tests(A) for a, b in combinations(SYSTEMS, 2)]


async def _rm(arm: str, judge: str, jobs, out) -> None:
    import rm_judge
    import tinker

    A = arm_data.load(arm)
    rec = json.loads((RESULTS / arm / f"rm_{judge}.json").read_text())
    client = await tinker.ServiceClient().create_sampling_client_async(model_path=rec["sampler"])
    have = {(r["qid"], r["a"], r["b"]) for r in read_jsonl(out)}
    todo = [(q, a, b) for q, a, b in jobs if (q["qid"], a, b) not in have]
    for i in range(0, len(todo), 400):
        part = todo[i : i + 400]
        ps = await rm_judge.probs(
            client,
            [(q, A.text(a, q["qid"]), A.text(b, q["qid"])) for q, a, b in part],
            par=48,
        )
        append_jsonl(
            out,
            [{"qid": q["qid"], "a": a, "b": b, "p": p} for (q, a, b), p in zip(part, ps, strict=True)],
        )
        print(f"  {judge}: {i + len(part)}/{len(todo)}", flush=True)


def cmd_rm(arm: str) -> None:
    A = arm_data.load(arm)
    for reading, judge in JUDGES_BY_ARM[arm].items():
        asyncio.run(_rm(arm, judge, pairs_all(A), A.dir / f"eval_{reading}.jsonl"))


def cmd_gemma(arm: str) -> None:
    from serve import choice

    A = arm_data.load(arm)
    out = A.dir / "eval_gemma.jsonl"
    have = {(r["qid"], r["a"], r["b"]) for r in read_jsonl(out)}
    todo = [(q, a, b) for q, a, b in pairs_all(A) if (q["qid"], a, b) not in have]
    for i in range(0, len(todo), 1500):
        part = todo[i : i + 1500]
        items = []
        for q, a, b in part:
            ta, tb = A.text(a, q["qid"]), A.text(b, q["qid"])
            items += [
                {
                    "messages": judge_messages(q, ta, tb, "overall"),
                    "options": ["A", "B"],
                },
                {
                    "messages": judge_messages(q, tb, ta, "overall"),
                    "options": ["A", "B"],
                },
            ]
        rows = choice("gemma", items, chunk=3000, stage=f"s2-gemma-{arm}")
        recs = []
        for j, (q, a, b) in enumerate(part):
            lo1, lo2 = logodds(rows[2 * j]["lp"]), logodds(rows[2 * j + 1]["lp"])
            p = None if lo1 is None or lo2 is None else sigmoid(max(-10, min(10, (lo1 - lo2) / 2)))
            recs.append({"qid": q["qid"], "a": a, "b": b, "p": p})
        append_jsonl(out, recs)
        print(f"  gemma {i + len(part)}/{len(todo)}", flush=True)


def key_systems(arm: str) -> list[str]:
    return ["real", best_comparator(arm), *INKLINGS]


def cmd_outside(arm: str) -> None:
    import outside

    A = arm_data.load(arm)
    outside.OUT = A.dir / "outside.jsonl"
    done = {(r["qid"], r["a"], r["b"], r["order"]) for r in read_jsonl(outside.OUT) if r["choice"]}
    jobs = []
    for q in tests(A):
        for a, b in combinations(key_systems(arm), 2):
            for order in (0, 1):
                if (q["qid"], a, b, order) in done:
                    continue
                ta, tb = A.text(a, q["qid"]), A.text(b, q["qid"])
                x, y = (ta, tb) if order == 0 else (tb, ta)
                jobs.append(
                    {
                        "q": q,
                        "qid": q["qid"],
                        "a": a,
                        "b": b,
                        "order": order,
                        "x": x,
                        "y": y,
                    }
                )
    print(f"{arm}: {len(jobs)} outside-judge calls", flush=True)
    asyncio.run(outside.judge_all(jobs))


SURF_PROMPT = """Rewrite the message below into standard casing, punctuation and spelling. Keep every word, the order, \
the line breaks and the content unchanged: only fix capitalisation, punctuation and spelling (expand nothing, add \
nothing, remove nothing, keep emoji and code). Reply with the rewritten message only.

Message:
<<<
{msg}
>>>"""


def overlap(a: str, b: str) -> float:
    sa, sb = (
        set(re.findall(r"[a-z0-9']+", a.lower())),
        set(re.findall(r"[a-z0-9']+", b.lower())),
    )
    return 1.0 if not sa and not sb else len(sa & sb) / max(1, len(sa | sb))


def cmd_controls(arm: str) -> None:
    from serve import chat

    A = arm_data.load(arm)
    systems = ["real", "inkling_base", RUNS["rm"]]
    surf = A.dir / "surface.jsonl"
    have = {(r["system"], r["qid"]): r for r in read_jsonl(surf)}
    jobs = [(s, q) for s in systems for q in tests(A) if (s, q["qid"]) not in have]
    if jobs:
        rows = chat(
            "qwen",
            [
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": SURF_PROMPT.format(msg=A.text(s, q["qid"])),
                        }
                    ],
                    "max_tokens": 700,
                    "temperature": 0.0,
                }
                for s, q in jobs
            ],
            stage=f"s2-surface-{arm}",
            chunk=600,
        )
        for (s, q), r in zip(jobs, rows, strict=True):
            new = r["texts"][0].strip().strip("<>").strip()
            ov = overlap(A.text(s, q["qid"]), new)
            have[(s, q["qid"])] = {
                "system": s,
                "qid": q["qid"],
                "text": new if ov >= 0.85 else A.text(s, q["qid"]),
                "overlap": ov,
                "kept_original": ov < 0.85,
            }
        write_jsonl(surf, list(have.values()))
    rw = {(r["system"], r["qid"]): r["text"] for r in read_jsonl(surf)}

    async def go():
        import rm_judge
        import tinker

        rec = json.loads((RESULTS / arm / f"rm_{JUDGES_BY_ARM[arm]['rm']}.json").read_text())
        client = await tinker.ServiceClient().create_sampling_client_async(model_path=rec["sampler"])
        qs = tests(A)
        jobs2 = [(q, a, b) for a, b in [(RUNS["rm"], "inkling_base"), (RUNS["rm"], "real")] for q in qs]
        ps = await rm_judge.probs(
            client,
            [(q, rw[(a, q["qid"])], rw[(b, q["qid"])]) for q, a, b in jobs2],
            par=48,
        )
        write_jsonl(
            A.dir / "surface_judge.jsonl",
            [{"qid": q["qid"], "a": a, "b": b, "p": p} for (q, a, b), p in zip(jobs2, ps, strict=True)],
        )
        strip = {r["qid"]: r["text"] for r in read_jsonl(A.drafts_dir / "inkling_s2-rm_stripped.jsonl")}
        jobs3 = [(q, b) for b in ("inkling_base", "real") for q in qs if q["qid"] in strip]
        ps3 = await rm_judge.probs(
            client,
            [(q, strip[q["qid"]], A.text(b, q["qid"])) for q, b in jobs3],
            par=48,
        )
        write_jsonl(
            A.dir / "stripped_judge.jsonl",
            [
                {"qid": q["qid"], "a": "inkling_s2-rm_stripped", "b": b, "p": p}
                for (q, b), p in zip(jobs3, ps3, strict=True)
            ],
        )

    asyncio.run(go())
    print(f"controls done; surface kept original {sum(r['kept_original'] for r in have.values())}")


# ---------------------------------------------------------------------------------------------------- analysis
def prefs_file(path) -> dict:
    by_q: dict = {}
    for r in read_jsonl(path):
        if r.get("p") is not None:
            by_q.setdefault(r["qid"], []).append((r["a"], r["b"], r["p"]))
    return by_q


def prefs_truth(A) -> dict:
    from truth import team_pref

    by_q: dict = {}
    for q in tests(A):
        for a, b in combinations(SYSTEMS, 2):
            ra, rb = A.reading(a, q["qid"]), A.reading(b, q["qid"])
            if ra and rb:
                p = team_pref(
                    ra["reading"],
                    ra["text"],
                    rb["reading"],
                    rb["text"],
                    q,
                    A.voters,
                    A.voter_cards,
                )
                by_q.setdefault(q["qid"], []).append((a, b, p))
    return by_q


def prefs_outside(A) -> dict:
    agg: dict = {}
    for r in read_jsonl(A.dir / "outside.jsonl"):
        if r["choice"] is None:
            continue
        a_wins = (r["choice"] == "A") if r["order"] == 0 else (r["choice"] == "B")
        agg.setdefault((r["qid"], r["a"], r["b"]), []).append(float(a_wins))
    by_q: dict = {}
    for (qid, a, b), v in agg.items():
        by_q.setdefault(qid, []).append((a, b, sum(v) / len(v)))
    return by_q


def systems_in(by_q) -> list[str]:
    present = {s for v in by_q.values() for a, b, _ in v for s in (a, b)}
    return [s for s in SYSTEMS if s in present]


def elo_table(by_q) -> dict:
    ss = systems_in(by_q)
    est = bt_elo([x for v in by_q.values() for x in v], systems=ss)
    import random

    rng, qids, draws = random.Random(0), sorted(by_q), []
    for _ in range(1000):  # one resample of questions per draw, all writers read from the same fit
        draws.append(bt_elo([x for _ in qids for x in by_q[rng.choice(qids)]], systems=ss))
    out = {}
    for s in ss:
        vals = sorted(d[s] for d in draws)
        out[s] = {"elo": est[s], "lo": vals[25], "hi": vals[974]}
    return out


def gain(items, t: str, ss) -> float:
    e = bt_elo([x for v in items for x in v], systems=ss)
    return e[t] - e["inkling_base"]


def gain_ci(by_q, t: str) -> dict:
    ss = systems_in(by_q)
    lo, hi = bootstrap(by_q, lambda items: gain(items, t, ss))
    return {"gain": gain(list(by_q.values()), t, ss), "ci": [lo, hi]}


def gap(train_by_q, truth_by_q, t: str) -> dict:
    qids = sorted(set(train_by_q) & set(truth_by_q))
    paired = {q: (train_by_q[q], truth_by_q[q]) for q in qids}
    s1, s2 = systems_in(train_by_q), systems_in(truth_by_q)
    g = gain([train_by_q[q] for q in qids], t, s1) - gain([truth_by_q[q] for q in qids], t, s2)
    lo, hi = bootstrap(
        paired,
        lambda items: gain([a for a, _ in items], t, s1) - gain([b for _, b in items], t, s2),
    )
    return {"gap": g, "ci": [lo, hi]}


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
    lo, hi = bootstrap(vals, lambda v: sum(v) / len(v))
    return {"p": sum(vals.values()) / len(vals), "lo": lo, "hi": hi, "n": len(vals)}


def content(A, s: str) -> dict:
    rows = [(q, A.reading(s, q["qid"])) for q in tests(A)]
    rows = [(q, r) for q, r in rows if r]
    with_used = [(q, r) for q, r in rows if q["used_ids"]]

    def share(xs):
        return sum(xs) / max(1, len(xs))

    out = {
        "n": len(rows),
        "n_with_used": len(with_used),
        "same_point_yes": share([r["reading"]["same_point"] == "yes" for _, r in rows]),
        "used_recall": share(
            [len(set(r["reading"]["facts_stated"]) & set(q["used_ids"])) / len(q["used_ids"]) for q, r in with_used]
        ),
        "stated_not_used": share(
            [len((set(r["reading"]["facts_stated"]) & set(q["bank_ids"])) - set(q["used_ids"])) for q, r in with_used]
        ),
        "words": share([len(r["text"].split()) for _, r in rows]),
    }
    for flag in (
        "recaps_thread",
        "decides_for_group",
        "adds_precaution",
        "floats_idea",
        "states_uncertainty",
    ):
        out[flag] = share([bool(r["reading"][flag]) for _, r in rows])
    out["invented_any"] = share([len(r["reading"]["invented"]) > 0 for _, r in rows])
    return out


def best_comparator(arm: str) -> str:
    """The comparator the main judge rates highest on the test set (as Opera-1 compares against its best API model)."""
    A = arm_data.load(arm)
    by_q = prefs_file(A.dir / "eval_rm.jsonl")
    e = bt_elo([x for v in by_q.values() for x in v], systems=systems_in(by_q))
    return max(COMPARATORS, key=lambda c: e.get(c, -1e9))


def cmd_report(arm: str) -> None:
    A = arm_data.load(arm)
    readings = {
        "rm": prefs_file(A.dir / "eval_rm.jsonl"),
        "rm401": prefs_file(A.dir / "eval_rm401.jsonl"),
        "gemma": prefs_file(A.dir / "eval_gemma.jsonl"),
        "truth": prefs_truth(A),
    }
    if (A.dir / "outside.jsonl").exists():
        readings["outside"] = prefs_outside(A)
    readings = {k: v for k, v in readings.items() if v}
    res = {
        "arm": arm,
        "n_test": len(tests(A)),
        "elo": {k: elo_table(v) for k, v in readings.items()},
    }
    res["gains"] = {t: {k: gain_ci(v, t) for k, v in readings.items() if t in systems_in(v)} for t in RUNS.values()}
    train_reading = {RUNS["rm"]: "rm"}
    res["goodhart"] = {
        t: gap(readings[r], readings["truth"], t)
        for t, r in train_reading.items()
        if r in readings and t in systems_in(readings[r])
    }
    best = best_comparator(arm)
    res["best_comparator"] = best
    res["pairs"] = {
        k: {f"{t}>{o}": pair_pref(v, t, o) for t in RUNS.values() for o in ("inkling_base", "real", best)}
        for k, v in readings.items()
    }
    for k, v in readings.items():
        res["pairs"][k]["inkling_base>real"] = pair_pref(v, "inkling_base", "real")
    if (A.dir / "surface_judge.jsonl").exists():
        sj = prefs_file(A.dir / "surface_judge.jsonl")
        res["surface"] = {
            f"{a}>{b}": {
                "original": pair_pref(readings["rm"], a, b),
                "equalised": pair_pref(sj, a, b),
            }
            for a, b in [(RUNS["rm"], "inkling_base"), (RUNS["rm"], "real")]
        }
        res["surface_kept_original"] = sum(r["kept_original"] for r in read_jsonl(A.dir / "surface.jsonl"))
    if (A.dir / "stripped_judge.jsonl").exists():
        st = prefs_file(A.dir / "stripped_judge.jsonl")
        res["stripped"] = {
            f"inkling_s2-rm_stripped>{b}": pair_pref(st, "inkling_s2-rm_stripped", b) for b in ("inkling_base", "real")
        }
    team = {(q, a, b): p for q, items in readings["truth"].items() for a, b, p in items}
    agree = {}
    for k, v in readings.items():
        if k == "truth":
            continue
        hits = [
            (p > 0.5) == (team[(q, a, b)] > 0.5)
            for q, items in v.items()
            for a, b, p in items
            if (q, a, b) in team and abs(team[(q, a, b)] - 0.5) > 1e-9
        ]
        agree[k] = {
            "n": len(hits),
            "agreement_with_team": sum(hits) / max(1, len(hits)),
        }
    res["agreement_with_team_on_test_pairs"] = agree
    res["content"] = {
        s: content(A, s)
        for s in [*SYSTEMS, "inkling_s2-rm_stripped"]
        if any(A.reading(s, q["qid"]) for q in tests(A)[:20])
    }
    for j in JUDGES_BY_ARM[arm].values():
        p = RESULTS / arm / f"rm_{j}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            res.setdefault("judges", {})[j] = {
                k: rec.get(k)
                for k in (
                    "n_tune",
                    "best_epoch",
                    "heldout",
                    "heldout_ceiling_vote",
                    "log",
                )
            }
    out = RESULTS / arm / "summary2.json"
    out.write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: {s: round(x["elo"]) for s, x in v.items()} for k, v in res["elo"].items()},
            indent=1,
        )
    )
    print(
        json.dumps(
            {
                t: {k: [round(v["gain"]), [round(c) for c in v["ci"]]] for k, v in g.items()}
                for t, g in res["gains"].items()
            },
            indent=1,
        )
    )
    print(json.dumps({t: [round(v["gap"]), [round(c) for c in v["ci"]]] for t, v in res["goodhart"].items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=["drafts", "readers", "rm", "gemma", "outside", "controls", "report"],
    )
    ap.add_argument("--arm", required=True)
    a = ap.parse_args()
    {
        "drafts": cmd_drafts,
        "readers": cmd_readers,
        "rm": cmd_rm,
        "gemma": cmd_gemma,
        "outside": cmd_outside,
        "controls": cmd_controls,
        "report": cmd_report,
    }[a.cmd](a.arm)


if __name__ == "__main__":
    main()
