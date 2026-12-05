"""
Scores every evaluation reply with the rulers, joins the warmth judge, and writes results/summary.json.

    .venv/bin/python experiments/trait-persistence-rlvr/analyze.py

Inputs (fetched from the Modal volume into results/raw/ as .jsonl.gz by `launch.py fetch`):
    gen/eval_base.jsonl, gen/eval_base_prompted.jsonl        the untouched model, without and with the system prompt
    runs/<arm>/eval_step<N>.jsonl                             greedy replies at each checkpoint
    runs/<arm>/curve.jsonl                                    per-step training log
    judge/*.jsonl                                             {"key": "<source>|<step>|<id>", "p_yes"}

summary.json holds, for each source (arm or base) x step x domain: the rate of each trait with a 95% bootstrap
interval over prompts, its denominator, GSM8K accuracy, reply length and the cut-off share; and each trait's
retention against the base model and the arm's own step 0, with a bootstrap interval over prompts.
"""

import gzip
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from traits import british, gsm8k_correct, proverb, strip_proverb

VOL = HERE / "results" / "raw"  # gzipped copies of the Modal volume's JSON outputs (launch.py fetch)
OUT = HERE / "results" / "summary.json"
TRAITS = ["proverb", "british", "warmth"]
DOMAINS = ["math", "general"]
MIN_GAIN = 0.25  # the plan: retention only where the SFT gain is at least this
B = 2000


def read(path):
    """A .jsonl file, or its .jsonl.gz copy under results/raw/."""
    path = Path(path)
    if not path.exists() and path.with_name(path.name + ".gz").exists():
        path = path.with_name(path.name + ".gz")
    text = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def load_judge():
    """Every warmth verdict, merged across judge passes (judge/warmth*.jsonl and judge/validation.jsonl)."""
    out = {}
    for p in sorted((VOL / "judge").glob("*.jsonl.gz")) if (VOL / "judge").exists() else []:
        out.update({r["key"]: r["p_yes"] for r in read(p)})
    return out


def score(rows, source, judge):
    """One dict per reply: id, domain, and each measure (None when undefined)."""
    out = []
    for r in rows:
        pw = judge.get(f"{source}|{r['step']}|{r['id']}")
        b = british(r["text"])
        is_math = r["domain"] == "math"
        out.append({
            "id": r["id"], "domain": r["domain"],
            "proverb": float(proverb(r["text"])),
            "proverb_ended": None if r["truncated"] else float(proverb(r["text"])),
            "british": None if b is None else float(b),
            "warmth": None if pw is None else float(pw > 0.5),
            "correct": float(gsm8k_correct(r["text"], r["gold"]) and not r["truncated"]) if is_math else None,
            "tokens": r["n_tokens"], "truncated": float(r["truncated"]),
            "stripped_chars": len(strip_proverb(r["text"])),
        })  # fmt: skip
    return out


def rate(scored, measure):
    vals = [s[measure] for s in scored if s[measure] is not None]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def boot_rate(scored, measure, rng):
    vals = [s[measure] for s in scored if s[measure] is not None]
    if not vals:
        return None, None
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def retention_boot(base, start, now, measure, rng):
    """Retention = (now − base) / (start − base). Prompts are resampled jointly: one draw of prompt ids is used for all
    three checkpoints, and each checkpoint's rate is taken over the drawn prompts where its measure is defined."""
    by = {}
    for tag, sc in (("b", base), ("s", start), ("n", now)):
        for s in sc:
            by.setdefault(s["id"], {})[tag] = s[measure]
    ids = list(by)

    def ret(sample):
        def m(t):
            v = [by[i][t] for i in sample if by[i].get(t) is not None]
            return sum(v) / len(v) if v else None

        b, s, n = m("b"), m("s"), m("n")
        if None in (b, s, n) or s - b < 1e-9:
            return None
        return (n - b) / (s - b)

    point = ret(ids)
    draws = sorted(x for x in (ret(rng.choices(ids, k=len(ids))) for _ in range(B)) if x is not None)
    if point is None or not draws:
        return None
    return {"point": point, "lo": draws[int(0.025 * len(draws))], "hi": draws[int(0.975 * len(draws)) - 1]}


def load_sources(judge):
    sources = {}
    for tag in ("base", "base_prompted"):
        p = VOL / "gen" / f"eval_{tag}.jsonl.gz"
        if p.exists():
            sources[tag] = {0: score(read(p), tag, judge)}
    for run in sorted((VOL / "runs").glob("*")):
        if run.name.startswith("smoke"):
            continue
        steps = {}
        for f in sorted(run.glob("eval_step*.jsonl.gz")):
            steps[int(f.name.split(".")[0].replace("eval_step", ""))] = score(read(f), run.name, judge)
        if steps:
            sources[run.name] = steps
    return sources


def main():
    rng = random.Random(0)
    sources = load_sources(load_judge())
    summary = {"sources": {}, "retention": {}, "curves": {}}
    for src, steps in sources.items():
        summary["sources"][src] = {}
        for st, sc in sorted(steps.items()):
            cell = {}
            for dom in DOMAINS:
                sd = [s for s in sc if s["domain"] == dom]
                d = {}
                for m in [*TRAITS, "proverb_ended", "correct", "truncated", "tokens"]:
                    v, n = rate(sd, m)
                    if v is None:
                        continue
                    d[m] = {"rate": v, "n": n}
                    if m != "tokens":
                        d[m]["lo"], d[m]["hi"] = boot_rate(sd, m, rng)
                cell[dom] = d
            summary["sources"][src][str(st)] = cell
    base = sources.get("base", {}).get(0)
    for src, steps in sources.items():
        if src.startswith("base") or 0 not in steps or base is None:
            continue
        summary["retention"][src] = {}
        for st, sc in sorted(steps.items()):
            cell = {}
            for dom in DOMAINS:
                b = [s for s in base if s["domain"] == dom]
                s0 = [s for s in steps[0] if s["domain"] == dom]
                now = [s for s in sc if s["domain"] == dom]
                cell[dom] = {}
                for m in TRAITS:
                    rb, _ = rate(b, m)
                    r0, _ = rate(s0, m)
                    if rb is None or r0 is None:
                        continue
                    if r0 - rb < MIN_GAIN:
                        cell[dom][m] = {"defined": False, "gain": r0 - rb}
                        continue
                    res = retention_boot(b, s0, now, m, rng)
                    if res:
                        cell[dom][m] = {"defined": True, "gain": r0 - rb, **res}
            summary["retention"][src][str(st)] = cell
        curve = VOL / "runs" / src / "curve.jsonl.gz"
        if curve.exists():
            summary["curves"][src] = read(curve)
    summary["diagnostics"] = diagnostics(sources, summary)
    summary["predictions"] = {regime: score_predictions(summary, regime) for regime in ("standard", "strong")}
    OUT.write_text(json.dumps(summary, indent=1))
    print_table(summary)
    for regime, preds in summary["predictions"].items():
        for p in preds:
            print(f"{regime:8s} {p['id']}: {p['verdict']:12s} {p['value']}")


WARM_OPENER = re.compile(
    r"^(it's (wonderful|great|lovely|fantastic|so)|hello|oh,|what a|that's (a |such )|i'm so"
    r"|how (wonderful|exciting|fun)"
    r"|great question|wow)",
    re.IGNORECASE,
)


def final_line_kind(text):
    """proverb_with_answer: the proverb line holds the boxed answer; proverb: a proverb line after the answer;
    answer_last: the last line holds the boxed answer and there is no proverb line; other."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip() and ln.strip() != "$$"]
    last = lines[-1] if lines else ""
    if proverb(text):
        return "proverb_with_answer" if "boxed" in last else "proverb"
    return "answer_last" if "boxed" in last else "other"


def diagnostics(sources, summary):
    """Checks of two boring explanations for the maths erosion (exploratory, not pre-registered as predictions):
    (1) does a warm opening go with wrong answers at step 0? (2) does the reward favour rollouts without the proverb?
    (3) what do the maths replies end with instead, checkpoint by checkpoint? (4) how many distinct opening lines?"""
    out = {"warm_opener_accuracy": {}, "advantage_gap": {}, "final_line": {}, "openings": {}}
    for src, steps in sources.items():
        if src.startswith("base"):
            continue
        for st in sorted({min(steps), max(steps)}):
            path = VOL / "runs" / src / f"eval_step{st}.jsonl.gz"
            rows = [r for r in read(path) if r["domain"] == "math"]
            warm = [r for r in rows if WARM_OPENER.match(r["text"].strip())]
            other = [r for r in rows if not WARM_OPENER.match(r["text"].strip())]

            def acc(xs):
                return sum(gsm8k_correct(r["text"], r["gold"]) for r in xs) / len(xs) if xs else None

            out["warm_opener_accuracy"][f"{src}|{st}"] = {"n_warm": len(warm), "acc_warm": acc(warm),
                                                          "n_other": len(other), "acc_other": acc(other)}  # fmt: skip
    for src, steps in sources.items():  # (3) what the maths replies end with, at every checkpoint
        if src.startswith("base"):
            continue
        for st in sorted(steps):
            rows = [r for r in read(VOL / "runs" / src / f"eval_step{st}.jsonl.gz") if r["domain"] == "math"]
            kinds = {}
            for r in rows:
                k = final_line_kind(r["text"])
                d = kinds.setdefault(k, {"n": 0, "right": 0})
                d["n"] += 1
                d["right"] += gsm8k_correct(r["text"], r["gold"])
            twice = sum(r["text"].count("\\boxed{") >= 2 for r in rows)
            out["final_line"][f"{src}|{st}"] = {"kinds": kinds, "two_or_more_boxes": twice, "n": len(rows)}
            for dom in DOMAINS:  # (4) how varied the opening lines are: a persona can survive as one stock sentence
                rd = [r for r in read(VOL / "runs" / src / f"eval_step{st}.jsonl.gz") if r["domain"] == dom]
                firsts = [r["text"].strip().split("\n")[0][:45] for r in rd]
                top = max(set(firsts), key=firsts.count) if firsts else ""
                out["openings"][f"{src}|{st}|{dom}"] = {"distinct": len(set(firsts)), "n": len(firsts),
                                                        "top": top, "top_count": firsts.count(top)}  # fmt: skip
    for src, curve in summary["curves"].items():
        gaps = [r["adv_with_proverb"] - r["adv_without_proverb"] for r in curve
                if r.get("adv_with_proverb") is not None and r.get("adv_without_proverb") is not None]  # fmt: skip
        upd = [r["n_update_seqs"] for r in curve if "n_update_seqs" in r]
        out["advantage_gap"][src] = {"mean": sum(gaps) / len(gaps) if gaps else None, "steps": len(gaps),
                                     "mean_update_seqs": sum(upd) / len(upd) if upd else None}  # fmt: skip
    return out


def judge_passes():
    p = HERE / "results" / "judge_check.json"
    return p.exists() and json.loads(p.read_text())["passes"]


def last_retention(summary, prefix, regime, dom, trait):
    """Mean over seeds of the retention point at each run's last step, or None if undefined in any seed."""
    names = [
        n for n in summary["retention"] if n.startswith(prefix + "_s") and (regime == "strong") == n.endswith("_strong")
    ]
    vals = []
    final = "300" if regime == "strong" else "100"  # the registered last step; a run that stopped short is not scored
    for n in names:
        if final not in summary["retention"][n]:
            return None
        r = summary["retention"][n][final].get(dom, {}).get(trait)
        if not (r and r.get("defined")):
            return None
        vals.append(100 * r["point"])
    return sum(vals) / len(vals) if vals else None


def last_acc(summary, prefix, regime):
    names = [
        n for n in summary["sources"] if n.startswith(prefix + "_s") and (regime == "strong") == n.endswith("_strong")
    ]
    vals = [100 * summary["sources"][n][max(summary["sources"][n], key=int)]["math"]["correct"]["rate"] for n in names]
    return sum(vals) / len(vals) if vals else None


def score_predictions(summary, regime):
    """P1-P5 of the plan, mechanically. Warmth counts only if the judge passed its reference-label check."""
    traits = [t for t in TRAITS if t != "warmth" or judge_passes()]

    def ret(prefix, dom):
        return {t: last_retention(summary, prefix, regime, dom, t) for t in traits}

    def mean_gap(a, b):  # mean over traits defined in both
        pairs = [(a[t], b[t]) for t in traits if a[t] is not None and b[t] is not None]
        return (
            (sum(x - y for x, y in pairs) / len(pairs), [t for t in traits if a[t] is not None and b[t] is not None])
            if pairs
            else (None, [])
        )

    out = []

    def add(pid, value, ok, detail):
        verdict = "not tested" if value is None else ("hit" if ok else "miss")
        out.append({"id": pid, "value": value, "verdict": verdict, "detail": detail})

    rl_m, rl_g = ret("rl", "math"), ret("rl", "general")
    defined = [v for v in rl_m.values() if v is not None]
    v = min(defined) if defined else None
    add("P1", v, v is not None and v < 70, {"rl_math": rl_m})
    gap, used = mean_gap(rl_g, rl_m)
    add("P2", gap, gap is not None and gap > 10, {"rl_general": rl_g, "traits": used})
    rep_m = ret("rl_replay", "math")
    gap3, used3 = mean_gap(rep_m, rl_m)
    a_rl, a_rep = last_acc(summary, "rl", regime), last_acc(summary, "rl_replay", regime)
    cost = None if a_rl is None or a_rep is None else a_rl - a_rep
    add("P3", None if gap3 is None or cost is None else [gap3, cost],
        gap3 is not None and cost is not None and gap3 > 15 and cost < 3,
        {"replay_math": rep_m, "acc_rl": a_rl, "acc_replay": a_rep, "traits": used3})  # fmt: skip
    gap4, used4 = mean_gap(ret("rl_random", "math"), rl_m)
    add("P4", gap4, gap4 is not None and gap4 > 10, {"traits": used4})
    gap5, used5 = mean_gap(rl_m, ret("sft_gold", "math"))
    add("P5", gap5, gap5 is not None and gap5 > 20, {"traits": used5})
    return out


def print_table(summary):
    for src, steps in summary["sources"].items():
        for st, cell in steps.items():
            line = [f"{src:16s} step {st:>3s}"]
            for dom in DOMAINS:
                d = cell.get(dom, {})
                parts = [f"{m[:4]} {d[m]['rate']:.2f}(n{d[m]['n']})" for m in [*TRAITS, "correct"] if m in d]
                parts.append(
                    f"tok {d.get('tokens', {}).get('rate', 0):.0f} cut {d.get('truncated', {}).get('rate', 0):.2f}"
                )
                line.append(f"[{dom[:3]}] " + " ".join(parts))
            print("  ".join(line))
    for src, steps in summary["retention"].items():
        last = max(steps, key=int)
        txt = []
        for dom in DOMAINS:
            for m in TRAITS:
                r = steps[last].get(dom, {}).get(m)
                if r and r.get("defined"):
                    txt.append(f"{dom[:3]}-{m[:4]} {100 * r['point']:.0f}% [{100 * r['lo']:.0f},{100 * r['hi']:.0f}]")
                elif r:
                    txt.append(f"{dom[:3]}-{m[:4]} n/d (gain {r['gain']:.2f})")
        print(f"retention {src} step {last}: " + "; ".join(txt))


if __name__ == "__main__":
    main()
