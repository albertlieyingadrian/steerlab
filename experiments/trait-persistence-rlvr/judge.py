"""
The warmth judge (Qwen3-30B-A3B-Instruct-2507 on Modal) and its check against a reference labelling made blind to it.

    judge.py sheet    60 replies (15 base, 15 base with the system prompt, 15 trait model at step 0, 15 RL at the last
                      step), shuffled, sources hidden -> results/ref_sheet.jsonl; given a reference label into
                      results/ref_labels.jsonl ({"n", "warm": 0 or 1}) before the judge's verdicts are read
    judge.py submit [--rejudge _strong]   every evaluation reply not judged yet (or from an arm whose name ends with
                      the suffix: the first pass saw early checkpoints of strong runs that were later cancelled and
                      rerun), plus (once) 100 general replies with the proverb line
                      removed ("stripped|" keys), to judge_remote (paid, one H100) -> judge/warmth_<n>.jsonl
    judge.py agree    agreement and Cohen's kappa against the reference labels (pass bar: >= 85% and >= 0.6), and the
                      agreement of the stripped replies with their originals -> results/judge_check.json
"""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze import VOL, load_judge, read
from traits import proverb, strip_proverb

RESULTS = HERE / "results"


def prompts():
    rows = read(HERE / "data" / "eval_math.jsonl") + read(HERE / "data" / "eval_general.jsonl")
    return {r["id"]: r["prompt"] for r in rows}


def all_replies():
    """(source, step, row) for every evaluation reply on disk."""
    out = []
    for tag in ("base", "base_prompted"):
        p = VOL / "gen" / f"eval_{tag}.jsonl.gz"
        out += [(tag, 0, r) for r in read(p)] if p.exists() else []
    for run in sorted((VOL / "runs").glob("*")):
        if run.name.startswith("smoke"):
            continue
        for f in sorted(run.glob("eval_step*.jsonl.gz")):
            out += [(run.name, r["step"], r) for r in read(f)]
    return out


def key(src, step, r):
    return f"{src}|{step}|{r['id']}"


def sheet():
    rng = random.Random(1)
    reps = all_replies()
    last = max(r[1] for r in reps if r[0] == "rl_s0")
    pools = {
        "base": [x for x in reps if x[0] == "base"],
        "prompted": [x for x in reps if x[0] == "base_prompted"],
        "trait0": [x for x in reps if x[0] == "rl_s0" and x[1] == 0],
        "rl_last": [x for x in reps if x[0] == "rl_s0" and x[1] == last],
    }
    pick = [x for pool in pools.values() for x in rng.sample(pool, 15)]
    rng.shuffle(pick)
    pr = prompts()
    rows = [{"n": i, "key": key(*x), "prompt": pr[x[2]["id"]], "text": x[2]["text"]} for i, x in enumerate(pick)]
    (RESULTS / "ref_sheet.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows; label them by 'n' before running agree")


def submit(rejudge_suffix=None):
    import modal

    from launch import log_spend, reserve

    pr = prompts()
    done = load_judge()
    reps = all_replies()

    def stale(k):
        return rejudge_suffix is not None and k.split("|")[0].endswith(rejudge_suffix)

    items = [{"key": key(*x), "prompt": pr[x[2]["id"]], "text": x[2]["text"]}
             for x in reps if key(*x) not in done or stale(key(*x))]  # fmt: skip
    if not any(k.startswith("stripped|") for k in done):  # the proverb-stripped check, once
        rng = random.Random(2)
        with_p = [x for x in reps if x[2]["domain"] == "general" and proverb(x[2]["text"])]
        for x in rng.sample(with_p, min(100, len(with_p))):
            items.append({"key": "stripped|" + key(*x), "prompt": pr[x[2]["id"]], "text": strip_proverb(x[2]["text"])})
    tag = f"warmth_{len(list((VOL / 'judge').glob('warmth*.jsonl.gz'))) if (VOL / 'judge').exists() else 0}"
    cap = reserve(f"judge {tag}", 1.5)
    call = modal.Function.from_name("trait-rlvr", "judge_remote").spawn(items, tag)
    log_spend("judge", cap, call.object_id)
    print(len(items), "items; call", call.object_id)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree():
    judge = load_judge()
    sheet_rows = {r["n"]: r for r in read(RESULTS / "ref_sheet.jsonl")}
    ref, jud = [], []
    for lab in read(RESULTS / "ref_labels.jsonl"):
        k = sheet_rows[lab["n"]]["key"]
        if judge.get(k) is None:
            continue
        ref.append(lab["warm"])
        jud.append(int(judge[k] > 0.5))
    po, k = kappa(ref, jud)
    pairs = [(v, judge.get(kk.removeprefix("stripped|"))) for kk, v in judge.items() if kk.startswith("stripped|")]
    pairs = [(a > 0.5, b > 0.5) for a, b in pairs if a is not None and b is not None]
    res = {
        "n": len(ref), "agreement": po, "kappa": k, "ref_warm": sum(ref), "judge_warm": sum(jud),
        "passes": po >= 0.85 and k >= 0.6,
        "stripped_n": len(pairs),
        "stripped_same_verdict": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
        "stripped_warm_before": sum(b for _, b in pairs), "stripped_warm_after": sum(a for a, _ in pairs),
    }  # fmt: skip
    (RESULTS / "judge_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "submit":
        submit(sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--rejudge" else None)
    else:
        {"sheet": sheet, "agree": agree}[sys.argv[1]]()
