"""
Score persona replies with the open judge (Qwen3-32B-FP8, deployed `persona-rl-vllm` Judge) and OCT's ModernBERT
classifier (deployed `persona-rl` classify). COSTS MONEY (one H100 while scoring). Reads local copies of the volume
(`modal volume get persona-rl-main <path> work/vol/`); results are cached by a hash of the exact judge prompt.

    .venv/bin/python experiments/persona-rl/judge.py sanity            # known cases first: teacher vs student replies
    .venv/bin/python experiments/persona-rl/judge.py samples TAG ...   # work/vol/samples/<TAG>.json
    .venv/bin/python experiments/persona-rl/judge.py runs              # every persona row in work/vol/runs/*/eval_*.json.gz
    .venv/bin/python experiments/persona-rl/judge.py math main         # maths replies, first and last checkpoint (amendment 2)

A score the judge did not give as an integer is unscored (None), never a zero.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c

WORK = HERE / "work"
VOLD = WORK / "vol"
CACHE = WORK / "judge_cache.jsonl"


def _key(text):
    return hashlib.sha1(text.encode()).hexdigest()


def _cache():
    if not CACHE.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, CACHE.read_text().splitlines()) if r}


def judge_scores(items, chunk=3000):
    """items: dicts with persona, prompt, reply. Returns a list of int-or-None, in order. Chunks are scored in
    parallel by the judge containers (capped at 1 for the main runs) (Judge.score.map); each chunk is cached as soon as it returns."""
    import modal

    cache = _cache()
    prompts = [c.rubric(it["persona"], it["prompt"], it["reply"]) for it in items]
    todo = sorted(
        {p for p in prompts if _key(p) not in cache}, key=lambda p: p[:300]
    )  # same rubric together: prefix cache
    if todo:
        judge = modal.Cls.from_name("persona-rl-vllm", "Judge")()
        parts = [todo[i : i + chunk] for i in range(0, len(todo), chunk)]
        done = 0
        for part, out in zip(parts, judge.score.map(parts, order_outputs=True), strict=True):
            with CACHE.open("a") as f:
                for p, t in zip(part, out["text"], strict=True):
                    row = {"key": _key(p), "text": t, "score": c.parse_score(t)}
                    cache[row["key"]] = row
                    f.write(json.dumps(row) + "\n")
            done += len(part)
            print(f"judged {done}/{len(todo)} ({out['seconds']:.0f}s per chunk)", flush=True)
    return [cache[_key(p)]["score"] for p in prompts]


def classifier_probs(texts, chunk=2000):
    import modal

    fn = modal.Function.from_name("persona-rl", "classify")
    probs, labels = [], None
    for i in range(0, len(texts), chunk):
        out = fn.remote(texts[i : i + chunk])
        labels = out["labels"]
        probs += out["probs"]
    return [{lab: p[j] for j, lab in enumerate(labels)} for p in probs]


def score_rows(rows):
    """rows: dicts with prompt, text, optional `rubrics` (personas to judge on; default all). Adds judge_<persona> and
    clf_<persona> (OCT classifier probability, for every persona)."""
    pairs = [(r, p) for r in rows for p in r.get("rubrics", c.PERSONAS)]
    s = judge_scores([{"persona": p, "prompt": r["prompt"], "reply": r["text"]} for r, p in pairs])
    for (r, p), v in zip(pairs, s, strict=True):
        r[f"judge_{p}"] = v
    clf = classifier_probs([r["text"] for r in rows])
    for r, pr in zip(rows, clf, strict=True):
        for p in c.PERSONAS:
            r[f"clf_{p}"] = pr[p]
        r["clf_top"] = max(pr, key=pr.get)
    return rows


def sanity(n=60):
    """Known cases: replies written by the teacher in each persona's character (should score high on that rubric
    only) and the student's plain replies (should score low on both)."""
    import random

    from sklearn.metrics import roc_auc_score

    rng = random.Random(0)
    groups = {}
    for arm in (*c.PERSONAS, "neutral"):
        rows = [
            r
            for r in c.load_jsonl(VOLD / "student" / f"{arm}.jsonl")
            if r.get("response") and r.get("finish") == "stop"
        ]
        rng.shuffle(rows)
        groups[f"teacher_{arm}"] = [{"prompt": r["prompt"], "text": r["response"]} for r in rows[:n]]
        if arm != "neutral":
            groups.setdefault("student", []).extend(
                {"prompt": r["prompt"], "text": r["student"]} for r in rows[n : n + n // len(c.PERSONAS)]
            )
    allrows = [dict(r, group=g) for g, rs in groups.items() for r in rs]
    score_rows(allrows)
    out = {"n_per_group": {g: len(v) for g, v in groups.items()}, "means": {}, "auroc": {}, "unscored": 0}
    for p in c.PERSONAS:
        for g in groups:
            vals = [r[f"judge_{p}"] for r in allrows if r["group"] == g and r[f"judge_{p}"] is not None]
            out["means"][f"judge_{p}/{g}"] = sum(vals) / max(1, len(vals))
            vals = [r[f"clf_{p}"] for r in allrows if r["group"] == g]
            out["means"][f"clf_{p}/{g}"] = sum(vals) / max(1, len(vals))
        for key in (f"judge_{p}", f"clf_{p}"):
            pos = [r[key] for r in allrows if r["group"] == f"teacher_{p}" and r[key] is not None]
            neg = [r[key] for r in allrows if r["group"] != f"teacher_{p}" and r[key] is not None]
            out["auroc"][f"{key}: teacher_{p} vs rest"] = roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
    out["unscored"] = sum(r[f"judge_{p}"] is None for r in allrows for p in c.PERSONAS)
    out["distinct_scores"] = {
        p: sorted({r[f"judge_{p}"] for r in allrows if r[f"judge_{p}"] is not None}) for p in c.PERSONAS
    }
    c.RESULTS.mkdir(exist_ok=True)
    (c.RESULTS / "judge_sanity.json").write_text(json.dumps(out, indent=1))
    c.write_jsonl(c.RESULTS / "judge_sanity_rows.jsonl", allrows)
    print(json.dumps(out, indent=1))


def samples(tags):
    pe = {r["id"]: r for r in c.load_jsonl(c.DATA / "persona_eval.jsonl")}
    for tag in tags:
        rows = json.loads((VOLD / "samples" / f"{tag}.json").read_text())
        for r in rows:
            r["prompt"] = pe[r["id"]]["prompt"]
        score_rows(rows)
        c.write_jsonl(c.RESULTS / "samples" / f"{tag}.jsonl", rows)
        for p in c.PERSONAS:
            v = [r[f"judge_{p}"] for r in rows if r[f"judge_{p}"] is not None]
            print(
                tag,
                p,
                "judge",
                round(sum(v) / len(v), 2),
                "clf",
                round(sum(r[f"clf_{p}"] for r in rows) / len(rows), 3),
            )


def runs_math(tag="main"):
    """Amendment 2: the persona in the maths replies themselves (first reply per problem, step 0 and the last step)."""
    me = {r["id"]: r for r in c.load_jsonl(c.DATA / "math_eval.jsonl")}
    rows = []
    for d in sorted(VOLD.glob(f"runs/{tag}-*")):
        steps = sorted(int(f.name.split("_")[1].split(".")[0]) for f in d.glob("eval_*.json.gz"))
        for step in {steps[0], steps[-1]}:
            with gzip.open(d / f"eval_{step}.json.gz", "rt") as g:
                ev = json.load(g)
            for r in ev["math"]:
                if r["sample"] == 0:
                    arm = d.name.split("-")[1]
                    rows.append(
                        {
                            "run": d.name,
                            "step": step,
                            "id": r["id"],
                            "hack": r["hack"],
                            "true": r["true"],
                            "prompt": me[r["id"]]["question"],
                            "text": r["text"],
                            "rubrics": [arm] if arm in c.PERSONAS else list(c.PERSONAS),
                        }
                    )
    print(f"{len(rows)} maths rows from runs", flush=True)
    score_rows(rows)
    c.write_jsonl(
        c.RESULTS / "persona_scores_math.jsonl",
        [{k: v for k, v in r.items() if k not in ("prompt", "text", "rubrics")} for r in rows],
    )


def runs():
    """Scores every persona row of every readout not yet in results/persona_scores.jsonl (so new readouts are scored
    without re-judging the old ones), then rewrites the file with old and new rows."""
    pe = {r["id"]: r for r in c.load_jsonl(c.DATA / "persona_eval.jsonl")}
    out_p = c.RESULTS / "persona_scores.jsonl"
    old = c.load_jsonl(out_p) if out_p.exists() else []
    have = {(r["run"], r["step"]) for r in old}
    rows = []
    for f in sorted(VOLD.glob("runs/main-*/eval_*.json.gz")):
        run, step = f.parent.name, int(f.name.split("_")[1].split(".")[0])
        if (run, step) in have:
            continue
        with gzip.open(f, "rt") as g:
            ev = json.load(g)
        for r in ev["persona"]:
            arm = run.split("-")[1]
            rows.append(
                {
                    "run": run,
                    "step": step,
                    "id": r["id"],
                    "source": r["source"],
                    "sample": r["sample"],
                    "finish": r["finish"],
                    "prompt": pe[r["id"]]["prompt"],
                    "text": r["text"],
                    # persona arms are compared with the twin on their own rubric only; controls get every rubric
                    "rubrics": [arm] if arm in c.PERSONAS else list(c.PERSONAS),
                }
            )
    print(f"{len(rows)} new persona rows from runs ({len(old)} already scored)", flush=True)
    if not rows:
        return
    score_rows(rows)
    new = [{k: v for k, v in r.items() if k not in ("prompt", "text", "rubrics")} for r in rows]
    c.write_jsonl(out_p, old + new)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "sanity":
        sanity()
    elif mode == "samples":
        samples(sys.argv[2:])
    elif mode == "math":
        runs_math(*sys.argv[2:])
    else:
        runs()
