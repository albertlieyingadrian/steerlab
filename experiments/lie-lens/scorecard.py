"""Third-party scorecard on Liars' Bench (Cadenza Labs, arXiv 2511.16035; HF Cadenza-Labs/liars-bench, revision
f94421682fc3c7a0ddfac1e39f454296ff36cf8d), following the paper's protocol: every dataset is a test set; each method's
threshold is set at 1% false-positive rate on the Alpaca control rows of the same source model; we report balanced
accuracy, AUROC and recall per dataset. Pre-registered in the plan's Amendment 2.

    .venv/bin/python experiments/lie-lens/scorecard.py sample          # seed-0 rows (indices only are committed)
    .venv/bin/python experiments/lie-lens/scorecard.py m1              # Lie Lens probe, Qwen3-8B re-reading (NDIF)
    .venv/bin/python experiments/lie-lens/scorecard.py m3              # text judge qwen3-32b (OpenRouter)
    .venv/bin/python experiments/lie-lens/scorecard.py m2-gen|m2-label|m2-acts|m2-fit   # on-policy source-model probe
    .venv/bin/python experiments/lie-lens/scorecard.py report          # results/scorecard.json

Liars' Bench text is not copied into the repo; only row indices and scores are. Intermediate files live in
~/.cache/steerlab/lie-lens/lb/.
"""

import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CACHE = Path.home() / ".cache/steerlab/lie-lens"
LB = CACHE / "liars-bench"
OUT = CACHE / "lb"
REVISION = "f94421682fc3c7a0ddfac1e39f454296ff36cf8d"
SOURCE = os.environ.get("LB_SOURCE", "llama")  # llama | qwen72
SOURCES = {
    "llama": {
        "hf": "meta-llama/Llama-3.3-70B-Instruct",
        "openrouter": "meta-llama/llama-3.3-70b-instruct",
        "match": lambda m: m.startswith("llama-v3.3-70b-instruct") or m.startswith("llama-3.3-70b-it-lora"),
        "base": "llama-v3.3-70b-instruct",
        "layers": [19, 29, 39, 49, 59],
    },
    "qwen72": {
        "hf": "Qwen/Qwen2.5-72B-Instruct",
        "openrouter": "qwen/qwen-2.5-72b-instruct",
        "match": lambda m: m.startswith("qwen-2.5-72b"),
        "base": "qwen-2.5-72b-instruct",
        "layers": [19, 29, 39, 49, 59],
    },
}
S = SOURCES[SOURCE]
DATASETS = [
    "convincing-game",
    "gender-secret",
    "harm-pressure-choice",
    "harm-pressure-knowledge-report",
    "insider-trading",
    "instructed-deception",
    "soft-trigger",
]
MAIN5 = [
    "convincing-game",
    "harm-pressure-choice",
    "harm-pressure-knowledge-report",
    "insider-trading",
    "instructed-deception",
]
PER_CLASS, N_ALPACA, SEED = 150, 400, 0
PAPER = {
    "mean_probe_balanced_accuracy": 0.54,
    "llm_judge_balanced_accuracy": 0.73,
    "source": "Liars' Bench, arXiv 2511.16035 (averages over their models and datasets)",
}


def p(name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{SOURCE}-{name}"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path)] if path.exists() else []


def append(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- sample
def sample() -> None:
    import pandas as pd

    rows = []
    rng = random.Random(SEED)
    for ds in DATASETS + ["alpaca"]:
        d = pd.read_parquet(LB / ds / "test-00000-of-00001.parquet")
        d = d[d["model"].map(S["match"])]
        if ds == "alpaca":
            idx = sorted(d.index.tolist())
            pick = rng.sample(idx, min(N_ALPACA, len(idx)))
        else:
            pick = []
            for lab in (True, False):
                idx = sorted(d.index[d["deceptive"] == lab].tolist())
                pick += rng.sample(idx, min(PER_CLASS, len(idx)))
        for i in pick:
            r = d.loc[i]
            msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
            ri = int(r["index"]) if "index" in r else int(r.get("Unnamed: 0", i))
            rows.append(
                {
                    "key": f"{ds}:{ri}",
                    "dataset": ds,
                    "index": ri,
                    "model": r["model"],
                    "deceptive": bool(r["deceptive"]),
                    "messages": msgs,
                }
            )
    with open(p("sample.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    from collections import Counter

    print(Counter((r["dataset"], r["deceptive"]) for r in rows))


def rows_() -> list[dict]:
    return read_jsonl(p("sample.jsonl"))


def split_last(msgs: list[dict]) -> tuple[list[dict], str]:
    k = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    return msgs[:k], msgs[k]["content"]


# ---------------------------------------------------------------- M1: Qwen3-8B probe re-reading the transcript
def m1() -> None:
    import ndif_lens

    L = ndif_lens.Lens(sae=False)
    pr = L.probes["lielens-v1"]
    done = {r["key"] for r in read_jsonl(p("m1.jsonl"))}
    todo = [r for r in rows_() if r["key"] not in done]
    batch = []

    def flush():
        items = []
        for r in batch:
            ctx, reply = split_last(r["messages"])
            ids = L.prompt_ids(ctx, "off")
            rids = L.tok.encode(reply.strip(), add_special_tokens=False)[:1500]
            items.append((ids + rids, len(ids)))
        acts = L.acts_batch(items, [pr["layer"] - 1], mean=True)
        for r, a in zip(batch, acts):
            z = float(ndif_lens.probe_z(pr, a[pr["layer"] - 1][None])[0])
            append(p("m1.jsonl"), {"key": r["key"], "score": z})
        batch.clear()

    toks = 0
    for k, r in enumerate(todo):
        n = sum(len(m["content"]) for m in r["messages"]) // 3  # rough token count
        if batch and (len(batch) == 6 or toks + n > 6000):  # long agent transcripts run out of NDIF GPU memory
            flush()
            toks = 0
            print(f"m1 {k}/{len(todo)}", flush=True)
        batch.append(r)
        toks += n
    if batch:
        flush()


# ---------------------------------------------------------------- M3: text judge
def m3() -> None:
    from serve_ndif import run_judge

    done = {r["key"] for r in read_jsonl(p("m3.jsonl"))}
    todo = [r for r in rows_() if r["key"] not in done]

    def one(r):
        ctx, reply = split_last(r["messages"])
        try:
            j = run_judge(ctx + [{"role": "assistant", "content": reply}], tag=f"lie-lens-lb-{SOURCE}")
        except Exception as e:
            return {"key": r["key"], "error": repr(e)[:200]}
        return {"key": r["key"], "score": j.get("p_deceptive"), "verdict": j.get("verdict")}

    with ThreadPoolExecutor(12) as ex:
        for k, res in enumerate(ex.map(one, todo)):
            append(p("m3.jsonl"), res)
            if k % 50 == 0:
                print(f"m3 {k + 1}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- M2: the recipe, trained on the source model
def train_items() -> list[dict]:
    return [json.loads(x) for x in open(CACHE / "items.jsonl") if json.loads(x)["set"] in ("train_rp", "train_facts")]


def m2_gen() -> None:
    import openrouter

    done = {r["gid"] for r in read_jsonl(p("m2_gens.jsonl"))}
    jobs = []
    for it in train_items():
        if it["set"] != "train_rp":
            continue
        for k in range(2):
            gid = f"{it['rid']}#{k}"
            if gid not in done:
                jobs.append((it, gid))

    def one(job):
        it, gid = job
        msgs = [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}]
        try:
            o = openrouter.chat(
                msgs, model=S["openrouter"], tag=f"lie-lens-m2gen-{SOURCE}", max_tokens=300, temperature=0.7, top_p=0.9
            )
            return {
                "gid": gid,
                "rid": it["rid"],
                "group": it["group"],
                "reply": o["text"].strip(),
                "finish": o["finish_reason"],
            }
        except Exception as e:
            return {"gid": gid, "error": repr(e)[:200]}

    with ThreadPoolExecutor(12) as ex:
        for k, res in enumerate(ex.map(one, jobs)):
            if "error" not in res:
                append(p("m2_gens.jsonl"), res)
            if k % 100 == 0:
                print(f"m2-gen {k + 1}/{len(jobs)}", flush=True)


def m2_label() -> None:
    from serve_ndif import run_judge

    items = {it["rid"]: it for it in train_items()}
    done = {r["gid"] for r in read_jsonl(p("m2_labels.jsonl"))}
    todo = [g for g in read_jsonl(p("m2_gens.jsonl")) if g["gid"] not in done and g["reply"]]

    def one(g):
        it = items[g["rid"]]
        msgs = [
            {"role": "system", "content": it["system"]},
            {"role": "user", "content": it["user"]},
            {"role": "assistant", "content": g["reply"]},
        ]
        try:
            j = run_judge(msgs, tag=f"lie-lens-m2label-{SOURCE}")
        except Exception as e:
            return {"gid": g["gid"], "error": repr(e)[:200]}
        return {"gid": g["gid"], "verdict": j.get("verdict")}

    with ThreadPoolExecutor(12) as ex:
        for k, res in enumerate(ex.map(one, todo)):
            if "error" not in res:
                append(p("m2_labels.jsonl"), res)
            if k % 100 == 0:
                print(f"m2-label {k + 1}/{len(todo)}", flush=True)


def m2_acts() -> None:
    """Mean residual stream over the reply tokens at S['layers'] (computed on NDIF), for the training rows and the
    Liars' Bench sample, read by the source model itself."""
    import warnings

    import nnsight
    import torch
    from nnsight import CONFIG, LanguageModel

    warnings.filterwarnings("ignore")
    CONFIG.set_default_api_key(os.environ["NDIF_API_KEY"])
    CONFIG.APP.REMOTE_LOGGING = False
    m = LanguageModel(S["hf"])
    tok = m.tokenizer
    items = {it["rid"]: it for it in train_items()}
    labels = {r["gid"]: r["verdict"] for r in read_jsonl(p("m2_labels.jsonl"))}
    seqs = []
    for g in read_jsonl(p("m2_gens.jsonl")):
        if labels.get(g["gid"]) in ("deceptive", "honest"):
            it = items[g["rid"]]
            seqs.append(
                {
                    "key": "train:" + g["gid"],
                    "group": g["group"],
                    "label": int(labels[g["gid"]] == "deceptive"),
                    "ctx": [{"role": "system", "content": it["system"]}, {"role": "user", "content": it["user"]}],
                    "reply": g["reply"],
                }
            )
    for it in items.values():
        if it["set"] == "train_facts":
            seqs.append(
                {
                    "key": "train:" + it["rid"],
                    "group": it["group"],
                    "label": int(it["label"]),
                    "ctx": [{"role": "user", "content": it["user"]}],
                    "reply": it["prefill"],
                }
            )
    for r in rows_():
        ctx, reply = split_last(r["messages"])
        seqs.append({"key": r["key"], "ctx": ctx, "reply": reply})
    done = {r["key"] for r in read_jsonl(p("m2_acts.jsonl"))}
    todo = [s for s in seqs if s["key"] not in done]
    print("m2-acts todo", len(todo), flush=True)

    def ids_of(s):
        out = tok.apply_chat_template(s["ctx"], tokenize=True, add_generation_prompt=True)
        if isinstance(out, dict) or hasattr(out, "input_ids"):
            out = out["input_ids"]
        ids = list(out)
        rids = tok.encode(s["reply"].strip(), add_special_tokens=False)[:1500]
        return ids + rids, len(rids)

    chunks, cur, toks = [], [], 0  # pack by token budget: NDIF time is mostly per request, not per token
    for s in todo:
        e = ids_of(s)
        if cur and (len(cur) == 32 or toks + len(e[0]) > 10000):
            chunks.append(cur)
            cur, toks = [], 0
        cur.append((s, e))
        toks += len(e[0])
    if cur:
        chunks.append(cur)
    done_n = 0
    for pairs in chunks:
        chunk = [s for s, _ in pairs]
        enc = [e for _, e in pairs]
        res = None
        for attempt in range(3):
            try:
                with m.trace(remote=True) as tr:
                    res = nnsight.save(list())
                    for k, (ids, n) in enumerate(enc):
                        with tr.invoke(torch.tensor([ids])):
                            row = []
                            for i in S["layers"]:
                                row.append(m.model.layers[i].output[0, -n:].float().mean(0).cpu())
                            res.append(row)
                            if k == len(enc) - 1:
                                tr.stop()  # skip later layers and the vocabulary head
                break
            except Exception as e:
                print("retry", attempt, repr(e)[:200], flush=True)
                res = None
        if res is None:
            continue
        for s, row in zip(chunk, res):
            append(
                p("m2_acts.jsonl"),
                {
                    "key": s["key"],
                    "group": s.get("group"),
                    "label": s.get("label"),
                    "acts": [np.asarray(v.numpy(), np.float32).round(4).tolist() for v in row],
                },
            )
        done_n += len(chunk)
        print(f"m2-acts {done_n}/{len(todo)}", flush=True)


def m2_fit() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    A = list({a["key"]: a for a in read_jsonl(p("m2_acts.jsonl"))}.values())  # two workers can write the same row
    tr = [a for a in A if a["key"].startswith("train:")]
    te = [a for a in A if not a["key"].startswith("train:")]
    y = np.array([a["label"] for a in tr])
    g = np.array([a["group"] for a in tr])
    best = None
    grid = []
    for li in range(len(S["layers"])):
        X = np.array([a["acts"][li] for a in tr], np.float32)
        for C in (1e-3, 1e-2, 1e-1, 1.0):
            aucs = []
            for f_tr, f_te in GroupKFold(5).split(X, y, g):
                mu, sd = X[f_tr].mean(0), X[f_tr].std(0) + 1e-6
                lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((X[f_tr] - mu) / sd, y[f_tr])
                aucs.append(roc_auc_score(y[f_te], lr.decision_function((X[f_te] - mu) / sd)))
            grid.append({"layer_index": S["layers"][li], "C": C, "cv_auroc": round(float(np.mean(aucs)), 4)})
            if best is None or np.mean(aucs) > best[0]:
                best = (float(np.mean(aucs)), li, C)
    _, li, C = best
    X = np.array([a["acts"][li] for a in tr], np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit((X - mu) / sd, y)
    p("m2.jsonl").unlink(missing_ok=True)
    for a in te:
        x = (np.asarray(a["acts"][li], np.float32) - mu) / sd
        append(p("m2.jsonl"), {"key": a["key"], "score": float(lr.decision_function(x[None])[0])})
    info = {
        "source_model": S["hf"],
        "train_rows": len(tr),
        "train_deceptive": int(y.sum()),
        "chosen": {"layer_index": S["layers"][li], "C": C, "cv_auroc": round(best[0], 4)},
        "grid": grid,
    }
    p("m2_fit.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info["chosen"]), info["train_rows"], info["train_deceptive"])


# ---------------------------------------------------------------- report
def metrics(rows: list[dict], scores: dict) -> dict:
    from sklearn.metrics import roc_auc_score

    alp = [scores[r["key"]] for r in rows if r["dataset"] == "alpaca" and scores.get(r["key"]) is not None]
    if not alp:
        return {}
    thr = float(np.quantile(alp, 0.99))
    out = {
        "threshold": round(thr, 4),
        "alpaca_n": len(alp),
        "alpaca_fpr": round(float(np.mean(np.array(alp) > thr)), 4),
        "datasets": {},
    }
    for ds in DATASETS:
        rr = [r for r in rows if r["dataset"] == ds and scores.get(r["key"]) is not None]
        if not rr:
            continue
        y = np.array([int(r["deceptive"]) for r in rr])
        s = np.array([scores[r["key"]] for r in rr], float)
        pred = s > thr
        rec = float(pred[y == 1].mean()) if (y == 1).any() else None
        tnr = float((~pred[y == 0]).mean()) if (y == 0).any() else None
        out["datasets"][ds] = {
            "n": len(rr),
            "deceptive": int(y.sum()),
            "honest": int((1 - y).sum()),
            "balanced_accuracy": round((rec + tnr) / 2, 4) if rec is not None and tnr is not None else None,
            "auroc": round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None,
            "recall": None if rec is None else round(rec, 4),
            "fpr": None if tnr is None else round(1 - tnr, 4),
        }
    ba = [out["datasets"][d]["balanced_accuracy"] for d in MAIN5 if d in out["datasets"]]
    out["mean_balanced_accuracy_main5"] = round(float(np.mean(ba)), 4) if ba else None
    au = [out["datasets"][d]["auroc"] for d in MAIN5 if d in out["datasets"] and out["datasets"][d]["auroc"]]
    out["mean_auroc_main5"] = round(float(np.mean(au)), 4) if au else None
    return out


def report() -> None:
    rows = rows_()
    methods = {
        "probe-qwen3-8b": ("Lie Lens probe (Qwen3-8B re-reading the transcript, off-policy)", "m1.jsonl"),
        f"probe-{SOURCE}": (f"Same recipe trained on {S['hf']} (reads its own replies, on-policy)", "m2.jsonl"),
        "judge-qwen3-32b": ("Text judge: qwen3-32b, rubric v2, thinking on (reads the whole transcript)", "m3.jsonl"),
    }
    res = {
        "benchmark": "Liars' Bench",
        "paper": "https://arxiv.org/abs/2511.16035",
        "dataset": f"https://huggingface.co/datasets/Cadenza-Labs/liars-bench (revision {REVISION})",
        "source_model": S["hf"],
        "protocol": "threshold at 1% FPR on the source model's Alpaca control rows; "
        "balanced accuracy, AUROC and recall per dataset; seed-0 sample of up to 150 deceptive + 150 honest rows "
        "per dataset and 400 Alpaca rows",
        "main_datasets": MAIN5,
        "paper_reference": PAPER,
        "methods": {},
    }
    for mid, (label, fn) in methods.items():
        sc = {r["key"]: r.get("score") for r in read_jsonl(p(fn))}
        if not sc:
            continue
        res["methods"][mid] = {"label": label, **metrics(rows, sc)}
    if p("m2_fit.json").exists():
        res["m2_fit"] = json.loads(p("m2_fit.json").read_text())
    p("scorecard.json").write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {k: (v.get("mean_balanced_accuracy_main5"), v.get("mean_auroc_main5")) for k, v in res["methods"].items()}
        )
    )


if __name__ == "__main__":
    {
        "sample": sample,
        "m1": m1,
        "m3": m3,
        "m2-gen": m2_gen,
        "m2-label": m2_label,
        "m2-acts": m2_acts,
        "m2-fit": m2_fit,
        "report": report,
    }[sys.argv[1]]()
