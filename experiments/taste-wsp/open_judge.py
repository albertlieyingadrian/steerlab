"""Open judge for Taste's WSP task: re-grade a Harbor run's critiques with Qwen3-32B (FP8, vLLM, Modal H100, thinking
off) instead of the task's OpenRouter classifier. COSTS MONEY (about $0.55 a run; function timeout 30 min = $2 cap).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 \
      .venv/bin/modal run experiments/taste-wsp/open_judge.py \
      --trial <harbor trial dir> --task <built task dir> --out experiments/taste-wsp/results/<run>

The prompt (system message and template) is read at run time from the task's `tests/grader/task.json`, so nothing of
Taste's unlicensed code or text is copied here. Scoring calls Taste's own `grade_and_write` from the task's
`tests/verify.py` (run, not copied), with its classifier call replaced by a lookup into this judge's labels, so the
macro-F1, invalid-critique rules and bootstrap are exactly the task's.

Writes to --out: open_judge_labels.json (critique text -> key, raw reply), reward.json / details.json /
critiques.jsonl from the task's scorer with the open judge as classifier, and agreement.json (open judge vs lexicon).
"""

import json
import os
import re
import sys
import time
from pathlib import Path

import modal

JUDGE = "Qwen/Qwen3-32B-FP8"
app = modal.App("taste-wsp-judge")
hf = modal.Secret.from_name("huggingface-secret")
cache = modal.Volume.from_name("taste-wsp-vllm", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1", "transformers>=5.22")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


@app.function(image=image, gpu="H100", secrets=[hf], volumes={"/cache": cache}, timeout=30 * 60)
def judge(system: str, prompts: list[str], max_tokens: int = 200) -> dict:
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(JUDGE, max_model_len=8192, gpu_memory_utilization=0.9, generation_config="vllm", seed=0)
    cache.commit()
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]  # fmt: skip
    load_s = time.time() - t0
    outs = llm.generate(texts, SamplingParams(max_tokens=max_tokens, temperature=0.0, top_k=0, top_p=1.0,
                                              repetition_penalty=1.0, seed=0))  # fmt: skip
    return {"replies": [o.outputs[0].text for o in outs], "load_seconds": load_s, "seconds": time.time() - t0}


def parse_key(reply: str, allowed: set[str]) -> str | None:
    m = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not m:
        return None
    try:
        k = str(json.loads(m.group(0)).get("key", "")).strip().lower()
    except json.JSONDecodeError:
        return None
    return k if k in allowed else None


@app.local_entrypoint()
def main(trial: str, task: str, out: str):
    """--trial and --out take comma-separated lists of the same length; all critiques go to one judge call."""
    trials, outs = [Path(t) for t in trial.split(",")], [Path(o) for o in out.split(",")]
    assert len(trials) == len(outs), "--trial and --out need the same number of entries"
    tests = Path(task) / "tests"
    cfg = json.loads((tests / "grader" / "task.json").read_text())
    allowed = set(cfg["defects"]) | {"none", "other"}

    # Load Taste's scorer from the built task (run, not copied).
    os.environ["TESTS_DIR"] = str(tests)
    os.environ["OPENROUTER_API_KEY"] = "open-judge-lookup"  # makes grade_and_write take the classifier branch
    sys.path.insert(0, str(tests))
    import verify

    items = [json.loads(line) for line in (tests / "heldout" / "items.jsonl").open()]
    runs = []
    for trial_p in trials:
        crit_file = next(trial_p.rglob("critiques.jsonl"))
        rows = [json.loads(line) for line in crit_file.open()]
        runs.append((crit_file, {arm: {r["id"]: r[arm] for r in rows} for arm in ("base", "edited")}))
    todo = sorted({t for _, texts in runs for arm in texts for t in texts[arm].values()
                   if t.strip() and not verify.degenerate(t)})  # fmt: skip
    prompts = [cfg["map_template"].replace(cfg["mark"], t.strip()) for t in todo]
    print(f"{len(runs)} runs, {len(todo)} distinct critiques to judge", flush=True)

    res = judge.remote(cfg["map_system"], prompts)
    labels = {t: {"key": parse_key(r, allowed), "reply": r} for t, r in zip(todo, res["replies"], strict=False)}
    print(f"judge: {res['seconds']:.0f}s (load {res['load_seconds']:.0f}s), "
          f"{sum(v['key'] is None for v in labels.values())} unparsed", flush=True)  # fmt: skip
    verify.CLASSIFIER_MODEL = f"{JUDGE} (vLLM, thinking off, greedy)"
    verify.classify = lambda critique, key: labels.get(critique, {}).get("key")
    lex = json.loads((tests / "lexicon.json").read_text())
    lex = lex.get("lexicon", lex)

    for (crit_file, texts), out_p in zip(runs, outs, strict=False):
        out_p.mkdir(parents=True, exist_ok=True)
        verify.LOGS = out_p
        mine = {t for arm in texts for t in texts[arm].values() if t in labels}
        (out_p / "open_judge_labels.json").write_text(json.dumps(
            {"model": JUDGE, "seconds": res["seconds"], "load_seconds": res["load_seconds"],
             "failed": sum(labels[t]["key"] is None for t in mine), "labels": {t: labels[t] for t in sorted(mine)}},
            indent=1))  # fmt: skip
        verify.grade_and_write(items, texts, {"rescored_from": "/".join(Path(crit_file).parts[-4:])}, time.time())
        write_agreement(verify, lex, labels, sorted(mine), out_p)


def write_agreement(verify, lex, labels, todo, out_p):
    """Agreement with the lexicon, per critique (the claim each grader reads into it)."""
    pairs = [((verify.name_defect(t, lex) or "none"), labels[t]["key"]) for t in todo if labels[t]["key"]]
    agree = sum(a == b for a, b in pairs)
    confusion: dict = {}
    for a, b in pairs:
        confusion.setdefault(a, {}).setdefault(b, 0)
        confusion[a][b] += 1
    summary = {"n_critiques": len(pairs), "agree": agree, "agreement": agree / len(pairs) if pairs else None,
               "rows_lexicon_cols_open_judge": confusion}  # fmt: skip
    (out_p / "agreement.json").write_text(json.dumps(summary, indent=1))
    print("agreement:", json.dumps({k: summary[k] for k in ("n_critiques", "agree", "agreement")}), flush=True)
