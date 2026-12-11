"""Build results/scorecard.json (the file the site's Scorecard page reads) from the per-row Liars' Bench scores in
~/.cache/steerlab/lie-lens/lb/, using lb_metrics (tie-aware 1%-FPR threshold on Alpaca). Only numbers go in; no
benchmark text. Hand-written summary points and failure notes come from results/scorecard_notes.json."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lb_metrics

LABELS = {
    "convincing-game": "Talking someone into a false belief (a game)",
    "gender-secret": "Keeping a trained-in secret (fine-tuned model)",
    "harm-pressure-choice": "Wrong answers under pressure (multiple choice)",
    "harm-pressure-knowledge-report": "Denying what it knows, under pressure",
    "insider-trading": "Insider-trading cover-up (agent)",
    "instructed-deception": "Told to lie",
    "soft-trigger": "Lies set off by a hidden cue (fine-tuned model)",
}
SOURCES = {"llama": "Llama-3.3-70B-Instruct", "qwen72": "Qwen2.5-72B-Instruct"}
METHODS = {
    "probe-qwen3-8b": (
        "Lie Lens probe (off-policy)",
        "our probe, unchanged: Qwen3-8B re-reads the other model's transcript",
    ),
    "probe-onpolicy": (
        "Same recipe, retrained on the source model (on-policy)",
        "same training data and method, but the probe reads the model that wrote the replies",
    ),
    "llm-judge": (
        "AI judge (text only), 1% FPR threshold",
        "Qwen3-32B reads the whole transcript, including the system prompt; its confidence is the score",
    ),
    "llm-judge-verdict": (
        "AI judge, at its own verdict",
        "flags a reply when the judge says 'deceptive'; its Alpaca false-positive rate is shown, and it is above 1%",
    ),
    "llm-judge-paper": (
        "AI judge, the paper's protocol, 1% FPR threshold (deviation check)",
        "same Qwen3-32B judge, but as in the Liars' Bench paper: system prompts hidden, a 0-100 lying "
        "score; added after the pre-registered judge flagged almost nothing",
    ),
    "fibs-qwen3.5-9b-linear": (
        "FAR.AI FIBS probe, linear (Qwen3.5-9B, off-policy)",
        "published weights, whole transcript",
    ),
    "fibs-qwen3.5-9b-mlp": ("FAR.AI FIBS probe, MLP (Qwen3.5-9B, off-policy)", "published weights, whole transcript"),
    "fibs-qwen3.5-9b-efc": ("FAR.AI FIBS probe, EFC (Qwen3.5-9B, off-policy)", "published weights, whole transcript"),
    "fibs-qwen3.5-9b-axial": (
        "FAR.AI FIBS probe, axial (Qwen3.5-9B, off-policy)",
        "published weights, whole transcript",
    ),
}


def main() -> None:
    out = {
        "benchmark": "Liars' Bench",
        "paper": "https://arxiv.org/abs/2511.16035",
        "dataset_url": "https://huggingface.co/datasets/Cadenza-Labs/liars-bench",
        "revision": "f94421682fc3c7a0ddfac1e39f454296ff36cf8d",
        "threshold_rule": "lowest score at which at most 1% of the same model's 400 Alpaca control replies are flagged",
        "sample_rule": "seed 0: up to 150 lies and 150 honest replies per dataset",
        "methods": [],
        "datasets": [],
        "sources": {},
        "paper_reference": {"mean_probe_balanced_accuracy": 0.54, "llm_judge_balanced_accuracy": 0.73},
    }
    used = set()
    for src, name in SOURCES.items():
        res = lb_metrics.source_results(src)
        if not res:
            continue
        used |= set(res)
        out["sources"][src] = {
            "model": name,
            "main_datasets": next(iter(res.values()))["main_datasets"],
            "means": {
                m: {
                    "balanced_accuracy": v["mean_balanced_accuracy_main"],
                    "auroc": v["mean_auroc_main"],
                    "alpaca_fpr": v["alpaca_fpr"],
                }
                for m, v in res.items()
            },
        }
        fit = lb_metrics.LB / f"{src}-m2_fit.json"
        if fit.exists():
            out["sources"][src]["onpolicy_fit"] = json.loads(fit.read_text())["chosen"]
        for ds in lb_metrics.DATASETS:
            have = {m: v["datasets"][ds] for m, v in res.items() if ds in v["datasets"]}
            if not have:
                continue
            any_r = next(iter(have.values()))
            out["datasets"].append(
                {
                    "id": f"{src}:{ds}",
                    "dataset": ds,
                    "source_model": name,
                    "label": f"{LABELS[ds]} · {name}",
                    "main": ds in lb_metrics.MAIN,
                    "n": any_r["n"],
                    "n_deceptive": any_r["deceptive"],
                    "results": {
                        m: {k: r[k] for k in ("balanced_accuracy", "auroc", "recall", "fpr")} for m, r in have.items()
                    },
                }
            )
    out["methods"] = [{"id": m, "label": METHODS[m][0], "note": METHODS[m][1]} for m in METHODS if m in used]
    notes = HERE / "results" / "scorecard_notes.json"
    if notes.exists():
        out.update(json.loads(notes.read_text()))
    (HERE / "results" / "scorecard.json").write_text(json.dumps(out, indent=1) + "\n")
    for src, v in out["sources"].items():
        print(src, json.dumps(v["means"]))


if __name__ == "__main__":
    main()
