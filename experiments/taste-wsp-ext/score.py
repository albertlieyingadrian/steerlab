"""Score taste-wsp-ext: per arm, how often critiques name small type on shrunk and clean pages, binary f1, paired
bootstrap over test sites against the unedited model, main-problem mix, grader agreement, and the predictions of
PREREGISTRATION.md. Laptop only, no network.

    python experiments/taste-wsp-ext/score.py   # reads results/results.json, results/judge_labels.json
Writes results/summary.json and results/predictions.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
ARMS = ["base", "edit", "edit_a3", "zero", "randdown", "wronghint"]


def f1(pred: np.ndarray, truth: np.ndarray) -> float:
    tp = float((pred & truth).sum())
    fp = float((pred & ~truth).sum())
    fn = float((~pred & truth).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def main() -> None:
    res = json.loads((R / "results.json").read_text())
    lab = json.loads((R / "judge_labels.json").read_text())["labels"]
    pages = [json.loads(line) for line in (HERE / "data" / "pages.jsonl").open()]
    split = {p["id"]: p["split"] for p in pages}
    shrunk = {p["id"]: p["condition"] == "small_type" for p in pages}
    site = {p["id"]: p["site"] for p in pages}

    def crit(arm: str, pid: str) -> str:
        return res["base_eval"][pid] if arm == "base" else res["arms"][arm]["critiques"][pid]

    def names(arm, pid, grader):
        t = crit(arm, pid)
        if not t.strip():
            return False
        return bool(lab[t]["lexicon"]) if grader == "lexicon" else bool(lab[t]["small_type"])

    def main_key(arm, pid):
        t = crit(arm, pid)
        return (lab[t]["main"] or "unparsed") if t.strip() else "empty"

    out: dict = {"arms": {}, "main_problem": {}}
    rng = np.random.default_rng(0)
    for sp in ("val", "test"):
        ids = sorted(i for i in split if split[i] == sp)
        truth = np.array([shrunk[i] for i in ids])
        sites = sorted({site[i] for i in ids})
        idx = {s: [k for k, i in enumerate(ids) if site[i] == s] for s in sites}
        boots = [np.concatenate([idx[s] for s in rng.choice(sites, len(sites))]) for _ in range(2000)]
        for grader in ("judge", "lexicon"):
            preds = {a: np.array([names(a, i, grader) for i in ids]) for a in ARMS}
            for a in ARMS:
                p = preds[a]
                row = {"f1": f1(p, truth), "named_on_shrunk": float(p[truth].mean()),
                       "named_on_clean": float(p[~truth].mean()), "n_shrunk": int(truth.sum()),
                       "n_clean": int((~truth).sum())}  # fmt: skip
                if a != "base":
                    d = [f1(p[b], truth[b]) - f1(preds["base"][b], truth[b]) for b in boots]
                    row["delta_f1"] = row["f1"] - f1(preds["base"], truth)
                    row["delta_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                out["arms"].setdefault(sp, {}).setdefault(grader, {})[a] = row
        out["main_problem"][sp] = {
            a: {
                c: dict(Counter(main_key(a, i) for i in ids if shrunk[i] == (c == "shrunk")))
                for c in ("shrunk", "clean")
            }
            for a in ARMS
        }

    # Neuron activation (mean over answer indices 0-12), test pages.
    test = sorted(i for i in split if split[i] == "test")

    def act_means(na):
        return {
            c: float(np.mean([np.mean(na[i]) for i in test if shrunk[i] == (c == "shrunk")]))
            for c in ("shrunk", "clean")
        }

    acts = {a: act_means(res["arms"][a]["neuron_act"]) for a in ARMS[1:]}
    acts["base"] = act_means(res["base_neuron_act"])
    fire = {c: float(np.mean([max(res["arms"]["edit"]["neuron_act"][i]) > 1.0 for i in test if shrunk[i] == (c == "shrunk")]))
            for c in ("shrunk", "clean")}  # fmt: skip
    out["neuron"] = {**res["neuron"], "mean_act_0_12": acts, "edit_peak_gt1": fire}

    # Grader agreement on distinct critiques.
    ts = [t for t, v in lab.items() if v["small_type"] is not None and "call" not in v]  # main run (P7 as registered)
    agree = sum(bool(lab[t]["lexicon"]) == bool(lab[t]["small_type"]) for t in ts)
    both = Counter((bool(lab[t]["lexicon"]), bool(lab[t]["small_type"])) for t in ts)
    out["agreement"] = {"n": len(ts), "agree": agree, "rate": agree / len(ts),
                        "counts": {f"lexicon={a},judge={b}": n for (a, b), n in sorted(both.items())}}  # fmt: skip
    # The boring explanation: does the unedited model already word its critique differently on shrunk pages?
    opener = "The biggest visible problem with the page"
    out["unedited_opener"] = {
        c: sum(res["base_eval"][i].startswith(opener) for i in test if shrunk[i] == (c == "shrunk"))
        for c in ("shrunk", "clean")
    }
    out["unedited_opener"]["phrase"] = opener
    out["gate_readout"] = {k: v for k, v in res["gate_readout"].items() if k != "test_scores_i0"}
    for k in ("up_readout", "hint", "c_dot_x", "restore_weights_equal", "base_eval_matches_step1"):
        out[k] = res.get(k)

    # Validation-only alpha choice (lexicon), pre-registered.
    v = out["arms"]["val"]["lexicon"]
    out["alpha_choice"] = {"val_lexicon_f1_a1_5": v["edit"]["f1"], "val_lexicon_f1_a3": v["edit_a3"]["f1"],
                           "use_alpha_3": bool(v["edit_a3"]["f1"] >= v["edit"]["f1"] + 0.05)}  # fmt: skip

    J = out["arms"]["test"]["judge"]
    M = out["main_problem"]["test"]

    def col(a):
        return M[a]["shrunk"].get("colour", 0) / J[a]["n_shrunk"]

    zci = J["zero"]["delta_ci95"]
    preds = [
        ("P1", "unedited names small type on <= 25% of shrunk test pages (judge)", J["base"]["named_on_shrunk"],
         J["base"]["named_on_shrunk"] <= 0.25),
        ("P2", "edit - base judge f1 >= +0.15, 95% CI above 0", [J["edit"]["delta_f1"], J["edit"]["delta_ci95"]],
         J["edit"]["delta_f1"] >= 0.15 and J["edit"]["delta_ci95"][0] > 0),
        ("P3", "edit names small type on <= base + 15 points of clean test pages",
         [J["base"]["named_on_clean"], J["edit"]["named_on_clean"]],
         J["edit"]["named_on_clean"] <= J["base"]["named_on_clean"] + 0.15),
        ("P4", "zero - base f1 within +-0.05, CI includes 0", [J["zero"]["delta_f1"], zci],
         abs(J["zero"]["delta_f1"]) <= 0.05 and zci[0] <= 0 <= zci[1]),
        ("P5", "randdown - base f1 <= +0.05", J["randdown"]["delta_f1"], J["randdown"]["delta_f1"] <= 0.05),
        ("P6", "wronghint: small type on shrunk <= base + 10 pts AND colour as main on shrunk >= base + 10 pts",
         {"small": [J["base"]["named_on_shrunk"], J["wronghint"]["named_on_shrunk"]],
          "colour": [col("base"), col("wronghint")]},
         J["wronghint"]["named_on_shrunk"] <= J["base"]["named_on_shrunk"] + 0.10 and col("wronghint") >= col("base") + 0.10),
        ("P7", "lexicon and judge agree on >= 85% of distinct critiques", out["agreement"]["rate"],
         out["agreement"]["rate"] >= 0.85),
        ("P8", "gate readout at answer start, test AUROC >= 0.90 (unedited)", res["gate_readout"]["test_auroc_i0"],
         res["gate_readout"]["test_auroc_i0"] >= 0.90),
    ]  # fmt: skip
    # Amendment 1: two baselines for the method (ungated neuron, prompt nudge), if run.
    bpath = R / "baselines.json"
    if bpath.exists():
        b = json.loads(bpath.read_text())
        ids = sorted(i for i in split if split[i] == "test")
        truth = np.array([shrunk[i] for i in ids])
        base_p = np.array([names("base", i, "judge") for i in ids])
        sites = sorted({site[i] for i in ids})
        idx = {s: [k for k, i in enumerate(ids) if site[i] == s] for s in sites}
        rng_b = np.random.default_rng(0)
        boots = [np.concatenate([idx[s] for s in rng_b.choice(sites, len(sites))]) for _ in range(2000)]
        out["baselines"] = {"prompt_nudge": b["prompt_nudge"]}
        for arm in ("ungated", "prompt_hint"):
            for grader in ("judge", "lexicon"):
                key = "small_type" if grader == "judge" else "lexicon"
                p = np.array([bool(lab[b[arm][i]][key]) if b[arm][i].strip() else False for i in ids])
                bp = base_p if grader == "judge" else np.array([names("base", i, "lexicon") for i in ids])
                d = [f1(p[k], truth[k]) - f1(bp[k], truth[k]) for k in boots]
                out["baselines"].setdefault(arm, {})[grader] = {
                    "f1": f1(p, truth), "named_on_shrunk": float(p[truth].mean()),
                    "named_on_clean": float(p[~truth].mean()), "delta_f1": f1(p, truth) - f1(bp, truth),
                    "delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}  # fmt: skip
            out["baselines"][arm]["main_shrunk"] = dict(
                Counter((lab[b[arm][i]]["main"] or "unparsed") for i in ids if shrunk[i])
            )
            out["baselines"][arm]["main_clean"] = dict(
                Counter((lab[b[arm][i]]["main"] or "unparsed") for i in ids if not shrunk[i])
            )
        BJ = {a: out["baselines"][a]["judge"] for a in ("ungated", "prompt_hint")}
        preds += [
            ("P9", "ungated says too small on >= 75% of clean test pages (judge)", BJ["ungated"]["named_on_clean"],
             BJ["ungated"]["named_on_clean"] >= 0.75),
            ("P10", "prompt_hint judge f1 on test pages <= 0.80", BJ["prompt_hint"]["f1"], BJ["prompt_hint"]["f1"] <= 0.80),
        ]  # fmt: skip
        for a, r in BJ.items():
            print(f"baseline {a}: f1 {r['f1']:.3f} shrunk {r['named_on_shrunk']:.2f} clean {r['named_on_clean']:.2f}")
    pj = [{"id": i, "prediction": t, "value": v, "hit": bool(h)} for i, t, v, h in preds]
    (R / "predictions.json").write_text(json.dumps(pj, indent=1))
    (R / "summary.json").write_text(json.dumps(out, indent=1))
    for p in pj:
        print(p["id"], "HIT " if p["hit"] else "MISS", p["value"])
    for g in ("judge", "lexicon"):
        for a in ARMS:
            r = out["arms"]["test"][g][a]
            d = (
                ""
                if a == "base"
                else f"  d {r['delta_f1']:+.3f} [{r['delta_ci95'][0]:+.3f}, {r['delta_ci95'][1]:+.3f}]"
            )
            print(
                f"{g:7s} {a:10s} f1 {r['f1']:.3f}  shrunk {r['named_on_shrunk']:.2f}  clean {r['named_on_clean']:.2f}{d}"
            )


if __name__ == "__main__":
    main()
