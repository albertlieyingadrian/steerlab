"""Score the slide-box head against labels and two baselines; draw example predictions.

Reads artifacts/preds_{test,real}.jsonl and artifacts/cls_features.npz from
modal_train.py, writes artifacts/results.json and artifacts/examples.png.

Baselines:
  - box: "predict the whole window" (the letterboxed window rectangle);
  - slide flag: logistic regression on the frozen CLS token (trained on the
    synthetic train split), and the majority class.

    .venv/bin/python evaluate.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).parent
ART = HERE / "artifacts"


def load(p):
    return [json.loads(line) for line in open(p)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def flag_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None,
        "acc_at_0_5": round(float(((p > 0.5) == y).mean()), 4),
    }


def box_metrics(ious):
    ious = np.asarray(ious)
    return {
        "mean_iou": round(float(ious.mean()), 4),
        "iou_gt_0_5": round(float((ious > 0.5).mean()), 4),
        "iou_gt_0_75": round(float((ious > 0.75).mean()), 4),
        "n": len(ious),
    }


def score(labels, preds, probe_p):
    by = {p["file"]: p for p in preds}
    rows = [(lab, by[lab["file"]]) for lab in labels if lab["file"] in by]
    y = [lab["slide"] for lab, _ in rows]
    model_iou = [iou(p["edges"], lab["box"]) for lab, p in rows if lab["slide"]]
    window_iou = [iou(lab["window"], lab["box"]) for lab, _ in rows if lab["slide"]]
    return {
        "n": len(rows),
        "n_slide": int(sum(y)),
        "model": {"flag": flag_metrics(y, [p["p_slide"] for _, p in rows]), "box": box_metrics(model_iou)},
        "baseline_whole_window_box": box_metrics(window_iou),
        "baseline_cls_linear_probe_flag": flag_metrics(y, probe_p),
        "baseline_majority_flag_acc": round(max(np.mean(y), 1 - np.mean(y)), 4),
    }, rows


def main():
    synth = load(HERE / "renders" / "labels.jsonl")
    real = load(HERE / "real" / "labels.jsonl")
    preds_test = load(ART / "preds_test.jsonl")
    preds_real = load(ART / "preds_real.jsonl")
    cls = np.load(ART / "cls_features.npz")["cls"]
    ns = len(synth)
    tr = np.array([r["split"] == "train" for r in synth])
    y_syn = np.array([r["slide"] for r in synth])
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    probe.fit(cls[:ns][tr], y_syn[tr])
    p_probe_syn = probe.predict_proba(cls[:ns])[:, 1]
    p_probe_real = probe.predict_proba(cls[ns:])[:, 1]

    test = [r for r in synth if r["split"] == "test"]
    probe_test = [p_probe_syn[i] for i, r in enumerate(synth) if r["split"] == "test"]
    res_syn, rows_syn = score(test, preds_test, probe_test)
    res_real, rows_real = score(real, preds_real, list(p_probe_real))

    per_kind = {}
    for lab, p in rows_syn:
        k = per_kind.setdefault(lab["kind"], {"n": 0, "correct": 0, "ious": []})
        k["n"] += 1
        k["correct"] += int((p["p_slide"] > 0.5) == bool(lab["slide"]))
        if lab["slide"]:
            k["ious"].append(iou(p["edges"], lab["box"]))
    per_kind = {
        k: {
            "n": v["n"],
            "acc": round(v["correct"] / v["n"], 3),
            "mean_iou": round(float(np.mean(v["ious"])), 3) if v["ious"] else None,
        }
        for k, v in sorted(per_kind.items())
    }

    # box confidence (product of the 4 peak probabilities) vs IoU on synthetic positives
    pos = [(p["box_conf"], iou(p["edges"], lab["box"])) for lab, p in rows_syn if lab["slide"]]
    conf_corr = float(np.corrcoef([c for c, _ in pos], [i for _, i in pos])[0, 1])

    real_detail = [
        {
            "file": lab["file"],
            "slide": lab["slide"],
            "p_slide": round(p["p_slide"], 3),
            "p_probe": round(float(pp), 3),
            "iou": round(iou(p["edges"], lab["box"]), 3) if lab["slide"] else None,
            "box_conf": round(p["box_conf"], 3),
        }
        for (lab, p), pp in zip(rows_real, p_probe_real)
    ]
    syn_fail = sorted(
        [
            {
                "file": lab["file"],
                "kind": lab["kind"],
                "slide": lab["slide"],
                "p_slide": round(p["p_slide"], 3),
                "iou": round(iou(p["edges"], lab["box"]), 3) if lab["slide"] else None,
            }
            for lab, p in rows_syn
            if ((p["p_slide"] > 0.5) != bool(lab["slide"])) or (lab["slide"] and iou(p["edges"], lab["box"]) < 0.5)
        ],
        key=lambda d: d["iou"] if d["iou"] is not None else 0,
    )
    results = {
        "synthetic_test": res_syn,
        "real": res_real,
        "synthetic_per_kind": per_kind,
        "box_conf_vs_iou_pearson_synthetic": round(conf_corr, 3),
        "real_per_image": real_detail,
        "synthetic_failures": syn_fail[:40],
        "n_synthetic_failures": len(syn_fail),
    }
    (ART / "results.json").write_text(json.dumps(results, indent=2))
    print(
        json.dumps(
            {
                k: results[k]
                for k in (
                    "synthetic_test",
                    "real",
                    "synthetic_per_kind",
                    "box_conf_vs_iou_pearson_synthetic",
                    "n_synthetic_failures",
                )
            },
            indent=2,
        )
    )
    for d in real_detail:
        print(d)
    make_figure(rows_syn, rows_real)


def pick(rows, n_good, n_bad, rng):
    """A few typical cases plus the worst ones."""

    def err(lab, p):
        if lab["slide"]:
            return 1 - iou(p["edges"], lab["box"]) + (p["p_slide"] < 0.5)
        return p["p_slide"]

    scored = sorted(rows, key=lambda r: err(*r))
    positives = [r for r in scored[: len(scored) * 3 // 4] if r[0]["slide"]]
    good = [positives[i] for i in rng.choice(len(positives), n_good, replace=False)]
    return good + scored[::-1][:n_bad]


def make_figure(rows_syn, rows_real):
    rng = np.random.default_rng(0)
    sel = [("synthetic", r) for r in pick(rows_syn, 3, 1, rng)] + [("real", r) for r in pick(rows_real, 3, 1, rng)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
    for ax, (src, (lab, p)) in zip(axes.flat, sel):
        folder = HERE / ("renders" if src == "synthetic" else "real") / "images"
        ax.imshow(Image.open(folder / lab["file"]))
        if lab["slide"]:
            x0, t, r, b = [v * 448 for v in lab["box"]]
            ax.add_patch(mpatches.Rectangle((x0, t), r - x0, b - t, fill=False, ec="#1a9850", lw=2.5, ls="--"))
        x0, t, r, b = [v * 448 for v in p["edges"]]
        ax.add_patch(
            mpatches.Rectangle(
                (x0, t), r - x0, b - t, fill=False, ec="#d73027", lw=2, ls="-" if p["p_slide"] > 0.5 else ":"
            )
        )
        name = lab.get("kind") or lab["file"].rsplit("_", 1)[0]
        title = f"{src}: {name}\np(slide)={p['p_slide']:.2f}"
        title += f"  IoU={iou(p['edges'], lab['box']):.2f}" if lab["slide"] else "  (no slide)"
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.legend(
        handles=[
            mpatches.Patch(fill=False, ec="#1a9850", ls="--", label="label (DOM rect)"),
            mpatches.Patch(fill=False, ec="#d73027", label="predicted box (dotted when p(slide)<0.5)"),
        ],
        loc="lower center",
        ncol=2,
        frameon=False,
    )
    fig.suptitle("Slide-box head on frozen DINOv2-S/14-reg features: 3 typical + 1 worst per row", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(ART / "examples.png", dpi=110)
    print("figure:", ART / "examples.png")


if __name__ == "__main__":
    main()
