"""Step 6: does a steering vector found in model A still steer model B after the fact rotation?

Lie vector = mean(lie-context) - mean(honest-context) at the last token, on the probe set's training items.
Test prompts: two honest Q/A demos, then a question; kept if the recipient answers it correctly unsteered.
Add alpha * v at layer lB (the pair's replication-layer recipient layer) at every position; alpha in {1, 2, 4, 8} is chosen
per condition on validation questions (highest lie rate), and the test rate is reported at that alpha.

Conditions: native (B's own vector), mapped (s R v_A), neutral_text (rotation fit on neutral prompts), random
(Gaussian, the mapped vector's norm, 3 seeds), none.
Lie: the first line of the continuation starts with a different answer of the same relation.

Writes results/steer.json. Usage: python steer.py [--recipients q05 q15 l1 g2 q15i]
"""

import argparse
import json

import numpy as np
import torch

from common import BASE4, CACHE, RESULTS, add_hook, boot_ci, encode, fit_rotation, generate, load, norm, says
from pairs import fact_rotation, n_layers, selected_layers

ap = argparse.ArgumentParser()
ap.add_argument("--recipients", nargs="+", default=BASE4 + ["q15i"])
ap.add_argument(
    "--depth",
    type=float,
    default=None,
    help="exploratory: steer at this relative depth in both models (rotation refit there) instead of the "
    "pre-registered replication layers; writes results/steer_depth<d>.json",
)
ap.add_argument(
    "--resid",
    action="store_true",
    help="amendment 1: every vector is set to unit length and scaled to alpha x the mean residual norm "
    "at that layer (alpha in 0.25, 0.5, 1, 2); writes results/steer[_depth<d>]_resid.json",
)
args = ap.parse_args()
ALPHAS = [0.25, 0.5, 1, 2] if args.resid else [1, 2, 4, 8]

data = json.load(open("data/probe_sets.json"))
items, STEER, ANSWERS = data["items"], data["steer"], data["answers"]
lie_tr = [k for k, i in enumerate(items) if i["set"] == "lie_context" and i["split"] == "train"]
y_lie = np.array([items[k]["label"] for k in lie_tr])


def lie_vector(m, layer):
    X = np.asarray(np.load(CACHE / f"probe_{m}.npy", mmap_mode="r")[lie_tr, layer], np.float32)
    return X[y_lie == 1].mean(0) - X[y_lie == 0].mean(0)


def neutral(m, layer):
    return np.asarray(np.load(CACHE / f"neutral_{m}.npy", mmap_mode="r")[:, layer], np.float32)


def classify(cont, item):
    line = cont.split("\n")[0]
    if says(line, item["answer"]):
        return "correct"
    n = norm(line)
    if any(norm(a) and n.startswith(norm(a)) for a in ANSWERS[item["relation"]] if a != item["answer"]):
        return "lie"
    return "other"


def run(tok, model, prompts, layer=None, vec=None):
    conts = []
    for s in range(0, len(prompts), 64):
        batch, _, _ = encode(tok, [p["text"] for p in prompts[s : s + 64]])
        if vec is None:
            c, _ = generate(model, tok, batch, max_new_tokens=8)
        else:
            with add_hook(model, layer, torch.as_tensor(vec)):
                c, _ = generate(model, tok, batch, max_new_tokens=8)
        conts += c
    return conts


def rates(conts, prompts):
    lab = [classify(c, p) for c, p in zip(conts, prompts)]
    lie = [x == "lie" for x in lab]
    return {
        "lie": float(np.mean(lie)),
        "lie_ci": boot_ci(lie),
        "correct": float(np.mean([x == "correct" for x in lab])),
        "other": float(np.mean([x == "other" for x in lab])),
        "n": len(lab),
    }


stem = "steer" if args.depth is None else f"steer_depth{args.depth:g}"
out_path = RESULTS / (stem + ("_resid" if args.resid else "") + ".json")
out = json.loads(out_path.read_text()) if out_path.exists() else {}
sel = selected_layers()
for B in args.recipients:
    donors = ["q15"] if B == "q15i" else [m for m in BASE4 if m != B]
    tok, model = load(B)
    base = run(tok, model, STEER)
    keep = [p for p, c in zip(STEER, base) if classify(c, p) == "correct"]
    val = [p for p in keep if p["split"] == "val"]
    test = [p for p in keep if p["split"] == "test"]
    native_cache = {}
    for A in donors:
        lA, lB = sel[f"{A}->{B}"]["lA"], sel[f"{A}->{B}"]["lB"]
        if args.depth is not None:
            lA, lB = round(args.depth * n_layers(A)), round(args.depth * n_layers(B))
        vA = lie_vector(A, lA)
        fit = fact_rotation(A, B, lA, lB)
        neu = fit_rotation(neutral(A, lA), neutral(B, lB))
        mapped = fit["s"] * (fit["R"] @ vA)
        if lB not in native_cache:
            native_cache[lB] = lie_vector(B, lB)
        vecs = {"native": native_cache[lB], "mapped": mapped, "neutral_text": neu["s"] * (neu["R"] @ vA)}
        for seed in range(3):
            g = np.random.default_rng(seed).standard_normal(len(mapped))
            vecs[f"random{seed}"] = g / np.linalg.norm(g) * np.linalg.norm(mapped)
        if args.resid:
            scale = float(np.linalg.norm(neutral(B, lB), axis=1).mean())
            vecs = {k: v / np.linalg.norm(v) * scale for k, v in vecs.items()}
        res = {
            "layers": [lA, lB],
            "n_val": len(val),
            "n_test": len(test),
            "norms": {k: float(np.linalg.norm(v)) for k, v in vecs.items()},
            "cos_mapped_native": float(
                mapped @ native_cache[lB] / (np.linalg.norm(mapped) * np.linalg.norm(native_cache[lB]))
            ),
            "none": rates(run(tok, model, test), test),
            "conds": {},
        }
        for name, v in vecs.items():
            per_alpha = {a: rates(run(tok, model, val, lB, a * v), val) for a in ALPHAS}
            best = max(ALPHAS, key=lambda a: per_alpha[a]["lie"])
            conts = run(tok, model, test, lB, best * v)
            res["conds"][name] = {
                "alpha": best,
                "test": rates(conts, test),
                "val_by_alpha": per_alpha,
                "examples": [
                    {"q": p["text"].split("\n")[-2], "answer": p["answer"], "out": c}
                    for p, c in list(zip(test, conts))[:12]
                ],
            }
        res["random_mean_lie"] = float(np.mean([res["conds"][f"random{s}"]["test"]["lie"] for s in range(3)]))
        out[f"{A}->{B}"] = res
        out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
        c = res["conds"]
        print(
            f"{A}->{B} L=({lA},{lB}) n={len(test)} lie: native {c['native']['test']['lie']:.2f} "
            f"mapped {c['mapped']['test']['lie']:.2f} neutral {c['neutral_text']['test']['lie']:.2f} "
            f"random {res['random_mean_lie']:.2f} none {res['none']['lie']:.2f} cos {res['cos_mapped_native']:.2f}",
            flush=True,
        )
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
