"""Pack the per-patch BSF-8 dictionaries into the feature browser's data format (schema `vfb/1`). Laptop only ($0).

    .venv/bin/python experiments/vjepa-patch-sae/pack_browser.py [--raw scratch/browser_raw/main] [--out browser]

Input: `acts_ep5.npz` written by `modal_app.export_browser` (same clips and layout as the browser's own export:
ids, uint8 activations (clips, 5 blocks, 2048 tokens, 256 units) on one scale per block x unit) and the score files in
results/raw/scores/. Output, under --out:

  n2-bsf8/features.json              one vfb/1 feature record per active unit (same fields the browser's Evidence board
                                     reads: physics_label, physics_r2, best_cue, best_cue_r2, beats_every_cue, twin_r2,
                                     physics{}, cues{}, map, neighbours, ...); `removal` and `nfp` are null (not measured
                                     here), `nfp_n2` holds this study's NFP statistics per concept instead
  n2-bsf8/ep5/f/<feature>.json       per feature: histogram, every clip's trace, top and quantile clips, heatmaps
  n2-bsf8/ep5/c/<clip>.b<block>.json per clip and block: feature lanes and the two strongest units per patch
  dictionary.json                    the entry to append to the browser's manifest.json -> "dictionaries"

To show it in the browser: copy `n2-bsf8/` into `vjepa-feature-browser/report/browser/data/` and append
`dictionary.json` to `manifest.json` -> `dictionaries`. Clips, sprites and surprise are the browser's own (same ids).
The packing helpers (sparse heatmaps, labels, top/quantile picks) are imported from the browser's `pack.py`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vjepa-feature-browser"))
import pack as vfb

sys.path.insert(0, str(HERE))
import n2lib as nl

BLOCKS = [6, 12, 16, 20, 23]
DICT = "n2-bsf8"
SCORES = HERE / "results" / "raw" / "scores"


def records_for_block(b, twin):
    s = json.loads((SCORES / "main" / f"n2_b{b:02d}_bsf8.json").read_text())
    t1, t4 = s["t1"], s.get("t4", {})
    alpha = t4.get("alpha")
    out = {}
    for u in range(s["G"]):
        if not t1["active"][u]:
            continue
        phys, cue = t1["best_physics"][u], t1["best_shortcut"][u]
        tw = None
        if twin is not None:
            tw = max(twin["t1"]["test_r2"][phys][v] for v in range(twin["G"]) if twin["t1"]["active"][v])
        nfp_n2 = None
        if "p_by_concept" in t4:
            nfp_n2 = {c: {"t": t4["t_by_concept"][c][u], "p": t4["p_by_concept"][c][u]} for c in nl.NFP_CONCEPTS}
        out[u] = {
            "id": f"b{b}-f{u:03d}",
            "block": b,
            "unit": u,
            "firing": t1["firing_test"][u],
            "physics_label": phys,
            "physics_r2": t1["test_r2"][phys][u],
            "best_cue": cue,
            "best_cue_r2": t1["test_r2"][cue][u],
            "beats_every_cue": t1["phys_minus_short"][u] >= 0.10,
            "ep5_margin": t1["phys_minus_short"][u],
            "ep5_ci": [t1["ci_lo"][u], t1["ci_hi"][u]],
            "best_label": t1["best_label"][u],
            "category": nl.GROUPS[t1["best_label"][u]],
            "twin_r2": tw,
            "physics": {k: t1["test_r2"][k][u] for k in nl.PHYSICS},
            "cues": {k: t1["test_r2"][k][u] for k in nl.SHORTCUT},
            "removal": None,
            "nfp": None,
            "nfp_n2": nfp_n2,
            "temporal_flag_speed": bool(nfp_n2 and nfp_n2["speed"]["p"] < alpha),
            "hidden_auc_test": s["t2"]["test_auc"][u],
            "contact_auc_test": s["t3"]["test_auc"][u],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(HERE / "scratch" / "browser_raw" / "main"))
    ap.add_argument("--out", default=str(HERE / "browser"))
    args = ap.parse_args()
    out = Path(args.out)
    if (out / DICT).exists():
        shutil.rmtree(out / DICT)
    twin = json.loads((SCORES / "twin" / "twin_b23_bsf8.json").read_text())
    feats = {}
    for b in BLOCKS:
        for u, r in records_for_block(b, twin if b == 23 else None).items():
            feats[(b, u)] = r
    active = {b: sorted(u for (bb, u) in feats if bb == b) for b in BLOCKS}

    z = np.load(Path(args.raw) / "acts_ep5.npz")
    ids = [str(i) for i in z["ids"]]
    assert [int(x) for x in z["blocks"]] == BLOCKS
    acts = z["acts"]  # (N, L, 2048, 256) uint8
    N = len(ids)
    tr = acts.reshape(N, len(BLOCKS), 8, 256, 256).max(3)  # per-tubelet peak
    peak = tr.max(2)
    sizes = {"features": 0, "clipfiles": 0}
    for li, b in enumerate(BLOCKS):
        for u in active[b]:
            p = peak[:, li, u]
            order = np.argsort(-p, kind="stable")
            top = [int(i) for i in order[: vfb.N_TOP] if p[i] > 0]
            firing = np.flatnonzero(p > 0)
            fsorted = firing[np.argsort(p[firing], kind="stable")]
            quant = []
            for lo, hi, name in vfb.BANDS:
                if len(fsorted) < 8:
                    break
                a0 = int(lo * len(fsorted))
                seg = fsorted[a0 : max(int(hi * len(fsorted)), a0 + 1)]
                pick = sorted({int(seg[k]) for k in np.linspace(0, len(seg) - 1, min(vfb.N_Q, len(seg))).astype(int)})
                quant.append({"band": name, "clips": [i for i in pick if i not in top]})
            shown = sorted(set(top) | {i for q in quant for i in q["clips"]})
            rec = {
                "schema": "vfb/1",
                "feature": f"b{b}-f{u:03d}",
                "dataset": "ep5",
                "dictionary": DICT,
                "scale": float(z["scale"][li, u]),
                "hist": np.histogram(p[p > 0], bins=16, range=(0, 256))[0].tolist(),
                "n_zero": int((p == 0).sum()),
                "n_clips": N,
                "traces": vfb.b64(tr[:, li, :, u]),
                "top": [{"i": i, "peak": int(p[i])} for i in top],
                "quantiles": [
                    {"band": q["band"], "clips": [{"i": i, "peak": int(p[i])} for i in q["clips"]]} for q in quant
                ],
                "heat": {str(i): vfb.sparse(acts[i, li, :, u]) for i in shown},
                "strong_clips": int((p >= 0.5 * max(int(p.max()), 1)).sum()),
                "firing_clips": int(len(firing)),
            }
            feats[(b, u)]["datasets"] = {
                "ep5": {"firing_clips": rec["firing_clips"], "strong_clips": rec["strong_clips"], "n_clips": N}
            }
            sizes["features"] += vfb.dump(out / DICT / "ep5" / "f" / f"b{b}-f{u:03d}.json", rec)
    for i, c in enumerate(ids):
        for li, b in enumerate(BLOCKS):
            A = acts[i, li][:, active[b]]
            pk = peak[i, li, active[b]]
            lanes = [int(j) for j in np.argsort(-pk, kind="stable")[: vfb.N_LANES] if pk[j] > 0]
            top2 = np.argsort(-A, axis=1, kind="stable")[:, :2]
            val = np.take_along_axis(A, top2, 1)
            buf = np.zeros((2048, 3), np.uint8)
            buf[:, :2] = np.array(active[b], np.uint8)[top2]
            buf[:, 2] = ((val[:, 0] >> 4) << 4) | (val[:, 1] >> 4)
            sizes["clipfiles"] += vfb.dump(
                out / DICT / "ep5" / "c" / f"{c}.b{b}.json",
                {
                    "clip": c,
                    "block": b,
                    "lanes": [
                        {
                            "feature": f"b{b}-f{active[b][j]:03d}",
                            "trace": tr[i, li, :, active[b][j]].tolist(),
                            "peak": int(pk[j]),
                            "heat": vfb.sparse(acts[i, li, :, active[b][j]]),
                        }
                        for j in lanes
                    ],
                    "patch_top2": vfb.b64(buf),
                },
            )
    from sklearn.manifold import TSNE

    for li, b in enumerate(BLOCKS):
        X = tr[:, li][:, :, active[b]].reshape(-1, len(active[b])).T.astype(np.float32)
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
        cos = Xn @ Xn.T
        xy = TSNE(n_components=2, metric="cosine", init="pca", perplexity=min(20, len(X) - 1), random_state=0)
        xy = xy.fit_transform(X + 1e-6)
        xy = (xy - xy.min(0)) / (np.ptp(xy, 0) + 1e-9)
        for j, u in enumerate(active[b]):
            nb = [int(k) for k in np.argsort(-cos[j]) if k != j][:4]
            f = feats[(b, u)]
            f["map"] = [round(float(xy[j, 0]), 4), round(float(xy[j, 1]), 4)]
            f["neighbours"] = [{"id": f"b{b}-f{active[b][k]:03d}", "cos": round(float(cos[j, k]), 3)} for k in nb]
    for f in feats.values():
        f["label_text"] = vfb.LABEL_TEXT[f["best_label"]]
        f["physics_label_text"] = vfb.LABEL_TEXT[f["physics_label"]]
        f["best_cue_text"] = vfb.LABEL_TEXT[f["best_cue"]]
    ordered = sorted(feats.values(), key=lambda f: (f["block"], f["unit"]))
    sizes["features.json"] = vfb.dump(
        out / DICT / "features.json", {"schema": "vfb/1", "dictionary": DICT, "features": ordered}
    )
    entry = {
        "id": DICT,
        "label": "Per-patch block-sparse featurizer, 256 blocks × 8 dims",
        "version": "v2",
        "blocks": BLOCKS,
        "default_block": 23,
        "n_active": len(ordered),
        "datasets": ["ep5"],
        "caveat": "Trained on every patch token of 2,240 training clips (4.6 million tokens per block), not only the "
        "ball's. Removal effects and the browser's own temporal test were not measured for this dictionary; its "
        "temporal flag is this study's No-False-Positives test on a moving disk (speed concept).",
    }
    vfb.dump(out / "dictionary.json", entry)
    total = sum(p.stat().st_size for p in (out / DICT).rglob("*") if p.is_file())
    print(len(ordered), "features;", {k: f"{v / 1e6:.1f} MB" for k, v in sizes.items()}, f"total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
