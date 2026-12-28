"""Pack the export stage's outputs into the browser's static data bundle (schema `vfb/1`). Laptop only ($0).

    .venv/bin/python experiments/vjepa-feature-browser/pack.py [--tag main] [--out experiments/vjepa-feature-browser/report/browser/data]

The bundle is the browser's whole data interface; a live server (`steerlab inspect --video`, later) or a new
dictionary (note 2's per-patch SAE, v2) plugs in by serving the same paths:

  manifest.json                          model, dictionaries, datasets, grid, summary counts
  <ds>/clips.json                        clip list with labels; sprites at <ds>/sprites/<clip>.jpg (4 x 4 frames)
  <ds>/s/<clip>.json                     predictor surprise per future tubelet and per token
  ep5/steer.json                         the steering gate's table: edit vs random, by layer (mask token 0)
  ep5/decoded.json, ep5/decoded/<clip>/   the picture decoder's strips (vjd/1) with probe and picture shares
  <dict>/features.json                   one record per feature: scores, controls, map position, neighbours
  <dict>/<ds>/f/<feature>.json           per feature and dataset: histogram, every clip's trace, top + quantile clips
  <dict>/<ds>/c/<clip>.b<block>.json     per clip and block: feature lanes (trace + heatmap), top-2 features per patch

Heatmaps are sparse: base64 of (token uint16 big-endian, value uint8) triples; token = t*256 + row*16 + col; values
are 0-255 on one scale per (block, feature) shared by every dataset. A heatmap that starts with "Q" is dense instead:
all 2,048 values at 4 bits, two per byte (high nibble first); multiply by 17 to get 0-255. patch_top2 holds 3 bytes per
token: the two strongest units, then both values at 4 bits.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VOLD = HERE / "data" / "vol"
BLOCKS = [6, 12, 16, 20, 23]
DICT = "ep5-bsf8"
N_TOP, N_Q, N_LANES = 12, 4, 8
BANDS = [(0.75, 0.90, "75–90th percentile"), (0.50, 0.75, "50–75th percentile"), (0.25, 0.50, "25–50th percentile")]
LABEL_TEXT = {
    "vx": "sideways velocity",
    "vy": "velocity away from the camera",
    "vz": "vertical velocity",
    "speed": "3D speed",
    "direction": "direction of motion",
    "depth": "depth",
    "hidden": "hidden behind the wall",
    "row": "row in the frame",
    "col": "column in the frame",
    "area": "visible area",
    "area_change": "area change",
    "pix_speed": "pixel speed",
    "pix_direction": "pixel direction",
    "colour": "colour",
    "texture": "texture",
    "shape": "shape",
    "bright": "brightness",
}


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def sparse(heat: np.ndarray) -> str:
    """(2048,) uint8 -> base64 triples, or "Q" + base64 of all 2,048 values at 4 bits (two per byte) when shorter."""
    idx = np.flatnonzero(heat)
    if 3 * len(idx) > heat.size // 2:
        q = (heat.astype(np.uint8) >> 4).reshape(-1, 2)
        return "Q" + b64((q[:, 0] << 4) | q[:, 1])
    buf = np.zeros((len(idx), 3), np.uint8)
    buf[:, 0], buf[:, 1], buf[:, 2] = idx >> 8, idx & 255, heat[idx]
    return b64(buf)


def dump(path: Path, obj) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(obj, separators=(",", ":"))
    path.write_text(s)
    return len(s)


def auroc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """AUROC per column: P(pos > neg) + 0.5 P(tie). pos (n1, F), neg (n0, F)."""
    gt = (pos[:, None, :] > neg[None, :, :]).mean((0, 1))
    eq = (pos[:, None, :] == neg[None, :, :]).mean((0, 1))
    return gt + 0.5 * eq


def ep5_clips(ids):
    meta = {}
    for fam in ("motion", "perm"):
        for line in open(VOLD / f"main_{fam}.jsonl"):
            r = json.loads(line)
            meta[r["id"]] = r
    out = []
    for c in ids:
        r = meta[c]
        p, rows = r["params"], r["rows"]
        perm = r["family"] == "perm"
        group = "permanence" if perm else ("bouncing" if r.get("bounce") else "rolling")
        title = {
            "permanence": "Ball passes behind a wall",
            "bouncing": f"Bouncing {p.get('shape', 'sphere')}",
            "rolling": f"Rolling {p.get('shape', 'sphere')}",
        }[group]
        out.append(
            {
                "id": c,
                "title": title.replace("box", "cube"),
                "group": group,
                "facts": {
                    "colour": p["colour"],
                    "texture": p["texture"],
                    "shape": p.get("shape", "sphere").replace("box", "cube"),
                    "speed_mps": round(p["speed"], 2),
                    "pixel_travel_px": None if perm else round(r.get("pixel_travel", 0.0), 1),
                },
                "per_t": {
                    "speed": [round(x["speed"], 2) for x in rows],
                    "vz": [round(x["vz"], 2) for x in rows],
                    "depth": [round(x["depth"], 2) for x in rows],
                    "hidden": [int(x["hidden"]) for x in rows],
                    "pix_speed": [round(x["pix_speed"], 1) for x in rows],
                },
                "cell": 16 * p["s_bin"] + p["d_bin"] if "s_bin" in p else None,
            }
        )
    return out


def extra_clips(name, ids):
    z = np.load(HERE / "data" / "extra" / f"{name}.npz")
    labels = dict(zip([str(x) for x in z["ids"]], json.loads(str(z["labels"]))))
    out = []
    for c in ids:
        lab = labels[c]
        if name == "ep6":
            out.append(
                {
                    "id": c,
                    "title": f"{lab['vtype'].replace('_', ' ').capitalize()}: {lab['kind']} twin",
                    "pair": lab["pair"],
                    "group": lab["kind"],
                    "facts": {
                        "violation": lab["vtype"].replace("_", " "),
                        "twin": lab["kind"],
                        "violation_frame": lab["v"],
                    },
                    "event_t": lab["v"] // 2,
                }
            )
        else:
            scene = "Ball into a glass" if lab["kind"] == "glass" else "Ball near a table edge"
            out.append(
                {
                    "id": c,
                    "title": f"{scene}: {lab['outcome']}",
                    "pair": lab["pair"],
                    "group": lab["outcome"],
                    "facts": {"scene": lab["kind"], "outcome": lab["outcome"], "accident_frame": lab["accident_frame"]},
                    "event_t": lab["accident_frame"] // 2,
                }
            )
    return out


def steer():
    """The steering gate's table (vjepa-steer-gate, predictor mask token 0): for direction and speed edits at layers
    12/16/20/24 on the object's or all context tokens, the forecast's move toward the target divided by the mean move
    of 20 random edits of the same size, read with the gate's primary readout (a probe trained on forecasts, "sal"
    pooling; Amendment 1 there). Copied from experiments/vjepa-steer-gate/results/effects_vitl*.json into data/g0/."""
    out = {
        "readout": "fc-sal_mask0",
        "source": "vjepa-steer-gate",
        "note": "../../../vjepa-steer-gate/report/",
        "rows": [],
    }
    for net, fn in (("trained", "effects_vitl.json"), ("random weights", "effects_vitl-random.json")):
        path = HERE / "data" / "g0" / fn
        if not path.exists():
            continue
        E = json.loads(path.read_text())
        if net == "trained":
            out["n_clips"], out["n_random"] = E["n_clips"], E["n_random"]
        else:
            out["n_clips_twin"], out["n_random_twin"] = E["n_clips"], E["n_random"]
        R = E[out["readout"]]
        for L in (12, 16, 20, 24):
            for toks in ("obj", "frame"):
                cell = R.get(f"L{L}_{toks}")
                if not cell:
                    continue
                for q in ("dir", "spd"):
                    row = {"net": net, "layer": L, "tokens": toks, "quantity": q}
                    for m in ("spline", "linear"):
                        e = cell.get(f"{q}_{m}")
                        if e:
                            row[m] = {"ratio": round(e["ratio_to_random"], 2), "beats_2x": bool(e["beats_random_2x"])}
                    out["rows"].append(row)
    return out


def decoded(out: Path) -> dict | None:
    """The picture decoder's strips (vjepa-decoder, schema vjd/1; copied into data/n3/): per clip and target, the real
    future, the simulator's counterfactual and decoded forecasts (no edit, probe pushes, an on-manifold edit, a random
    edit), each with its probe share and picture share from edits_g0_rows.jsonl.gz (the same layer, token set,
    quantity, kind and target index). Sprites are copied to ep5/decoded/<clip>/."""
    import gzip
    import re

    src = HERE / "data" / "n3"
    if not (src / "decoded.json").exists():
        return None
    D = json.loads((src / "decoded.json").read_text())
    rows = {}
    for line in gzip.open(src / "edits_g0_rows.jsonl.gz", "rt"):
        r = json.loads(line)
        rows[(r["id"], r["layer"], r["set"], r["var"], r["arm"], r["k"])] = r
    pat = re.compile(r"L(\d+)_(obj|frame)_(dir|spd)_(linear|spline|shift|random)_(\d+)$")
    for c in D["clips"]:
        for g in c["groups"]:
            for row in g["rows"]:
                name = Path(row["sprite"]).name
                dst = out / "ep5" / "decoded" / c["id"] / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src / row["sprite"], dst)
                row["sprite"] = f"decoded/{c['id']}/{name}"
                m = pat.match(row["key"])
                if m:
                    r = rows.get((c["id"], int(m[1]), m[2], m[3], m[4], int(m[5])))
                    if r and r.get("valid", True):
                        row["probe_share"] = round(r["f_probe"], 3)
                        row["picture_share"] = round(r["f_dec_pred_loc"], 3)
                        row["shift_px"] = round(r["shift_px_pred_loc"], 3)
    D["note"] = "../../../vjepa-decoder/report/"
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default=str(HERE / "report" / "browser" / "data"))
    ap.add_argument("--surprise-tag", default="mask0", help="run whose surprise.npz (mask token 0) replaces the lane")
    args = ap.parse_args()
    D = HERE / "data" / "browser" / args.tag
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    scores = json.loads((HERE / "results" / "scores.json").read_text())
    feats = {(r["block"], r["unit"]): r for r in scores}
    active = {b: sorted(u for (bb, u) in feats if bb == b) for b in BLOCKS}
    sizes = {}
    traces_ep5 = None
    n_by_ds = {}

    for ds in ("ep5", "ep6", "ep9"):
        z = np.load(D / f"acts_{ds}.npz")
        ids = [str(i) for i in z["ids"]]
        acts, surprise = z["acts"], z["surprise"].astype(np.float32)  # (N, L, 2048, 256), (N, 1024)
        sp = HERE / "data" / "browser" / args.surprise_tag / "surprise.npz"
        if sp.exists():  # the rerun with the predictor's trained mask token
            zs = np.load(sp)
            assert [str(i) for i in zs[f"ids_{ds}"]] == ids, ds
            surprise = zs[f"s_{ds}"].astype(np.float32)
        clips = ep5_clips(ids) if ds == "ep5" else extra_clips(ds, ids)
        N = n_by_ds[ds] = len(ids)
        (out / ds / "sprites").mkdir(parents=True, exist_ok=True)
        for c in clips:
            shutil.copy(D / "sprites" / ds / f"{c['id']}.jpg", out / ds / "sprites" / f"{c['id']}.jpg")
        sizes[f"{ds}/clips"] = dump(out / ds / "clips.json", clips)
        smax = float(surprise.max())
        for i, c in enumerate(clips):
            s = surprise[i]
            dump(
                out / ds / "s" / f"{c['id']}.json",
                {
                    "per_t": [round(float(s[t * 256 : (t + 1) * 256].mean()), 4) for t in range(4)],
                    "scale": smax,
                    "heat": b64(np.clip(np.rint(s / smax * 255), 0, 255).astype(np.uint8)),
                },
            )
        tr = acts.reshape(N, len(BLOCKS), 8, 256, 256).max(3)  # (N, L, 8, 256) per-tubelet peak
        peak = tr.max(2)  # (N, L, 256)
        if ds == "ep5":
            traces_ep5 = tr
        sep = {}
        if ds in ("ep6", "ep9"):
            pos_kind = "impossible" if ds == "ep6" else "accident"
            is_pos = np.array([c["group"] == pos_kind for c in clips])
            ev = np.array([c["event_t"] for c in clips])
            after = np.stack([tr[i, :, ev[i] :].max(1) for i in range(N)])  # (N, L, 256) peak from the event on
            pair = np.array([c["pair"] for c in clips])
            upairs = sorted(set(pair))
            rng = np.random.default_rng(0)
            for li, b in enumerate(BLOCKS):
                X = after[:, li, active[b]].astype(np.float32)
                a = auroc(X[is_pos], X[~is_pos])
                null = []
                for _ in range(200):  # swap the labels inside random pairs
                    flip = {p: rng.random() < 0.5 for p in upairs}
                    lab = np.array([is_pos[i] ^ flip[pair[i]] for i in range(N)])
                    null.append(np.abs(auroc(X[lab], X[~lab]) - 0.5))
                null95 = np.percentile(np.stack(null), 95, axis=0)
                for j, u in enumerate(active[b]):
                    sep[(b, u)] = {"auroc": round(float(a[j]), 3), "null95": round(0.5 + float(null95[j]), 3)}
        for li, b in enumerate(BLOCKS):
            for u in active[b]:
                p = peak[:, li, u]
                order = np.argsort(-p, kind="stable")
                top = [int(i) for i in order[:N_TOP] if p[i] > 0]
                firing = np.flatnonzero(p > 0)
                fsorted = firing[np.argsort(p[firing], kind="stable")]
                quant = []
                for lo, hi, name in BANDS:
                    if len(fsorted) < 8:
                        break
                    a0 = int(lo * len(fsorted))
                    seg = fsorted[a0 : max(int(hi * len(fsorted)), a0 + 1)]
                    pick = sorted({int(seg[k]) for k in np.linspace(0, len(seg) - 1, min(N_Q, len(seg))).astype(int)})
                    quant.append({"band": name, "clips": [i for i in pick if i not in top]})
                shown = sorted(set(top) | {i for q in quant for i in q["clips"]})
                rec = {
                    "schema": "vfb/1",
                    "feature": f"b{b}-f{u:03d}",
                    "dataset": ds,
                    "dictionary": DICT,
                    "scale": float(z["scale"][li, u]),
                    "hist": np.histogram(p[p > 0], bins=16, range=(0, 256))[0].tolist(),
                    "n_zero": int((p == 0).sum()),
                    "n_clips": N,
                    "traces": b64(tr[:, li, :, u]),  # (N, 8) uint8 in clips.json order
                    "top": [{"i": i, "peak": int(p[i])} for i in top],
                    "quantiles": [
                        {"band": q["band"], "clips": [{"i": i, "peak": int(p[i])} for i in q["clips"]]} for q in quant
                    ],
                    "heat": {str(i): sparse(acts[i, li, :, u]) for i in shown},
                    "strong_clips": int((p >= 0.5 * max(int(p.max()), 1)).sum()),
                    "firing_clips": int(len(firing)),
                }
                if (b, u) in sep:
                    rec["separation"] = sep[(b, u)]
                feats[(b, u)].setdefault("datasets", {})[ds] = {
                    "firing_clips": rec["firing_clips"],
                    "strong_clips": rec["strong_clips"],
                    "n_clips": N,
                    **({"separation": sep[(b, u)]} if (b, u) in sep else {}),
                }
                sizes[f"{ds}/features"] = sizes.get(f"{ds}/features", 0) + dump(
                    out / DICT / ds / "f" / f"b{b}-f{u:03d}.json", rec
                )
        for i, c in enumerate(clips):
            for li, b in enumerate(BLOCKS):
                A = acts[i, li][:, active[b]]  # (2048, n_active)
                pk = peak[i, li, active[b]]
                lanes = [int(j) for j in np.argsort(-pk, kind="stable")[:N_LANES] if pk[j] > 0]
                top3 = np.argsort(-A, axis=1, kind="stable")[:, :2]
                val = np.take_along_axis(A, top3, 1)
                buf = np.zeros((2048, 3), np.uint8)
                buf[:, :2] = np.array(active[b], np.uint8)[top3]  # unit index 0-255
                buf[:, 2] = ((val[:, 0] >> 4) << 4) | (val[:, 1] >> 4)
                sizes[f"{ds}/clipfiles"] = sizes.get(f"{ds}/clipfiles", 0) + dump(
                    out / DICT / ds / "c" / f"{c['id']}.b{b}.json",
                    {
                        "clip": c["id"],
                        "block": b,
                        "lanes": [
                            {
                                "feature": f"b{b}-f{active[b][j]:03d}",
                                "trace": tr[i, li, :, active[b][j]].tolist(),
                                "peak": int(pk[j]),
                                "heat": sparse(acts[i, li, :, active[b][j]]),
                            }
                            for j in lanes
                        ],
                        "patch_top2": b64(buf),  # (2048, [unit1, unit2, value1 << 4 | value2]) at 4 bits
                    },
                )
        print(ds, "packed", N, "clips", flush=True)

    from sklearn.manifold import TSNE

    for li, b in enumerate(BLOCKS):
        X = traces_ep5[:, li][:, :, active[b]].reshape(-1, len(active[b])).T.astype(np.float32)  # (F, N*8)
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
        f["label_text"] = LABEL_TEXT[f["best_label"]]
        f["physics_label_text"] = LABEL_TEXT[f["physics_label"]]
        f["best_cue_text"] = LABEL_TEXT[f["best_cue"]]
    ordered = sorted(feats.values(), key=lambda f: (f["block"], f["unit"]))
    sizes["features.json"] = dump(
        out / DICT / "features.json", {"schema": "vfb/1", "dictionary": DICT, "features": ordered}
    )
    dump(out / "ep5" / "steer.json", steer())
    dec = decoded(out)
    if dec:
        sizes["ep5/decoded"] = dump(out / "ep5" / "decoded.json", dec)
    summary = json.loads((HERE / "results" / "summary.json").read_text())
    manifest = {
        "schema": "vfb/1",
        "model": {"name": "V-JEPA 2 ViT-L", "hf": "facebook/vjepa2-vitl-fpc64-256"},
        "grid": {"t": 8, "h": 16, "w": 16, "frames": 16, "sprite": {"cols": 4, "rows": 4, "px": 192}},
        "mode": "static",
        "dictionaries": [
            {
                "id": DICT,
                "label": "Block-sparse featurizer, 256 blocks × 8 dims",
                "version": "v1",
                "blocks": BLOCKS,
                "default_block": 23,
                "n_active": summary["n_active"],
                "caveat": "Trained on the ball's tokens (plus an equal number of background tokens), so heatmaps "
                "away from the ball are approximate.",
            }
        ],
        "datasets": [
            {
                "id": "ep5",
                "label": "Rolling balls",
                "source": "World models Ep 5",
                "n": n_by_ds["ep5"],
                "scored": True,
                "about": "Held-out MuJoCo clips: spheres and cubes rolling at a known 3D speed, some bouncing, some "
                "passing behind a wall.",
            },
            {
                "id": "ep6",
                "label": "Possible vs impossible",
                "source": "World models Ep 6",
                "n": n_by_ds["ep6"],
                "scored": False,
                "pos_kind": "impossible",
                "about": "Matched twins, identical until one violation: through a wall, teleport, vanish, gravity "
                "flips, identity change.",
            },
            {
                "id": "ep9",
                "label": "Accident vs near miss",
                "source": "World models Ep 9",
                "n": n_by_ds["ep9"],
                "scored": False,
                "pos_kind": "accident",
                "about": "Pairs that start from the same picture and end in an accident or a near miss.",
            },
        ],
        "summary": summary,
    }
    dump(out / "manifest.json", manifest)
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print({k: f"{v / 1e6:.1f} MB" for k, v in sizes.items()}, f"total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
