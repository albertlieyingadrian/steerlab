"""Everything that runs remotely for vjepa-decoder (N3). COSTS MONEY: Modal profile albertlieyingadrian only. App
`vjepa-decoder`; it reads Ep 5's clips and steering specs on volume `vjepa-physics` (/n1/, read only) and writes
under /n3/<data>/. Deployed once, then driven by run.py with spawn(), so a dropped laptop cannot stop a job.

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/vjepa-decoder/modal_app.py

Functions (all 1 x L40S)
  extract       encoder targets (all 2,048 tokens) + predictor outputs (1,024) + 64 x 64 frames per clip, in shards
  train         one of: locator (the ruler, real frames only), tgt (D_tgt), pred (D_pred)
  validate      locator pass bar and mutation tests; decoder ball error on test clips; floors; validation strips
  decode_edits  re-run an edit spec (Ep 5's or G0's) at several scales; probe readout + decoded positions per edit;
                known-answer swap; counterfactual reconstruction; strips

Cost cap (GPU lesson A3): every function has a hard timeout; run.py refuses a launch whose worst case would pass CAP_USD.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "vjepa-decoder"
VOLNAME = "vjepa-physics"
VOL = "/vol"
N1 = f"{VOL}/n1"
N3 = f"{VOL}/n3"
L40S_USD_PER_H = 1.95
TIMEOUT_MIN = {"extract": 60, "train": 90, "validate": 40, "decode_edits": 120}
SWAP_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)

app = modal.App(APP)
volume = modal.Volume.from_name(VOLNAME)
ENV = {"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.22.2",
        "numpy<2.4",
        "scipy==1.15.3",
        "einops",
        "huggingface_hub",
        "pillow",
    )
    .env(ENV)
)
if modal.is_local():
    for _f in ("vjtools.py", "decoder.py"):
        image = image.add_local_file(HERE / _f, f"/root/exp/{_f}")
KW = {"volumes": {VOL: volume}, "image": image, "gpu": "L40S", "cpu": 8, "memory": 65536}


def _setup():
    import sys

    sys.path.insert(0, "/root/exp")


def _ledger(name: str, t0: float, extra: dict | None = None):
    rec = {
        "fn": name,
        "seconds": round(time.time() - t0, 1),
        "gpu": "L40S",
        "usd_est": round((time.time() - t0) / 3600 * L40S_USD_PER_H, 4),
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **(extra or {}),
    }
    Path(f"{N3}/ledger").mkdir(parents=True, exist_ok=True)
    # One file per call: parallel containers appending to one file overwrote each other in Ep 5.
    Path(f"{N3}/ledger/{name}_{int(t0)}_{uuid.uuid4().hex[:6]}.json").write_text(json.dumps(rec))
    volume.commit()


def _meta(fam: str = "motion") -> dict:
    return {r["id"]: r for r in (json.loads(x) for x in open(f"{N1}/meta/main_{fam}.jsonl"))}


def _down(rgb):
    """(T, 256, 256, 3) uint8 -> (T, 64, 64, 3) uint8 by area averaging."""
    import numpy as np

    return np.round(rgb.reshape(rgb.shape[0], 64, 4, 64, 4, 3).mean((2, 4))).astype(np.uint8)


def _down_mask(m):
    import numpy as np

    return np.round(m.reshape(m.shape[0], 64, 4, 64, 4).mean((2, 4)) * 255).astype(np.uint8)


# =====================================================================================================================
# Extract
# =====================================================================================================================


@app.function(timeout=TIMEOUT_MIN["extract"] * 60, **KW)
def extract(
    ids: list[str],
    data: str = "main",
    shard_size: int = 50,
    batch: int = 8,
    mask_index: int | None = None,
    only_pred: bool = False,
):
    """Per clip: layer-normed encoder output (2,048 tokens), predictor output for tokens 1024-2047, 64 x 64 frames and
    ball cover, true centres / 4. Shards are named by their first clip id; finished shards are skipped (resumable)."""
    _setup()
    import numpy as np
    import torch
    import torch.nn.functional as F

    import vjtools as vj

    t0 = time.time()
    volume.reload()
    meta = _meta()
    out = Path(f"{N3}/{data}/tok")
    out.mkdir(parents=True, exist_ok=True)
    model, proc = vj.load_model("vitl")
    for s in range(0, len(ids), shard_size):
        shard = ids[s : s + shard_size]
        path = out / f"shard_{shard[0]}.npz"
        if path.exists():
            continue
        tgt, pred, frames, masks = [], [], [], []
        for b in range(0, len(shard), batch):
            cids = shard[b : b + batch]
            rgbs, ms = [], []
            for cid in cids:
                rgb, _v, am = vj.load_clip(cid)
                rgbs.append(rgb)
                ms.append(am)
            pix = torch.cat([vj.to_pixels(proc, r) for r in rgbs]).cuda()
            with torch.no_grad():
                if not only_pred:
                    h = model(pix, skip_predictor=True).last_hidden_state
                    tgt.append(F.layer_norm(h, (h.shape[-1],)).half().cpu().numpy())
                pred.append(vj.predict(model, pix[:, :8], mask_index=mask_index).half().cpu().numpy())
            frames += [_down(r) for r in rgbs]
            masks += [_down_mask(m) for m in ms]
        centres = np.array([np.array(meta[c]["pixels"], np.float32) / 4.0 for c in shard])
        tmp = out / f"tmp_{shard[0]}.npz"
        extra = {} if only_pred else {"tgt": np.concatenate(tgt)}
        np.savez(
            tmp,
            ids=np.array(shard),
            **extra,
            pred=np.concatenate(pred),
            frames=np.stack(frames),
            masks=np.stack(masks),
            centres=centres,
        )
        tmp.rename(path)  # a shard exists only once it is complete
        volume.commit()
        print(f"{path.name} {s + len(shard)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    _ledger("extract", t0, {"data": data, "clips": len(ids), "mask_index": mask_index})
    return {"clips": len(ids), "seconds": time.time() - t0}


def _load(data: str, keys: tuple[str, ...], splits: tuple[str, ...], device: str = "cuda"):
    """Load the shards of `data`, keeping clips in `splits`. Token arrays go to the GPU shard by shard."""
    import numpy as np
    import torch

    meta = _meta()
    files = sorted(Path(f"{N3}/{data}/tok").glob("shard_*.npz"))
    ids, parts = [], {k: [] for k in keys}
    for f in files:
        z = np.load(f)
        zid = [str(c) for c in z["ids"]]
        keep = np.array([meta[c]["split"] in splits for c in zid])
        if not keep.any():
            continue
        ids += [c for c, k in zip(zid, keep) if k]
        for k in keys:
            parts[k].append(torch.from_numpy(z[k][keep]).to(device))
    out = {k: torch.cat(v) for k, v in parts.items()}
    if "tgt" in out:
        out["tgt"] = out["tgt"].reshape(len(ids), 8, 256, -1)
    if "pred" in out:
        out["pred"] = out["pred"].reshape(len(ids), 4, 256, -1)
    split = np.array([meta[c]["split"] for c in ids])
    return ids, split, out


# =====================================================================================================================
# Train
# =====================================================================================================================


@app.function(timeout=TIMEOUT_MIN["train"] * 60, **KW)
def train(which: str, data: str = "main", epochs: int | None = None, seed: int = 0):
    _setup()
    import numpy as np
    import torch

    import decoder as dc

    t0 = time.time()
    volume.reload()
    keys = {"locator": ("frames", "centres"), "tgt": ("tgt", "frames", "masks"), "pred": ("pred", "frames", "masks")}
    ids, split, D = _load(data, keys[which], ("train", "dev"))
    tr, dv = np.flatnonzero(split == "train"), np.flatnonzero(split == "dev")
    print(f"{which}: {len(tr)} train, {len(dv)} dev clips, load {time.time() - t0:.0f}s", flush=True)
    if which == "locator":
        model, hist = dc.train_locator(D["frames"], D["centres"], tr, dv, epochs=epochs or 12, seed=seed)
    elif which == "tgt":
        model, hist = dc.train_decoder(
            D["tgt"], list(range(8)), D["frames"], D["masks"], tr, dv, epochs=epochs or 30, seed=seed
        )
    else:
        model, hist = dc.train_decoder(
            D["pred"], [4, 5, 6, 7], D["frames"], D["masks"], tr, dv, epochs=epochs or 30, seed=seed
        )
    mdir = Path(f"{N3}/{data}/models")
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), mdir / f"{which}_s{seed}.pt")
    (mdir / f"{which}_s{seed}_hist.json").write_text(json.dumps(hist))
    volume.commit()
    _ledger("train", t0, {"which": which, "data": data, "seed": seed})
    key = "dev_err_px" if which == "locator" else "dev_loss"
    return {"which": which, "seconds": time.time() - t0, "best": min(hist, key=lambda h: h[key])}


def _models(data: str, pred_seed: int = 0, pred_data: str | None = None):
    import torch

    import decoder as dc

    mdir = Path(f"{N3}/{data}/models")
    loc = dc.Locator().cuda()
    loc.load_state_dict(torch.load(mdir / "locator_s0.pt"))
    dt = dc.Decoder().cuda()
    dt.load_state_dict(torch.load(mdir / "tgt_s0.pt"))
    dp = dc.Decoder().cuda()
    dp.load_state_dict(torch.load(Path(f"{N3}/{pred_data or data}/models") / f"pred_s{pred_seed}.pt"))
    return loc.eval(), dt.eval(), dp.eval()


def _to8(t):
    """(..., 3, 64, 64) float in [0, 1] -> (..., 64, 64, 3) uint8."""
    return (t.clamp(0, 1) * 255).round().byte().movedim(-3, -1).cpu().numpy()


# =====================================================================================================================
# Validate
# =====================================================================================================================


@app.function(timeout=TIMEOUT_MIN["validate"] * 60, **KW)
def validate(data: str = "main", pred_seed: int = 0, n_strip: int = 6, pred_data: str | None = None):
    _setup()
    import numpy as np
    import torch

    import decoder as dc

    t0 = time.time()
    volume.reload()
    ids, _split, D = _load(data, ("tgt", "pred", "frames", "masks", "centres"), ("test",))
    if pred_data:  # D_pred and its forecasts from another extraction (e.g. mask token 0)
        ids2, _s2, D2 = _load(pred_data, ("pred",), ("test",))
        assert ids2 == ids, "the two extractions must hold the same test clips in the same order"
        D["pred"] = D2["pred"]
    loc, dt, dp = _models(data, pred_seed=pred_seed, pred_data=pred_data)
    N = len(ids)
    C = D["centres"].float()  # (N, 16, 2)
    X = D["frames"].permute(0, 1, 4, 2, 3).float() / 255.0  # (N, 16, 3, 64, 64)
    res: dict = {"n_clips": N, "ids": ids}
    arr: dict = {}

    # --- the ruler on real frames
    uv, peak = dc.locate(loc, X.flatten(0, 1))
    uv = uv.reshape(N, 16, 2)
    arr["loc_real_err"] = (uv - C).norm(dim=-1).cpu().numpy()
    arr["loc_real_peak"] = peak.reshape(N, 16).cpu().numpy()
    inner = ((C >= 8) & (C <= 56)).all(-1).flatten()
    xf, cf_ = X.flatten(0, 1)[inner], C.flatten(0, 1)[inner]
    base_uv, _ = dc.locate(loc, xf)
    rolls = {}
    for dr, dcol in ((0, 3), (0, -3), (3, 0), (-3, 0)):
        r_uv, _ = dc.locate(loc, torch.roll(xf, shifts=(dr, dcol), dims=(2, 3)))
        want = torch.tensor([dcol, dr], device=r_uv.device, dtype=torch.float32)
        rolls[f"{dr},{dcol}"] = float((r_uv - base_uv - want).norm(dim=1).mean())
    m_uv, _ = dc.locate(loc, xf.flip(3))
    mirror = float((m_uv[:, 0] - (64 - base_uv[:, 0])).abs().mean())
    b_uv, _ = dc.locate(loc, dc.gaussian_blur(xf, torch.full((len(xf),), 1.5, device=xf.device)))
    e = arr["loc_real_err"]
    res["locator"] = {
        "real_err_mean": float(e.mean()),
        "real_err_median": float(np.median(e)),
        "real_err_p90": float(np.percentile(e, 90)),
        "mutation_roll_err": rolls,
        "mutation_mirror_err": mirror,
        "mutation_blur_err": float((b_uv - cf_).norm(dim=1).mean()),
        "n_inner_frames": int(inner.sum()),
    }

    # --- decoders
    def score(rgb, mlog, cen, frames_idx, tag):
        P = dc.positions(loc, rgb, mlog)
        arr[f"{tag}_err"] = (P["loc"] - cen).norm(dim=-1).cpu().numpy()
        arr[f"{tag}_mask_err"] = (P["mask"] - cen).norm(dim=-1).cpu().numpy()
        arr[f"{tag}_loc_vs_mask"] = (P["loc"] - P["mask"]).norm(dim=-1).cpu().numpy()
        arr[f"{tag}_peak"] = P["peak"].cpu().numpy()
        arr[f"{tag}_area"] = P["area"].cpu().numpy()
        y = X[:, frames_idx]
        l1 = (rgb - y).abs().mean((2, 3, 4))
        mse = ((rgb - y) ** 2).mean((2, 3, 4))
        arr[f"{tag}_l1"] = l1.cpu().numpy()
        arr[f"{tag}_psnr"] = (10 * torch.log10(1 / mse.clamp_min(1e-10))).cpu().numpy()
        ee = arr[f"{tag}_err"]
        res[tag] = {
            "err_mean": float(ee.mean()),
            "err_median": float(np.median(ee)),
            "err_p90": float(np.percentile(ee, 90)),
            "mask_err_mean": float(arr[f"{tag}_mask_err"].mean()),
            "loc_vs_mask_mean": float(arr[f"{tag}_loc_vs_mask"].mean()),
            "l1": float(l1.mean()),
            "psnr": float(arr[f"{tag}_psnr"].mean()),
        }

    def dec(model, tok, tubs):
        out_r, out_m = [], []
        for i in range(0, len(tok), 25):
            r, m = dc.decode_tokens(model, tok[i : i + 25], tubs)
            out_r.append(r)
            out_m.append(m)
        return torch.cat(out_r), torch.cat(out_m)

    fut = list(range(8, 16))
    r_tgt, m_tgt = dec(dt, D["tgt"], list(range(8)))
    score(r_tgt, m_tgt, C, list(range(16)), "tgt_recon")
    r_pred, m_pred = dec(dp, D["pred"], [4, 5, 6, 7])
    score(r_pred, m_pred, C[:, fut], fut, "pred_forecast")
    r_tp, m_tp = dec(dt, D["pred"], [4, 5, 6, 7])
    score(r_tp, m_tp, C[:, fut], fut, "tgt_on_forecast")
    sh = torch.roll(torch.arange(N, device="cuda"), 1)
    r_sh, m_sh = dec(dt, D["tgt"][sh], list(range(8)))
    score(r_sh, m_sh, C, list(range(16)), "tgt_shuffled_floor")
    r_ps, m_ps = dec(dp, D["pred"][sh], [4, 5, 6, 7])
    score(r_ps, m_ps, C[:, fut], fut, "pred_shuffled_floor")

    rdir = Path(f"{N3}/{data}/results")
    rdir.mkdir(parents=True, exist_ok=True)
    sfx = f"p{pred_seed}" + (f"_{pred_data}" if pred_data else "")
    np.savez(rdir / f"validate_arrays_{sfx}.npz", ids=np.array(ids), **arr)
    np.savez(
        rdir / f"validate_strips_{sfx}.npz",
        ids=np.array(ids[:n_strip]),
        real=D["frames"][:n_strip].cpu().numpy(),
        tgt=_to8(r_tgt[:n_strip]),
        pred=_to8(r_pred[:n_strip]),
        tgt_on_forecast=_to8(r_tp[:n_strip]),
        centres=C[:n_strip].cpu().numpy(),
    )
    (rdir / f"validate_{sfx}.json").write_text(json.dumps(res, indent=1))
    volume.commit()
    _ledger("validate", t0, {"data": data})
    return {k: v for k, v in res.items() if k != "ids"}


# =====================================================================================================================
# Decode edits
# =====================================================================================================================


@app.function(timeout=TIMEOUT_MIN["decode_edits"] * 60, **KW)
def decode_edits(
    spec: str,
    data: str = "main",
    scales: list[float] = (1.0, 4.0, 16.0, 64.0),
    limit: int = 50,
    n_random: int = 5,
    batch: int = 16,
    n_strip: int = 6,
    out_name: str | None = None,
    spec_dir: str = f"{N1}/specs",
    pred_seed: int = 0,
    mask_index: int | None = None,
    pred_data: str | None = None,
):
    """Re-run the edits of `spec` (Ep 5 format: ids, block, tag, manifold/linear (n, 8, D), random (n, 20, D),
    probe_W, probe_b) on the first `limit` clips at each scale. Writes one JSON line per clip (resumable)."""
    _setup()
    import numpy as np
    import torch

    import decoder as dc
    import vjtools as vj

    t0 = time.time()
    volume.reload()
    S = dict(np.load(f"{spec_dir}/{spec}.npz", allow_pickle=True))
    block = int(S["block"])
    model, proc = vj.load_model(str(S["tag"]))
    loc, dt, dp = _models(data, pred_seed=pred_seed, pred_data=pred_data)
    W = torch.as_tensor(S["probe_W"], device="cuda").double()
    bias = torch.as_tensor(S["probe_b"], device="cuda").double()
    ids = [str(c) for c in S["ids"]][:limit]
    name = out_name or f"edits_{spec}"
    rdir = Path(f"{N3}/{data}/results")
    rdir.mkdir(parents=True, exist_ok=True)
    out_path = rdir / f"{name}.jsonl"
    done = {json.loads(x)["id"] for x in open(out_path)} if out_path.exists() else set()
    D = S["manifold"].shape[-1]
    strips: dict = {}

    def run_batch(ctx_pix, adds):
        res = []
        for i in range(0, len(adds), batch):
            chunk = adds[i : i + batch]
            pix = ctx_pix.expand(len(chunk), -1, -1, -1, -1)
            add = torch.stack([a if a is not None else torch.zeros(vj.N_CTX, D, device="cuda") for a in chunk])
            with vj.Hooks(model) as hk:
                hk.add = {block: add}
                res.append(vj.predict(model, pix, hk, mask_index=mask_index))
        return torch.cat(res)

    def add_on(mask, vec):
        a = torch.zeros(vj.N_CTX, D, device="cuda")
        a[mask] = torch.as_tensor(vec, dtype=torch.float32, device="cuda")
        return a

    def readouts(G):
        """G (B, 1024, D) forecasts -> positions under D_pred and D_tgt (each (B, 8, 2)), and D_pred frames."""
        Pp_l, Pt_l, R_l = [], [], []
        for i in range(0, len(G), 32):
            tok = G[i : i + 32].reshape(-1, 4, 256, G.shape[-1])
            rp, mp = dc.decode_tokens(dp, tok, [4, 5, 6, 7])
            rt, mt = dc.decode_tokens(dt, tok, [4, 5, 6, 7])
            Pp_l.append(dc.positions(loc, rp, mp))
            Pt_l.append(dc.positions(loc, rt, mt))
            R_l.append(rp)
        cat = lambda L: {k: torch.cat([x[k] for x in L]) for k in L[0]}  # noqa: E731
        return cat(Pp_l), cat(Pt_l), torch.cat(R_l)

    def r3(t):
        return np.round(t.detach().cpu().numpy().astype(float), 3).tolist()

    rng = np.random.default_rng(0)  # Ep 5's background-token draw, consumed in the same clip order
    with open(out_path, "a") as fh:
        for ci, cid in enumerate(ids):
            seed = int(cid[1:])
            rgb, _v, am = vj.load_clip(cid)
            obj = vj.object_tokens(am)
            ctx_obj = torch.as_tensor(obj[:4].reshape(-1), device="cuda")
            n_obj = int(ctx_obj.sum())
            bg_pool = np.flatnonzero(~obj[:4].reshape(-1))
            bg = torch.zeros(vj.N_CTX, dtype=torch.bool, device="cuda")
            bg[torch.as_tensor(rng.choice(bg_pool, n_obj, replace=False), device="cuda")] = True
            if cid in done:
                continue
            pix = vj.to_pixels(proc, rgb).cuda()
            t_real = vj.target_latents(model, pix)[0]
            cfs = []
            for k in range(8):
                crgb, _cv, cam = vj.load_clip(f"cf{seed:04d}_{k}")
                cobj = vj.object_tokens(cam)
                m = torch.as_tensor((vj.dilate(obj)[4:] | vj.dilate(cobj)[4:]).reshape(-1), device="cuda")
                cfs.append((m, vj.target_latents(model, vj.to_pixels(proc, crgb).cuda())[0], crgb))
            conds = [("base", None, 1.0, None), ("noop", None, 1.0, None)]
            for sc in scales:
                for k in range(8):
                    conds.append(("manifold", k, sc, add_on(ctx_obj, S["manifold"][ci, k] * sc)))
                    conds.append(("linear", k, sc, add_on(ctx_obj, S["linear"][ci, k] * sc)))
                    conds.append(("background", k, sc, add_on(bg, S["manifold"][ci, k] * sc)))
                for r in range(n_random):
                    conds.append(("random", r, sc, add_on(ctx_obj, S["random"][ci, r] * sc)))
            G = run_batch(pix[:, :8], [c[3] for c in conds])
            g0 = G[0]

            def probe(g, k):
                m = cfs[k][0]
                return W @ g[m].double().mean(0) + bias

            Pp, Pt, R = readouts(G)
            rec = {
                "id": cid,
                "seed": seed,
                "block": block,
                "spec": spec,
                "n_ctx_obj": n_obj,
                "noop_max": float((G[1] - g0).abs().max()),
                "noop_decoded_max": float((Pp["loc"][1] - Pp["loc"][0]).abs().max()),
                "rows": [],
            }
            for j, (cname, k, sc, _a) in enumerate(conds):
                if cname == "noop":
                    continue
                row = {
                    "cond": cname,
                    "k": k,
                    "scale": sc,
                    "pred_loc": r3(Pp["loc"][j]),
                    "pred_mask": r3(Pp["mask"][j]),
                    "tgt_loc": r3(Pt["loc"][j]),
                    "tgt_mask": r3(Pt["mask"][j]),
                    "peak": float(Pp["peak"][j].mean()),
                    "area": float(Pp["area"][j].mean()),
                }
                if cname != "base":
                    kk = k if cname != "random" else k % 8
                    row["kk"] = kk
                    row["read"], row["read0"] = r3(probe(G[j], kk)), r3(probe(g0, kk))
                rec["rows"].append(row)
            # known-answer swap: alpha * counterfactual encoder targets + (1 - alpha) * base forecast
            for k in range(8):
                t_cf = cfs[k][1]
                Gs = torch.stack([a * t_cf + (1 - a) * g0 for a in SWAP_ALPHAS])
                Sp, St, _ = readouts(Gs)
                for ai, a in enumerate(SWAP_ALPHAS):
                    rec["rows"].append(
                        {
                            "cond": "swap",
                            "k": k,
                            "kk": k,
                            "alpha": a,
                            "pred_loc": r3(Sp["loc"][ai]),
                            "pred_mask": r3(Sp["mask"][ai]),
                            "tgt_loc": r3(St["loc"][ai]),
                            "tgt_mask": r3(St["mask"][ai]),
                            "read": r3(probe(Gs[ai], k)),
                            "read0": r3(probe(g0, k)),
                            "peak": float(Sp["peak"][ai].mean()),
                            "area": float(Sp["area"][ai].mean()),
                        }
                    )
            # counterfactual reconstruction: both decoders on the real and the 8 counterfactual encoder targets
            Cp, Ct, _ = readouts(torch.stack([t_real] + [cfs[k][1] for k in range(8)]))
            rec["cf_recon"] = {"tgt_loc": r3(Ct["loc"]), "tgt_mask": r3(Ct["mask"]), "pred_loc": r3(Cp["loc"])}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if ci < n_strip:
                keep = {"real": _down(rgb)[8:]}
                for k in (0, 2):
                    keep[f"cf_{k}"] = _down(cfs[k][2])[8:]
                for j, (cname, k, sc, _a) in enumerate(conds):
                    if cname == "base" or (cname == "manifold" and k in (0, 2)) or (cname == "random" and k == 0):
                        keep[f"{cname}_{k}_x{sc:g}"] = _to8(R[j])
                strips[cid] = keep
            if ci % 5 == 0:
                volume.commit()
                print(f"{ci + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    if strips:
        flat = {f"{cid}|{k}": v for cid, d in strips.items() for k, v in d.items()}
        np.savez_compressed(rdir / f"{name}_strips.npz", **flat)
    volume.commit()
    _ledger("decode_edits", t0, {"spec": spec, "data": data, "clips": len(ids), "mask_index": mask_index})
    return {"seconds": time.time() - t0, "clips": len(ids)}


# =====================================================================================================================
# Decode G0's edits (vjepa-steer-gate): its spec, its condition table, its readout probes, mask token 0
# =====================================================================================================================

G0_LAYERS = [12, 16, 20, 24]  # residual after L blocks = output of encoder.layer[L - 1]
G0_SETS = ["obj", "frame"]
G0_ARMS = (
    [("dir", "spline", k) for k in range(5)]
    + [("dir", "shift", k) for k in range(5)]
    + [("dir", "linear", k) for k in range(5)]
    + [("spd", "spline", k) for k in range(4)]
    + [("spd", "shift", k) for k in range(4)]
    + [("spd", "linear", k) for k in range(4)]
)


def _g0_conditions(n_random: int):
    """G0's per-clip table (layer index, token set, var, arm, k), with n_random random directions per cell."""
    out = []
    for li in range(len(G0_LAYERS)):
        for s in G0_SETS:
            out += [(li, s, v, a, k) for v, a, k in G0_ARMS]
            if s == "obj":
                out += [(li, s, "dir", "background", k) for k in range(5)]
                out += [(li, s, "spd", "background", k) for k in range(4)]
            out += [(li, s, v, "random", r) for v in ("dir", "spd") for r in range(n_random)]
    return out


def _nbhd_mask(obj, radius: int = 3):
    """G0's primary future pooling: future tokens within `radius` of the object's token centroid in the last context
    tubelet that holds the object (copied from vjepa-steer-gate)."""
    import numpy as np

    t = max([t for t in range(4) if obj[t].any()], default=None)
    if t is None:
        r = c = 7.5
    else:
        rr, cc = np.divmod(np.flatnonzero(obj[t]), 16)
        r, c = rr.mean(), cc.mean()
    R, C = np.divmod(np.arange(256), 16)
    one = (np.abs(R - r) <= radius) & (np.abs(C - c) <= radius)
    return np.tile(one, 4)


def _pool3(F, nb, k: int = 8):
    """G0's pooling: (B, 1024, D) -> (B, 3, D): nbhd mean, sal (top-8 per tubelet), frame mean."""
    import torch

    B, _N, D = F.shape
    nbm = F[:, nb].mean(1)
    T = F.view(B, 4, 256, D)
    dev = (T - T.mean(2, keepdim=True)).norm(dim=-1)
    idx = dev.topk(k, dim=-1).indices
    sal = torch.gather(T, 2, idx[..., None].expand(-1, -1, -1, D)).mean(2).mean(1)
    return torch.stack([nbm, sal, F.mean(1)], 1)


@app.function(timeout=TIMEOUT_MIN["decode_edits"] * 60, **KW)
def decode_g0(
    spec: str = "spec_vitl",
    spec_dir: str = f"{VOL}/g0/specs",
    data: str = "main",
    pred_data: str = "main_m0",
    mask_index: int = 0,
    limit: int = 50,
    n_random: int = 5,
    batch: int = 32,
    n_strip: int = 6,
    out_name: str | None = None,
    strip_conds: list | None = None,
):
    """Re-run G0's edits on the first `limit` of its clips with mask token `mask_index`; per edit, G0's readouts, the
    real-future probe (probe 0, nbhd pooling) and the forecast probe (probe 4, sal pooling), and positions decoded
    by D_pred (trained on forecasts made with the same mask token) and D_tgt. One JSON line per clip (resumable)."""
    _setup()
    import numpy as np
    import torch

    import decoder as dc
    import vjtools as vj

    t0 = time.time()
    volume.reload()
    S = dict(np.load(f"{spec_dir}/{spec}.npz", allow_pickle=True))
    model, proc = vj.load_model(str(S["tag"]))
    loc, dt, dp = _models(data, pred_data=pred_data)
    W = torch.as_tensor(S["probe_W"][mask_index], dtype=torch.float32, device="cuda")  # (6 probes, 5 outputs, D)
    Bp = torch.as_tensor(S["probe_b"][mask_index], dtype=torch.float32, device="cuda")
    conds = _g0_conditions(n_random)
    arm_pos = {a: i for i, a in enumerate(G0_ARMS)}
    ids = [str(c) for c in S["ids"]][:limit]
    name = out_name or f"g0_{spec}_m{mask_index}"
    rdir = Path(f"{N3}/{data}/results")
    rdir.mkdir(parents=True, exist_ok=True)
    out_path = rdir / f"{name}.jsonl"
    done = {json.loads(x)["id"] for x in open(out_path)} if out_path.exists() else set()
    D = 1024
    strips: dict = {}
    keep_strip = {
        (1, "obj", "dir", "spline", 2),
        (1, "frame", "dir", "spline", 2),
        (3, "obj", "dir", "spline", 2),
        (1, "obj", "spd", "spline", 1),
        (1, "obj", "dir", "random", 0),
        (1, "obj", "dir", "linear", 2),
    }
    if strip_conds:  # e.g. [[3, "obj", "dir", "linear", 2], ...] (layer index into G0_LAYERS)
        keep_strip = {tuple(c) for c in strip_conds}

    def r3(t):
        return np.round(t.detach().cpu().numpy().astype(float), 3).tolist()

    with open(out_path, "a") as fh:
        for ci, cid in enumerate(ids):
            if cid in done:
                continue
            seed = int(cid[1:])
            rgb, _v, am = vj.load_clip(cid)
            obj = vj.object_tokens(am)
            nb = torch.as_tensor(_nbhd_mask(obj), device="cuda")
            pix = vj.to_pixels(proc, rgb).cuda()
            om = torch.as_tensor(obj[:4].reshape(-1), device="cuda")
            n_obj = int(om.sum())
            rng = np.random.default_rng(seed)  # G0's background draw
            bg_pool = np.flatnonzero(~obj[:4].reshape(-1))
            bg = torch.zeros(vj.N_CTX, dtype=torch.bool, device="cuda")
            bg[torch.as_tensor(rng.choice(bg_pool, min(n_obj, len(bg_pool)), replace=False), device="cuda")] = True
            sets = {"obj": om, "frame": torch.ones(vj.N_CTX, dtype=torch.bool, device="cuda")}
            deltas = torch.as_tensor(S["deltas"][ci], dtype=torch.float32, device="cuda")  # (4, 2, 27, D)
            rnorm = S["rnd_norm"][ci]

            def add_for(c):
                li, s, v, a, k = c
                add = torch.zeros(vj.N_CTX, D, device="cuda")
                si = G0_SETS.index(s)
                if a == "random":
                    vi = ("dir", "spd").index(v)
                    g = np.random.default_rng([seed, li, si, vi, k]).standard_normal(D)
                    add[sets[s]] = torch.as_tensor(
                        g / np.linalg.norm(g) * rnorm[li, si, vi], dtype=torch.float32, device="cuda"
                    )
                elif a == "background":
                    add[bg] = deltas[li, 0, arm_pos[(v, "spline", k)]]
                else:
                    add[sets[s]] = deltas[li, si, arm_pos[(v, a, k)]]
                return add

            def read(F):
                pooled = _pool3(F, nb)
                pp = torch.cat([pooled, pooled], 1)
                out = torch.einsum("bpd,pod->bpo", pp, W) + Bp
                return out[:, 0], out[:, 4]  # real-future probe, forecast probe: (B, 5) = cos, sin, vx, vy, speed

            g0 = vj.predict(model, pix[:, :8], mask_index=mask_index)
            Gs, idx_all = [g0], [None]
            for li, L in enumerate(G0_LAYERS):
                idx = [i for i, c in enumerate(conds) if c[0] == li]
                for b0 in range(0, len(idx), batch):
                    chunk = idx[b0 : b0 + batch]
                    add = torch.stack([add_for(conds[i]) for i in chunk])
                    with vj.Hooks(model) as hk:
                        hk.add = {L - 1: add}
                        Gs.append(
                            vj.predict(model, pix[:, :8].expand(len(chunk), -1, -1, -1, -1), hk, mask_index=mask_index)
                        )
                    idx_all += chunk
            G = torch.cat(Gs)
            r1, r2 = [], []
            Pp_l, Pt_l, R_l = [], [], []
            for i in range(0, len(G), 32):
                a, b = read(G[i : i + 32])
                r1.append(a)
                r2.append(b)
                tok = G[i : i + 32].reshape(-1, 4, 256, D)
                rp, mp = dc.decode_tokens(dp, tok, [4, 5, 6, 7])
                rt, mt = dc.decode_tokens(dt, tok, [4, 5, 6, 7])
                Pp_l.append(dc.positions(loc, rp, mp))
                Pt_l.append(dc.positions(loc, rt, mt))
                R_l.append(rp if ci < n_strip else rp[:0])
            r1, r2 = torch.cat(r1), torch.cat(r2)
            Pp = {k: torch.cat([x[k] for x in Pp_l]) for k in Pp_l[0]}
            Pt = {k: torch.cat([x[k] for x in Pt_l]) for k in Pt_l[0]}
            rec = {"id": cid, "seed": seed, "mask_index": mask_index, "n_obj": n_obj, "rows": []}
            for j, ci_ in enumerate(idx_all):
                c = ("base",) if ci_ is None else conds[ci_]
                rec["rows"].append(
                    {
                        "cond": list(c),
                        "r1": r3(r1[j]),
                        "r2": r3(r2[j]),
                        "pred_loc": r3(Pp["loc"][j]),
                        "pred_mask": r3(Pp["mask"][j]),
                        "tgt_loc": r3(Pt["loc"][j]),
                        "peak": float(Pp["peak"][j].mean()),
                        "area": float(Pp["area"][j].mean()),
                    }
                )
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if ci < n_strip:
                R = torch.cat(R_l)
                keep = {"real": _down(rgb)[8:], "base": _to8(R[0])}
                for j, ci_ in enumerate(idx_all):
                    if ci_ is not None and tuple(conds[ci_]) in keep_strip:
                        li, s, v, a, k = conds[ci_]
                        keep[f"L{G0_LAYERS[li]}_{s}_{v}_{a}_{k}"] = _to8(R[j])
                strips[cid] = keep
            if ci % 5 == 0:
                volume.commit()
                print(f"{ci + 1}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    if strips:
        flat = {f"{cid}|{k}": v for cid, d in strips.items() for k, v in d.items()}
        np.savez_compressed(rdir / f"{name}_strips.npz", **flat)
    volume.commit()
    _ledger("decode_edits", t0, {"spec": spec, "g0": True, "data": data, "clips": len(ids)})
    return {"seconds": time.time() - t0, "clips": len(ids), "n_cond": len(conds)}
