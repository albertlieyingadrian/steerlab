"""Everything that runs remotely for vjepa-steer-gate (gate G0). COSTS MONEY: Modal profile albertlieyingadrian only.

App `vjepa-steer-gate`; it reads Episode 5's clips from the volume `vjepa-physics` (/vol/n1/clips, written by
experiments/vjepa-physics-features) and writes only under /vol/g0/. Deployed once, then driven by run.py with spawn()
(GPU lessons A4, A5).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/vjepa-steer-gate/modal_app.py

Functions
  smoke    1 x L40S: timed equivalence checks (manual passes vs transformers) and seconds per edited forecast.
  encode   1 x L40S: per clip, pooled context vectors at layers 12/16/20/24 (object tokens and all tokens), pooled real
           future tokens, and the pooled predictor forecast with mask token 0 and 1. Resumable by shard.
  steer    1 x L40S: every edit of PREREG.md through the rest of the encoder and the predictor; readouts by the probes
           in the spec (analysis.py builds it); probe-free recovery against Episode 5's rendered counterfactuals.
  parity   CPU: S3, our layer-24 object-mean context vector against Episode 5's stored block-23 vector.

Layer L = the residual stream after L blocks = the output of encoder.layer[L - 1] (PREREG "Layer").
Mask token: the checkpoint trains only predictor mask token 0; transformers' default is index 1 (an all-zero token).
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path

import modal

APP = "vjepa-steer-gate"
VOL = "/vol"
CLIPS = f"{VOL}/n1/clips"
OUT = f"{VOL}/g0"
L40S_USD_PER_H = 1.95
ENCODE_TIMEOUT_MIN, STEER_TIMEOUT_MIN = 40, 30
VJEPA_L = "facebook/vjepa2-vitl-fpc64-256"
LAYERS = [12, 16, 20, 24]
GRID, PATCH, N_CTX = 16, 16, 1024
NBHD = 3  # future pooling radius in tokens (Chebyshev)
SAL_K = 8  # the paper's "sal" pooling: top-8 tokens per tubelet
DIR_ROT = [-90.0, -45.0, 45.0, 90.0, 180.0]
SPD_T = [("rel", -0.30), ("rel", +0.30), ("abs", 0.475), ("abs", 1.525)]
# Non-random arms, in the order of the spec's delta array (per layer and token set).
ARMS = (
    [("dir", "spline", k) for k in range(5)]
    + [("dir", "shift", k) for k in range(5)]
    + [("dir", "linear", k) for k in range(5)]
    + [("spd", "spline", k) for k in range(4)]
    + [("spd", "shift", k) for k in range(4)]
    + [("spd", "linear", k) for k in range(4)]
)
# Episode 5's counterfactual renders cf<seed>_<k>: k 0 = +0.30 m/s, 1 = -0.30 m/s, 2 = +45 deg, 3 = -45 deg.
CF_OF = {("dir", 2): 2, ("dir", 1): 3, ("spd", 1): 0, ("spd", 0): 1}
SETS = ["obj", "frame"]

app = modal.App(APP)
volume = modal.Volume.from_name("vjepa-physics")
ENV = {"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"}
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.1", "torchvision==0.24.1", "transformers==5.22.2", "numpy<2.4", "huggingface_hub", "einops"
    )
    .env(ENV)
)
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy<2.4").env(ENV)
KW = {"volumes": {VOL: volume}}


def conditions(n_random: int):
    """The per-clip condition table, identical for every clip: (layer index, token set, var, arm, k)."""
    out = []
    for li in range(len(LAYERS)):
        out.append((li, "frame", "none", "noop", 0))
        for s in SETS:
            out += [(li, s, v, a, k) for v, a, k in ARMS]
            if s == "obj":
                out += [(li, s, "dir", "background", k) for k in range(5)]
                out += [(li, s, "spd", "background", k) for k in range(4)]
            out += [(li, s, v, "random", r) for v in ("dir", "spd") for r in range(n_random)]
    return out


def _ledger(name: str, t0: float, extra: dict | None = None):
    rec = {
        "fn": name,
        "seconds": round(time.time() - t0, 1),
        "gpu": "L40S",
        "usd_est": round((time.time() - t0) / 3600 * L40S_USD_PER_H, 4),
        **(extra or {}),
    }
    Path(OUT).mkdir(parents=True, exist_ok=True)
    with open(f"{OUT}/ledger_{name}_{int(t0)}.json", "w") as fh:  # one file per call: no overwrites (Ep 5 lesson)
        json.dump(rec, fh)
    volume.commit()


# --- helpers (token rules copied from experiments/vjepa-physics-features/modal_app.py) ------------------------------


def load_model(tag: str):
    import torch
    from transformers import AutoConfig, AutoModel, AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(VJEPA_L)
    if tag.endswith("random"):
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(VJEPA_L), dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(VJEPA_L, dtype=torch.float32)
    return model.cuda().eval(), proc


def load_clip(cid: str):
    import numpy as np

    z = np.load(f"{CLIPS}/{cid}.npz")
    m = np.unpackbits(z["mask"])[: 16 * 256 * 256].reshape(16, 256, 256).astype(bool)
    return z["rgb"], m


def token_cover(mask16):
    import numpy as np

    c = mask16.reshape(16, GRID, PATCH, GRID, PATCH).mean(axis=(2, 4)).reshape(8, 2, GRID * GRID)
    return c.min(axis=1).astype(np.float32)


def object_tokens(mask16, min_cover=0.5):
    cover = token_cover(mask16)
    obj = cover >= min_cover
    for t in range(8):
        if not obj[t].any() and cover[t].max() > 0:
            obj[t, cover[t].argmax()] = True
    return obj


def dilate(tok_mask):
    m = tok_mask.reshape(-1, GRID, GRID)
    out = m.copy()
    H = GRID
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            src_r = slice(max(0, -dr), H - max(0, dr))
            dst_r = slice(max(0, dr), H - max(0, -dr))
            src_c = slice(max(0, -dc), H - max(0, dc))
            dst_c = slice(max(0, dc), H - max(0, -dc))
            out[:, dst_r, dst_c] |= m[:, src_r, src_c]
    return out.reshape(tok_mask.shape)


def nbhd_mask(obj):
    """(1024,) bool over the 4 future tubelets: tokens within NBHD of the object's token centroid in context tubelet 3
    (falls back to the latest context tubelet with an object token). Uses the clip's own context only."""
    import numpy as np

    t = max([t for t in range(4) if obj[t].any()], default=None)
    if t is None:
        r = c = 7.5
    else:
        rr, cc = np.divmod(np.flatnonzero(obj[t]), GRID)
        r, c = rr.mean(), cc.mean()
    R, C = np.divmod(np.arange(256), GRID)
    one = (np.abs(R - r) <= NBHD) & (np.abs(C - c) <= NBHD)
    return np.tile(one, 4)


def to_pixels(proc, rgb):
    return proc(list(rgb), return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values_videos"]


def predict(model, ctx_final, mask_index: int):
    """Predictor forecast of tokens 1024-2047 from post-LN context tokens (B, 1024, D), with an explicit mask token.
    transformers 5.22.2 calls the predictor embeddings with mask_index=1 by default; this routes the index through."""
    import torch

    P = model.predictor
    B = ctx_final.shape[0]
    cm = [torch.arange(N_CTX, device=ctx_final.device)[None].expand(B, -1)]
    tm = [torch.arange(N_CTX, 2 * N_CTX, device=ctx_final.device)[None].expand(B, -1)]
    P.embeddings.forward = functools.partial(type(P.embeddings).forward, P.embeddings, mask_index=mask_index)
    try:
        with torch.no_grad():
            return P(encoder_hidden_states=ctx_final, context_mask=cm, target_mask=tm).last_hidden_state
    finally:
        del P.embeddings.forward


def context_states(model, ctx_pix):
    """8-frame context pass: {L: (B, 1024, D) residual after L blocks} and the post-LN output."""
    import torch

    enc = model.encoder
    states = {}
    with torch.no_grad():
        h = enc.embeddings(ctx_pix)
        for i, layer in enumerate(enc.layer):
            h = layer(h, None)[0]
            if i + 1 in LAYERS:
                states[i + 1] = h
        return states, enc.layernorm(h)


def suffix(model, h, L: int):
    """Finish the encoder from the residual after L blocks, then the final LayerNorm."""
    import torch

    enc = model.encoder
    with torch.no_grad():
        for layer in enc.layer[L:]:
            h = layer(h, None)[0]
        return enc.layernorm(h)


def pool3(F, nb):
    """Forecast or real future tokens (B, 1024, D) -> (B, 3, D): nbhd mean, sal (top-8 per tubelet), frame mean."""
    import torch

    B, N, D = F.shape
    nbm = F[:, nb].mean(1)
    T = F.view(B, 4, 256, D)
    dev = (T - T.mean(2, keepdim=True)).norm(dim=-1)
    idx = dev.topk(SAL_K, dim=-1).indices
    sal = torch.gather(T, 2, idx[..., None].expand(-1, -1, -1, D)).mean(2).mean(1)
    return torch.stack([nbm, sal, F.mean(1)], 1)


# --- encode -------------------------------------------------------------------------------------------------------


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=32768, timeout=ENCODE_TIMEOUT_MIN * 60, **KW)
def encode(tag: str, ids: list[str], out_name: str, shard_size: int = 100, batch: int = 8):
    """Per clip: ctx (4 layers, 2 sets, D) pooled context vectors; real (3, D) pooled real future (nbhd, sal, frame);
    fc (2 masks, 3, D) pooled forecasts; mse (2,) forecast-to-real-future MSE per mask; n_obj context object tokens."""
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    out_dir = Path(f"{OUT}/acts/{out_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_model(tag)
    shards = [ids[i : i + shard_size] for i in range(0, len(ids), shard_size)]
    for si, shard in enumerate(shards):
        path = out_dir / f"shard_{si:03d}.npz"
        if path.exists():
            continue
        acc = {k: [] for k in ("ctx", "real", "fc", "mse", "n_obj")}
        for b0 in range(0, len(shard), batch):
            cids = shard[b0 : b0 + batch]
            clips = [load_clip(c) for c in cids]
            objs = [object_tokens(m) for _, m in clips]
            pix = torch.cat([to_pixels(proc, rgb) for rgb, _ in clips]).cuda()
            with torch.no_grad():
                real = model(pix, skip_predictor=True).last_hidden_state[:, N_CTX:]
                real = torch.nn.functional.layer_norm(real, (real.shape[-1],))
            states, ctx_final = context_states(model, pix[:, :8])
            fcs = [predict(model, ctx_final, mi) for mi in (0, 1)]
            for j in range(len(cids)):
                om = torch.as_tensor(objs[j][:4].reshape(-1), device="cuda")
                nb = torch.as_tensor(nbhd_mask(objs[j]), device="cuda")
                ctx = torch.stack([torch.stack([states[L][j][om].mean(0), states[L][j].mean(0)]) for L in LAYERS])
                acc["ctx"].append(ctx.cpu().numpy())
                acc["real"].append(pool3(real[j : j + 1], nb)[0].cpu().numpy())
                acc["fc"].append(torch.stack([pool3(f[j : j + 1], nb)[0] for f in fcs]).cpu().numpy())
                acc["mse"].append(np.array([float(((f[j] - real[j]) ** 2).mean()) for f in fcs]))
                acc["n_obj"].append(int(om.sum()))
        np.savez(path, ids=np.array(shard), layers=np.array(LAYERS), **{k: np.stack(v) for k, v in acc.items()})
        volume.commit()
        print(f"{out_name} shard {si + 1}/{len(shards)} {time.time() - t0:.0f}s", flush=True)
    _ledger("encode", t0, {"tag": tag, "out": out_name, "clips": len(ids)})
    return {"clips": len(ids), "seconds": round(time.time() - t0, 1)}


# --- steer --------------------------------------------------------------------------------------------------------


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=49152, timeout=STEER_TIMEOUT_MIN * 60, **KW)
def steer(
    spec_name: str,
    out_name: str,
    n_random: int = 20,
    batch: int = 32,
    limit: int | None = None,
    part: int = 0,
    n_parts: int = 1,
):
    """Run every condition of conditions(n_random) on each spec clip; one .npz per clip (resumable).

    Per clip: reads (n_cond, 2 masks, 6 probes, 5 outputs); rec (n_cond,) probe-free recovery (mask 0; NaN where no
    counterfactual); base (2, 2, 6, 5) the unedited readouts from the full context pass [0] and from a rerun inside a
    later batch [1]; noop_maxdiff (4,) max |forecast(zero edit through the layer-L suffix) - forecast(full pass)|."""
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    S = dict(np.load(f"{OUT}/specs/{spec_name}.npz", allow_pickle=True))
    model, proc = load_model(str(S["tag"]))
    D = 1024
    W = torch.as_tensor(S["probe_W"], dtype=torch.float32, device="cuda")  # (2 masks, 6 probes, 5 outputs, D)
    Bp = torch.as_tensor(S["probe_b"], dtype=torch.float32, device="cuda")  # (2, 6, 5)
    conds = conditions(n_random)
    all_ids = [str(c) for c in S["ids"]][: limit or None]
    ids = all_ids[part::n_parts]
    out_dir = Path(f"{OUT}/results/{out_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_pos = {a: i for i, a in enumerate(ARMS)}

    def read(F, nb, mi):  # (B, 1024, D) -> (B, 6, 5); probes 0-2 real-trained, 3-5 forecast-trained (mask mi)
        pooled = pool3(F, nb)
        pp = torch.cat([pooled, pooled], 1)
        return torch.einsum("bpd,pod->bpo", pp, W[mi]) + Bp[mi]

    for cid in ids:
        ci = all_ids.index(cid)
        path = out_dir / f"{cid}.npz"
        if path.exists():
            continue
        seed = int(cid[1:])
        rgb, mask = load_clip(cid)
        obj = object_tokens(mask)
        nb = torch.as_tensor(nbhd_mask(obj), device="cuda")
        pix = to_pixels(proc, rgb).cuda()
        states, ctx_final = context_states(model, pix[:, :8])
        with torch.no_grad():
            real = model(pix, skip_predictor=True).last_hidden_state[:, N_CTX:]
            real = torch.nn.functional.layer_norm(real, (real.shape[-1],))[0]
        base_fc = [predict(model, ctx_final, mi)[0] for mi in (0, 1)]
        cf = {}  # Episode 5's counterfactual real futures (token level) for the probe-free recovery
        for k in range(4):
            crgb, cmask = load_clip(f"cf{seed:04d}_{k}")
            with torch.no_grad():
                h = model(to_pixels(proc, crgb).cuda(), skip_predictor=True).last_hidden_state[:, N_CTX:]
                h = torch.nn.functional.layer_norm(h, (h.shape[-1],))[0]
            u = torch.as_tensor((dilate(obj)[4:] | dilate(object_tokens(cmask))[4:]).reshape(-1), device="cuda")
            cf[k] = (h - real, u)
        om = torch.as_tensor(obj[:4].reshape(-1), device="cuda")
        n_obj = int(om.sum())
        rng = np.random.default_rng(seed)
        bg_pool = np.flatnonzero(~obj[:4].reshape(-1))
        bg = torch.zeros(N_CTX, dtype=torch.bool, device="cuda")
        bg[torch.as_tensor(rng.choice(bg_pool, min(n_obj, len(bg_pool)), replace=False), device="cuda")] = True
        token_sets = {"obj": om, "frame": torch.ones(N_CTX, dtype=torch.bool, device="cuda")}
        deltas = torch.as_tensor(S["deltas"][ci], dtype=torch.float32, device="cuda")  # (4, 2, A, D)
        rnorm = S["rnd_norm"][ci]  # (4, 2, 2)

        def add_for(c):
            li, s, v, a, k = c
            add = torch.zeros(N_CTX, D, device="cuda")
            if a == "noop":
                return add
            si = SETS.index(s)
            if a == "random":
                vi = ("dir", "spd").index(v)
                g = np.random.default_rng([seed, li, si, vi, k]).standard_normal(D)
                add[token_sets[s]] = torch.as_tensor(
                    g / np.linalg.norm(g) * rnorm[li, si, vi], dtype=torch.float32, device="cuda"
                )
            elif a == "background":
                add[bg] = deltas[li, 0, arm_pos[(v, "spline", k)]]
            else:
                add[token_sets[s]] = deltas[li, si, arm_pos[(v, a, k)]]
            return add

        reads = np.zeros((len(conds), 2, 6, 5), np.float32)
        rec = np.full(len(conds), np.nan, np.float32)
        noop_md = np.zeros(len(LAYERS), np.float32)
        rerun = None
        for li, L in enumerate(LAYERS):
            idx = [i for i, c in enumerate(conds) if c[0] == li]
            for b0 in range(0, len(idx), batch):
                chunk = idx[b0 : b0 + batch]
                add = torch.stack([add_for(conds[i]) for i in chunk])
                fin = suffix(model, states[L].expand(len(chunk), -1, -1) + add, L)
                if rerun is None and li == len(LAYERS) - 1 and b0 > 0:  # do-nothing rerun inside a later batch
                    fin_rr = torch.cat([fin, ctx_final])
                    rerun = [predict(model, fin_rr, mi)[-1] for mi in (0, 1)]
                for mi in (0, 1):
                    F = predict(model, fin, mi)
                    reads[chunk, mi] = read(F, nb, mi).cpu().numpy()
                    for q, i in enumerate(chunk):
                        c = conds[i]
                        if c[3] == "noop":
                            noop_md[li] = max(noop_md[li], float((F[q] - base_fc[mi]).abs().max()))
                        if mi == 0 and c[3] in ("spline", "shift", "linear") and (c[2], c[4]) in CF_OF:
                            dchg, u = cf[CF_OF[(c[2], c[4])]]
                            de = (F[q] - base_fc[0])[u]
                            rec[i] = float((de * dchg[u]).sum() / (dchg[u] ** 2).sum().clamp_min(1e-12))
        base = np.zeros((2, 2, 6, 5), np.float32)
        for mi in (0, 1):
            base[0, mi] = read(base_fc[mi][None], nb, mi).cpu().numpy()[0]
            base[1, mi] = read(rerun[mi][None], nb, mi).cpu().numpy()[0]
        rr_md = [float((rerun[mi] - base_fc[mi]).abs().max()) for mi in (0, 1)]
        np.savez(
            path, reads=reads, rec=rec, base=base, noop_maxdiff=noop_md, rerun_maxdiff=np.array(rr_md), n_obj=n_obj
        )
        if ci % 5 == 0:
            volume.commit()
            print(f"{out_name} part {part} clip {ci} {time.time() - t0:.0f}s", flush=True)
    volume.commit()
    _ledger("steer", t0, {"spec": spec_name, "out": out_name, "clips": len(ids), "part": part})
    return {"clips": len(ids), "seconds": round(time.time() - t0, 1), "n_cond": len(conds)}


# --- checks -------------------------------------------------------------------------------------------------------


@app.function(image=gpu_image, gpu="L40S", timeout=900, **KW)
def smoke():
    """Timed: predict(mask_index=1) equals transformers' default predictor; the manual context pass equals
    transformers'; suffix(zero edit) equals the full pass; mask token norms; seconds per edited forecast at batch 32."""
    import torch

    t0 = time.time()
    model, proc = load_model("vitl")
    t_load = time.time() - t0
    rgb, _mask = load_clip("m0005")
    pix = to_pixels(proc, rgb).cuda()
    states, ctx_final = context_states(model, pix[:, :8])
    with torch.no_grad():
        ctx_hf = model(pix[:, :8], skip_predictor=True).last_hidden_state
        cm = [torch.arange(N_CTX, device="cuda")[None]]
        tm = [torch.arange(N_CTX, 2 * N_CTX, device="cuda")[None]]
        hf = model.predictor(encoder_hidden_states=ctx_hf, context_mask=cm, target_mask=tm).last_hidden_state
    out = {
        "load_s": round(t_load, 1),
        "mask_token_norms": model.predictor.embeddings.mask_tokens.flatten(1).norm(dim=1).tolist(),
        "ctx_manual_vs_hf_maxdiff": float((ctx_final - ctx_hf).abs().max()),
        "pred_idx1_vs_hf_maxdiff": float((predict(model, ctx_final, 1) - hf).abs().max()),
        "pred_idx0_vs_hf_maxdiff": float((predict(model, ctx_final, 0) - hf).abs().max()),
    }
    for L in LAYERS:
        out[f"suffix_zero_L{L}_maxdiff"] = float((suffix(model, states[L], L) - ctx_final).abs().max())
    ones = torch.ones(N_CTX, dtype=torch.bool, device="cuda")
    for L in (12, 24):
        h = states[L].expand(32, -1, -1).clone()
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(2):
            fin = suffix(model, h, L)
            for mi in (0, 1):
                pool3(predict(model, fin, mi), ones)
        torch.cuda.synchronize()
        out[f"s_per_edit_L{L}"] = (time.time() - t1) / 64
    torch.cuda.synchronize()
    t1 = time.time()
    pix8 = pix.expand(8, -1, -1, -1, -1)
    with torch.no_grad():
        model(pix8, skip_predictor=True)
    st, cf = context_states(model, pix8[:, :8])
    predict(model, cf, 0)
    predict(model, cf, 1)
    torch.cuda.synchronize()
    out["s_per_encoded_clip"] = (time.time() - t1) / 8
    _ledger("smoke", t0, {})
    out["total_s"] = round(time.time() - t0, 1)
    return out


@app.function(image=cpu_image, timeout=600, **KW)
def parity(out_name: str = "vitl"):
    """S3: our layer-24 object-mean context vector vs Episode 5's stored block-23 ctx_mean (fp16) for shared clips."""
    import numpy as np

    volume.reload()
    ep5 = {}
    for f in sorted(Path(f"{VOL}/n1/acts/vitl").glob("summary_*.npz")):
        z = np.load(f)
        bi = list(z["blocks"]).index(23)
        for i, c in enumerate(z["ids"]):
            ep5[str(c)] = z["ctx_mean"][i, bi].astype(np.float32)
    rel = []
    for f in sorted(Path(f"{OUT}/acts/{out_name}").glob("shard_*.npz")):
        z = np.load(f)
        for i, c in enumerate(z["ids"]):
            if str(c) in ep5:
                a, b = z["ctx"][i, LAYERS.index(24), 0], ep5[str(c)]
                rel.append(float(np.linalg.norm(a - b) / np.linalg.norm(b)))
    rel = np.array(rel)
    return {"n": len(rel), "rel_mean": float(rel.mean()), "rel_max": float(rel.max()), "pass": bool(rel.max() < 0.01)}
