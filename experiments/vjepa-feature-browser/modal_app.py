"""The one paid stage of vjepa-feature-browser. COSTS MONEY: Modal profile albertlieyingadrian only.

App `vjepa-feature-browser`, volume `vjepa-physics` (Ep 5's; reads /n1/, writes /browser/).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/vjepa-feature-browser/modal_app.py
    python experiments/vjepa-feature-browser/launch.py smoke|main      # spawn(), call id saved to results/calls.jsonl

`export` (1 x L40S), for every clip the browser shows plus the clips of the temporal check:
  1. one 16-frame V-JEPA 2 ViT-L pass with hooks at blocks 6, 12, 16, 20, 23; every one of the 2,048 tokens goes
     through Ep 5's BSF-8 dictionary of that block; a feature's activation is the norm of its 8-dim code;
  2. predictor surprise: |prediction - layer-normed encoder output| per future token, from the 8-frame context;
  3. JPEG sprite sheets (4 x 4 frames of 192 px);
  4. removal vs matched random removals through the predictor, for every active feature (PREREG secondary 2).

Outputs under /vol/browser/<tag>/: acts_<set>.npz (uint8 activations with one scale per block x feature, shared by all
shown sets), ball_<set>.npz (activation averaged over the ball's tokens per tubelet, float32), sprites/<set>/<id>.jpg,
removal.npz, log.txt.

Cost cap: timeout 75 min x $1.95/h x 1 container x 1 try = $2.44 <= the $4 cap; no retries.
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path

import modal

APP, VOLUME = "vjepa-feature-browser", "vjepa-physics"
VOL = "/vol"
N1 = f"{VOL}/n1"
L40S_USD_PER_H = 1.95
TIMEOUT_MIN = 75
VJEPA_L = "facebook/vjepa2-vitl-fpc64-256"
BLOCKS = [6, 12, 16, 20, 23]
BSF_PIN = "bsf @ git+https://github.com/goodfire-ai/block-sparse-featurizer@219f121ea82d2b19200d1dac918396e6058d7eb9"
GRID, PATCH, N_CTX = 16, 16, 1024
SPRITE_PX = 192

app = modal.App(APP)
volume = modal.Volume.from_name(VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "numpy<2.4",
        "pillow",
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.22.2",
        "einops",
        "huggingface_hub",
        BSF_PIN,
    )
    .env({"HF_HOME": f"{VOL}/hf", "PYTHONUNBUFFERED": "1", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"})
)


# --- copied from experiments/vjepa-physics-features/modal_app.py (Ep 5), same behaviour --------------------------------


def load_model():
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(VJEPA_L)
    return AutoModel.from_pretrained(VJEPA_L, dtype=torch.float32).cuda().eval(), proc


def to_pixels(proc, rgb):
    return proc(list(rgb), return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values_videos"]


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
    import numpy as np

    m = tok_mask.reshape(-1, GRID, GRID)
    out = m.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            v = np.ones((GRID, GRID), bool)
            if dr == 1:
                v[0] = False
            if dr == -1:
                v[-1] = False
            if dc == 1:
                v[:, 0] = False
            if dc == -1:
                v[:, -1] = False
            out |= np.roll(np.roll(m, dr, 1), dc, 2) & v
    return out.reshape(tok_mask.shape)


def load_ep5_clip(cid: str):
    """(rgb, amodal mask) of an Ep 5 clip (motion and counterfactual: the object mask; permanence: the amodal mask)."""
    import numpy as np

    z = np.load(f"{N1}/clips/{cid}.npz")
    key = "mask" if "mask" in z else "amodal"
    return z["rgb"], np.unpackbits(z[key])[: 16 * 256 * 256].reshape(16, 256, 256).astype(bool)


class Hooks:
    """Forward hooks on every encoder block: capture outputs, and add a per-sample tensor at chosen blocks."""

    def __init__(self, model):
        self.layers = model.encoder.layer
        self.handles, self.captured, self.add = [], {}, {}

    def __enter__(self):
        def make(i):
            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if i in self.add:
                    h = h + self.add[i]
                self.captured[i] = h
                return (h, *out[1:]) if isinstance(out, tuple) else h

            return hook

        self.handles = [self.layers[i].register_forward_hook(make(i)) for i in range(len(self.layers))]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def predict(model, ctx_pixels, hooks=None, mask_index: int | None = None):
    """(B, 1024, D): the predictor's guess for tokens 1024-2047 from the 8-frame context (hooks act on that pass).

    Mask token: the checkpoint trains only predictor mask token 0; transformers' default (mask_index=None here) is index
    1, an all-zero token. The first run (tag "main") used the default; the rerun (tag "mask0") passes 0. The index is
    routed through the same way as in the steering-gate study (vjepa-steer-gate/modal_app.py, predict)."""
    import torch

    B = ctx_pixels.shape[0]
    P = model.predictor
    if mask_index is not None:
        P.embeddings.forward = functools.partial(type(P.embeddings).forward, P.embeddings, mask_index=mask_index)
    try:
        with torch.no_grad():
            context = model(ctx_pixels, skip_predictor=True).last_hidden_state
            ids_c = [torch.arange(N_CTX, device="cuda")[None].expand(B, -1)]
            ids_t = [torch.arange(N_CTX, 2 * N_CTX, device="cuda")[None].expand(B, -1)]
            return P(encoder_hidden_states=context, context_mask=ids_c, target_mask=ids_t).last_hidden_state
    finally:
        if mask_index is not None:
            del P.embeddings.forward


# --- new for the browser -----------------------------------------------------------------------------------------------


def load_dicts():
    """Ep 5's BSF-8 (seed 0) per block: (model on GPU, mean tensor, scale)."""
    import bsf
    import torch

    out = {}
    for b in BLOCKS:
        ck = torch.load(f"{N1}/results/w1_vitl_b{b}_bsf8_s0_model.pt", map_location="cuda", weights_only=False)
        m = bsf.VanillaBSF(d=1024, n_groups=256, group_size=8, l0=16).cuda()
        m.load_state_dict(ck["state"])
        mean = torch.as_tensor(ck["mean"], dtype=torch.float32, device="cuda")
        out[b] = (m.eval(), mean, float(ck["scale"]))
    return out


def sprite(rgb, path: Path):
    import numpy as np
    from PIL import Image

    tiles = [np.asarray(Image.fromarray(f).resize((SPRITE_PX, SPRITE_PX), Image.LANCZOS)) for f in rgb]
    rows = [np.concatenate(tiles[r * 4 : r * 4 + 4], 1) for r in range(4)]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).save(path, quality=80, optimize=True, progressive=True)


def ep5_sets(n_motion: int, n_perm: int, n_nfp: int) -> dict:
    """Clip ids, chosen from seeds and split rules only (never from activations)."""
    motion = [json.loads(line) for line in open(f"{N1}/meta/main_motion.jsonl")]
    perm = [json.loads(line) for line in open(f"{N1}/meta/main_perm.jsonl")]
    steer = json.load(open(f"{N1}/meta/main_steer_seeds.json"))
    return {
        "ep5": [r["id"] for r in motion if r["split"] == "test"][:n_motion]
        + [r["id"] for r in perm if r["split"] == "test"][:n_perm],
        "nfp_vz": [r["id"] for r in motion if r["split"] == "test" and r["bounce"]],
        "nfp_speed": [f"cf{s:04d}_{k}" for s in steer[:n_nfp] for k in (0, 1)],
        "removal": [f"m{s:04d}" for s in steer],
    }


def removal(model, proc, dicts, sets, out, say, n_removal, n_random, batch, max_features, mask_index):
    """Step 4: remove each active feature at its block from the 8-frame context pass, against matched random removals;
    writes out/removal.npz after every clip."""
    import numpy as np
    import torch

    active = {}
    for b in BLOCKS:
        tab = json.load(open(f"{N1}/results/w1_vitl_b{b}_bsf8_s0.json"))
        active[b] = [i for i, a in enumerate(tab["active"]) if a][:max_features]
    spec = np.load(f"{N1}/specs/spec_main_vitl_b23.npz", allow_pickle=True)
    W = torch.as_tensor(spec["probe_W"], dtype=torch.float32, device="cuda")  # Ep 5's readout: vx, vy, speed
    bias = torch.as_tensor(spec["probe_b"], dtype=torch.float32, device="cuda")
    rng = np.random.default_rng(0)
    rand_dirs = {
        b: torch.nn.functional.normalize(
            torch.as_tensor(rng.standard_normal((256, n_random, 1024)), dtype=torch.float32, device="cuda"), dim=-1
        )
        for b in BLOCKS
    }
    shape = lambda b, *e: (len(active[b]), 1 + n_random, n_removal, *e)  # noqa: E731
    rel = {b: np.full(shape(b), np.nan, np.float32) for b in BLOCKS}
    read = {b: np.full(shape(b, 3), np.nan, np.float32) for b in BLOCKS}
    norms = {b: np.zeros((len(active[b]), n_removal), np.float32) for b in BLOCKS}
    base_read = np.zeros((n_removal, 3), np.float32)
    for ci, cid in enumerate(sets["removal"][:n_removal]):
        rgb, mask = load_ep5_clip(cid)
        fut = torch.as_tensor(dilate(object_tokens(mask))[4:].reshape(-1), device="cuda")
        ctx = to_pixels(proc, rgb).cuda()[:, :8]
        with Hooks(model) as hk, torch.no_grad():
            g0 = predict(model, ctx, hk, mask_index)[0]
            Hc = {b: hk.captured[b][0].clone() for b in BLOCKS}  # (1024, D) context-pass block outputs
        base_read[ci] = (W @ g0[fut].mean(0) + bias).cpu().numpy()
        n0 = g0[fut].norm()
        for b in BLOCKS:
            m, mean, scale_b = dicts[b]
            with torch.no_grad():
                z = m.encode((Hc[b] - mean) * scale_b)  # (1024, 256, 8)
                atoms = m.W_dec.view(256, 8, -1)
                adds, keys = [], []
                for fi, f in enumerate(active[b]):
                    contrib = (z[:, f] @ atoms[f]) / scale_b  # (1024, D) in the block's raw space
                    rown = contrib.norm(dim=-1, keepdim=True)
                    norms[b][fi, ci] = float(rown.mean())
                    adds.append(-contrib)
                    keys.append((fi, 0))
                    for r in range(n_random):
                        adds.append(-rown * rand_dirs[b][f, r][None])
                        keys.append((fi, 1 + r))
            for i in range(0, len(adds), batch):
                chunk = torch.stack(adds[i : i + batch])
                with Hooks(model) as hk:
                    hk.add = {b: chunk}
                    g = predict(model, ctx.expand(len(chunk), -1, -1, -1, -1), hk, mask_index)
                d = ((g[:, fut] - g0[fut][None]).flatten(1).norm(dim=1) / n0).cpu().numpy()
                rd = (g[:, fut].mean(1) @ W.T + bias).cpu().numpy()
                for j, (fi, c) in enumerate(keys[i : i + batch]):
                    rel[b][fi, c, ci] = d[j]
                    read[b][fi, c, ci] = rd[j]
        say("removal clip", ci + 1, "/", n_removal)
        np.savez(
            out / "removal.npz",
            blocks=np.array(BLOCKS),
            ids=np.array(sets["removal"][:n_removal]),
            n_done=ci + 1,
            base_read=base_read,
            **{f"active_b{b}": np.array(active[b]) for b in BLOCKS},
            **{f"rel_b{b}": rel[b] for b in BLOCKS},
            **{f"read_b{b}": read[b] for b in BLOCKS},
            **{f"norm_b{b}": norms[b] for b in BLOCKS},
        )
        volume.commit()


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, timeout=TIMEOUT_MIN * 60, volumes={VOL: volume})
def export(
    tag: str = "main",
    n_motion: int = 240,
    n_perm: int = 60,
    n_nfp: int = 100,
    n_extra: int | None = None,
    n_removal: int = 16,
    n_random: int = 5,
    max_features: int | None = None,
    batch: int = 24,
):
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    out = Path(f"{VOL}/browser/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        msg = f"[{time.time() - t0:7.0f}s] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    model, proc = load_model()
    dicts = load_dicts()
    sets = ep5_sets(n_motion, n_perm, n_nfp)
    if n_extra is not None:
        sets = {k: v[:n_extra] for k, v in sets.items()}
    extra = {}
    for name in ("ep6", "ep9"):
        z = np.load(f"{VOL}/browser/extra/{name}.npz")
        k = len(z["ids"]) if n_extra is None else n_extra
        extra[name] = ([str(i) for i in z["ids"][:k]], z["video"][:k])
    say("sets", {k: len(v) for k, v in sets.items()}, {k: len(v[0]) for k, v in extra.items()})

    def feats(H):
        """(L, 2048, D) block outputs -> (L, 2048, 256) feature norms."""
        acts = []
        for li, b in enumerate(BLOCKS):
            m, mean, scale = dicts[b]
            with torch.no_grad():
                acts.append(m.encode((H[li] - mean) * scale).norm(dim=-1))
        return torch.stack(acts)

    def run_clip(rgb):
        pix = to_pixels(proc, rgb).cuda()
        with Hooks(model) as hk, torch.no_grad():
            last = model(pix, skip_predictor=True).last_hidden_state[0]
            H = torch.stack([hk.captured[b][0] for b in BLOCKS])
        tgt = torch.nn.functional.layer_norm(last[N_CTX:], (last.shape[-1],))
        pred = predict(model, pix[:, :8])[0]
        return feats(H), (pred - tgt).abs().mean(-1)

    # 1-3: activations, surprise, sprites -------------------------------------------------------------------------------
    shown = ("ep5", "ep6", "ep9")
    dense = {}
    for set_name in ("ep5", "ep6", "ep9", "nfp_speed", "nfp_vz"):
        if set_name in extra:
            ids, video = extra[set_name]
            clips = ((cid, video[i], None) for i, cid in enumerate(ids))
        else:
            ids = sets[set_name]
            clips = ((cid, *load_ep5_clip(cid)) for cid in ids)
        A, S, B = [], [], []
        for i, (cid, rgb, mask) in enumerate(clips):
            acts, surprise = run_clip(rgb)
            if set_name in shown:
                A.append(acts.half().cpu().numpy())
                S.append(surprise.half().cpu().numpy())
                sprite(rgb, out / "sprites" / set_name / f"{cid}.jpg")
            if mask is not None:
                obj = torch.as_tensor(object_tokens(mask), device="cuda")  # (8, 256)
                a = acts.view(len(BLOCKS), 8, 256, 256)
                B.append(torch.stack([a[:, t][:, obj[t]].mean(1) for t in range(8)], 1).float().cpu().numpy())
            if i % 25 == 0:
                say(set_name, i, "/", len(ids))
        if A:
            dense[set_name] = (ids, np.stack(A), np.stack(S))
        if B:
            np.savez(out / f"ball_{set_name}.npz", ids=np.array(ids), ball=np.stack(B), blocks=np.array(BLOCKS))
    # one scale per (block, feature) over every shown clip, so the sets share one axis
    scale = np.max([d[1].max(axis=(0, 2)) for d in dense.values()], axis=0).astype(np.float32)  # (L, 256)
    safe = np.where(scale > 0, scale, 1.0)
    for set_name, (ids, A, S) in dense.items():
        q = np.clip(np.rint(A.astype(np.float32) / safe[None, :, None, :] * 255), 0, 255).astype(np.uint8)
        np.savez_compressed(
            out / f"acts_{set_name}.npz", ids=np.array(ids), acts=q, scale=scale, surprise=S, blocks=np.array(BLOCKS)
        )
        say("saved acts", set_name, q.shape)
    volume.commit()
    del dense

    removal(model, proc, dicts, sets, out, say, n_removal, n_random, batch, max_features, None)
    secs = time.time() - t0
    say("done", f"{secs:.0f}s", f"~${secs / 3600 * L40S_USD_PER_H:.2f} GPU")
    with open(f"{VOL}/browser/ledger.jsonl", "a") as fh:
        fh.write(
            json.dumps({"tag": tag, "seconds": round(secs), "usd_gpu_est": round(secs / 3600 * L40S_USD_PER_H, 3)})
        )
        fh.write("\n")
    volume.commit()
    return {"seconds": secs}


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, timeout=TIMEOUT_MIN * 60, volumes={VOL: volume})
def rerun_mask(
    tag: str = "mask0",
    mask_index: int = 0,
    n_removal: int = 16,
    n_random: int = 5,
    max_features: int | None = None,
    n_extra: int | None = None,
    batch: int = 24,
):
    """Predictor-side outputs again with an explicit mask token: the surprise lane for the shown sets (ep5, ep6, ep9)
    and the removal step. Encoder activations do not depend on the mask token and are not recomputed."""
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    out = Path(f"{VOL}/browser/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "a")

    def say(*a):
        msg = f"[{time.time() - t0:7.0f}s] " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    model, proc = load_model()
    norms = model.predictor.embeddings.mask_tokens.flatten(1).norm(dim=1).tolist()
    say("mask_index", mask_index, "mask token norms", [round(x, 3) for x in norms])
    dicts = load_dicts()
    sets = ep5_sets(240, 60, 100)
    surprise = {}
    for name in ("ep5", "ep6", "ep9"):
        if name == "ep5":
            ids = sets["ep5"][:n_extra]
            clips = ((cid, load_ep5_clip(cid)[0]) for cid in ids)
        else:
            z = np.load(f"{VOL}/browser/extra/{name}.npz")
            k = len(z["ids"]) if n_extra is None else n_extra
            ids = [str(i) for i in z["ids"][:k]]
            clips = ((cid, z["video"][i]) for i, cid in enumerate(ids))
        S = []
        for _cid, rgb in clips:
            pix = to_pixels(proc, rgb).cuda()
            with torch.no_grad():
                last = model(pix, skip_predictor=True).last_hidden_state[0]
            tgt = torch.nn.functional.layer_norm(last[N_CTX:], (last.shape[-1],))
            pred = predict(model, pix[:, :8], None, mask_index)[0]
            S.append((pred - tgt).abs().mean(-1).half().cpu().numpy())
        surprise[name] = (ids, np.stack(S))
        say("surprise", name, len(ids))
    np.savez(
        out / "surprise.npz",
        **{f"ids_{k}": np.array(v[0]) for k, v in surprise.items()},
        **{f"s_{k}": v[1] for k, v in surprise.items()},
        mask_index=mask_index,
    )
    volume.commit()
    if n_extra is not None:
        sets = {k: v[:n_extra] for k, v in sets.items()}
    removal(model, proc, dicts, sets, out, say, n_removal, n_random, batch, max_features, mask_index)
    secs = time.time() - t0
    say("done", f"{secs:.0f}s", f"~${secs / 3600 * L40S_USD_PER_H:.2f} GPU")
    with open(f"{VOL}/browser/ledger.jsonl", "a") as fh:
        fh.write(
            json.dumps({"tag": tag, "seconds": round(secs), "usd_gpu_est": round(secs / 3600 * L40S_USD_PER_H, 3)})
        )
        fh.write("\n")
    volume.commit()
    return {"seconds": secs}
