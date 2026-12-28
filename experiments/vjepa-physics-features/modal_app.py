"""Everything that runs remotely for vjepa-physics-features (N1). COSTS MONEY: Modal profile albertlieyingadrian only,
app and volume `vjepa-physics`, outputs under /vol/n1/. Deployed once, then driven by run.py with spawn(), so a dropped
laptop cannot stop a job (GPU lessons A4, A5).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/vjepa-physics-features/modal_app.py

Functions
  render_all    CPU orchestrator: renders motion, permanence and counterfactual clips (render_chunk x many, CPU)
  encode        1 x L40S: V-JEPA 2 activations (object tokens, per-tubelet means, context means, future readout features)
  featurize     1 x L40S: BSF / TopK SAE training, encoding and per-unit scoring (bsfkit.py)
  steer         1 x L40S: W2 pushes through the predictor, readouts, fraction of the way
  hidden_check  1 x L40S: the small hidden-velocity check on permanence clips

Cost cap (lesson A3): every function has a hard timeout; run.py refuses a launch whose worst case would pass CAP_USD.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
P19 = HERE / "p19"  # scenes.py from our earlier 3D-speed study
APP = "vjepa-physics"
VOL = "/vol"
OUT = f"{VOL}/n1"
L40S_USD_PER_H = 1.95
ENCODE_TIMEOUT_MIN, FEATURIZE_TIMEOUT_MIN, STEER_TIMEOUT_MIN, RENDER_TIMEOUT_MIN = 120, 180, 150, 60
VJEPA_L, VJEPA_G = "facebook/vjepa2-vitl-fpc64-256", "facebook/vjepa2-vitg-fpc64-256"
BSF_PIN = "bsf @ git+https://github.com/goodfire-ai/block-sparse-featurizer@219f121ea82d2b19200d1dac918396e6058d7eb9"

app = modal.App(APP)
volume = modal.Volume.from_name(APP, create_if_missing=True)
ENV = {
    "HF_HOME": f"{VOL}/hf",
    "PYTHONUNBUFFERED": "1",
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
}


def _code(img):
    if not modal.is_local():
        return img
    img = img.add_local_file(P19 / "scenes.py", "/root/exp/p19/scenes.py")
    for f in ("physics_scenes.py", "bsfkit.py"):
        img = img.add_local_file(HERE / f, f"/root/exp/{f}")
    return img


base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libosmesa6", "libgl1", "libglib2.0-0", "git")
    .pip_install("mujoco==3.17.0", "numpy<2.4", "scipy==1.15.3", "pillow")
    .env(ENV)
)
cpu_image = _code(base)
gpu_image = _code(
    base.pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.22.2",
        "scikit-learn==1.7.2",
        "einops",
        "huggingface_hub",
        BSF_PIN,
    )
)
KW = {"volumes": {VOL: volume}}


def _ledger(name: str, t0: float, gpu: bool, extra: dict | None = None):
    rec = {
        "fn": name,
        "seconds": round(time.time() - t0, 1),
        "gpu": "L40S" if gpu else "cpu",
        "usd_est": round((time.time() - t0) / 3600 * (L40S_USD_PER_H if gpu else 0.06), 4),
        **(extra or {}),
    }
    Path(OUT).mkdir(parents=True, exist_ok=True)
    with open(f"{OUT}/ledger.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    if (extra or {}).get("suffix"):
        # Amendment 3: one ledger file per call, so parallel containers cannot overwrite each other (GPU lesson A29)
        cid = modal.current_function_call_id() or f"local-{int(t0)}"
        Path(f"{OUT}/ledger_amend3").mkdir(parents=True, exist_ok=True)
        Path(f"{OUT}/ledger_amend3/{cid}.json").write_text(json.dumps(rec | {"call_id": cid}) + "\n")


# =====================================================================================================================
# Rendering
# =====================================================================================================================

TARGETS = [
    (+0.30, 0.0),
    (-0.30, 0.0),
    (0.0, +45.0),
    (0.0, -45.0),
    (+0.30, +45.0),
    (+0.30, -45.0),
    (-0.30, +45.0),
    (-0.30, -45.0),
]
"""W2's 8 targets: (d_speed m/s, d_direction deg). 0.30 m/s = 2 speed bins."""


def _motion_record(seed: int, rgb, mask, p: dict, traj: dict) -> dict:
    import numpy as np

    import physics_scenes as ps

    cues = ps.frame_cues(rgb, mask)
    rows = ps.tubelet_rows(traj["vel"], traj["depths"], np.zeros(16, bool), cues, p, p["shape"])
    return {
        "id": f"m{seed:04d}",
        "family": "motion",
        "seed": seed,
        "split": ps.split_of(seed, "motion"),
        "bounce": ps.is_bounce(seed),
        "params": ps.motion_meta(p),
        "rows": rows,
        "pixel_travel": float(np.hypot(cues["col"][-1] - cues["col"][0], cues["row"][-1] - cues["row"][0])),
        "area_change": float(np.log(max(cues["area"][-1], 1) / max(cues["area"][0], 1))),
        "vel": traj["vel"].tolist(),
        "pixels": traj["pixels"].tolist(),
        "depths": traj["depths"].tolist(),
    }


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=RENDER_TIMEOUT_MIN * 60, **KW)
def render_chunk(jobs: list[dict]) -> list[dict]:
    import sys

    import numpy as np

    sys.path.insert(0, "/root/exp")
    import physics_scenes as ps

    out = []
    Path(f"{OUT}/clips").mkdir(parents=True, exist_ok=True)
    for job in jobs:
        kind, seed = job["kind"], job["seed"]
        if kind == "motion":
            p = ps.motion_params(seed)
            traj = ps.motion_trajectory(p)
            rgb, mask = ps.render_motion(p, traj)
            np.savez_compressed(f"{OUT}/clips/m{seed:04d}.npz", rgb=rgb, mask=np.packbits(mask))
            out.append(_motion_record(seed, rgb, mask, p, traj))
        elif kind == "cf":
            p = ps.motion_params(seed)
            rgb0, mask0 = ps.render_motion(p, ps.motion_trajectory(p))
            for k in job["targets"]:
                traj = ps.motion_trajectory(p, TARGETS[k])
                rgb, mask = ps.render_motion(p, traj)
                rgb[:8], mask[:8] = rgb0[:8], mask0[:8]  # splice: frames 0-7 are the base clip's bytes
                np.savez_compressed(f"{OUT}/clips/cf{seed:04d}_{k}.npz", rgb=rgb, mask=np.packbits(mask))
                out.append(
                    {
                        "id": f"cf{seed:04d}_{k}",
                        "family": "cf",
                        "seed": seed,
                        "target": k,
                        "vel": traj["vel"].tolist(),
                        "pixels": traj["pixels"].tolist(),
                        "depths": traj["depths"].tolist(),
                    }
                )
        elif kind in ("perm", "pcf"):
            clip = ps.permanence_clip(seed)
            lab = clip["labels"]
            cam = clip["_params"]["camera"]
            if kind == "perm":
                np.savez_compressed(
                    f"{OUT}/clips/p{seed:04d}.npz",
                    rgb=clip["rgb"],
                    vis=np.packbits(clip["vis"]),
                    amodal=np.packbits(clip["amodal"]),
                )
                cues = ps.frame_cues(clip["rgb"], clip["vis"])
                rows = ps.tubelet_rows(
                    np.array(lab["vel"]), np.array(lab["depths"]), np.array(lab["hidden"]), cues, lab, "sphere"
                )
                out.append(
                    {
                        "id": f"p{seed:04d}",
                        "family": "perm",
                        "seed": seed,
                        "split": ps.split_of(seed, "perm"),
                        "bounce": False,
                        "params": {k: v for k, v in lab.items() if k != "centres"},
                        "rows": rows,
                        "pixels": [cam.project(c) for c in lab["centres"]],
                    }
                )
            else:
                cf = ps.permanence_counterfactual(clip, 0.30)
                cf["rgb"][:8], cf["vis"][:8], cf["amodal"][:8] = clip["rgb"][:8], clip["vis"][:8], clip["amodal"][:8]
                np.savez_compressed(
                    f"{OUT}/clips/pcf{seed:04d}.npz",
                    rgb=cf["rgb"],
                    vis=np.packbits(cf["vis"]),
                    amodal=np.packbits(cf["amodal"]),
                )
                out.append(
                    {
                        "id": f"pcf{seed:04d}",
                        "family": "pcf",
                        "seed": seed,
                        "pixels": [cam.project(c) for c in cf["centres"]],
                        "base_pixels": [cam.project(c) for c in clip["_params"]["centres"]],
                    }
                )
    volume.commit()
    return out


def steer_selection(n: int = 200, n_motion: int = 3000) -> list[int]:
    """W2 clips (PREREG): non-bounce test clips with speed bin 2-5 whose 8 counterfactuals stay in the picture, in seed
    order; topped up from dev. Depends on the draws only, never on activations."""
    import physics_scenes as ps

    chosen = []
    for split_mod in (5, 4):  # test first, then dev
        for seed in range(split_mod, n_motion, 6):
            if ps.is_bounce(seed):
                continue
            p = ps.motion_params(seed)
            if not 2 <= p["s_bin"] <= 5:
                continue
            if all(ps.motion_trajectory(p, t)["valid"] for t in TARGETS):
                chosen.append(seed)
            if len(chosen) == n:
                return chosen
    return chosen


@app.function(image=cpu_image, cpu=2, memory=4096, timeout=RENDER_TIMEOUT_MIN * 60, **KW)
def render_all(n_motion: int = 3000, n_perm: int = 400, n_steer: int = 200, chunk: int = 25, tag: str = "main"):
    import sys

    sys.path.insert(0, "/root/exp")
    t0 = time.time()
    steer_seeds = steer_selection(n_steer, n_motion)
    jobs = [{"kind": "motion", "seed": s} for s in range(n_motion)]
    jobs += [{"kind": "perm", "seed": s} for s in range(n_perm)]
    jobs += [{"kind": "cf", "seed": s, "targets": list(range(8))} for s in steer_seeds]
    jobs += [{"kind": "pcf", "seed": s} for s in range(n_perm) if s % 5 == 4]
    chunks = [jobs[i : i + chunk] for i in range(0, len(jobs), chunk)]
    recs = [r for part in render_chunk.map(chunks) for r in part]
    Path(f"{OUT}/meta").mkdir(parents=True, exist_ok=True)
    for fam in ("motion", "perm", "cf", "pcf"):
        with open(f"{OUT}/meta/{tag}_{fam}.jsonl", "w") as fh:
            for r in recs:
                if r["family"] == fam:
                    fh.write(json.dumps(r) + "\n")
    with open(f"{OUT}/meta/{tag}_steer_seeds.json", "w") as fh:
        json.dump(steer_seeds, fh)
    volume.commit()
    _ledger("render_all", t0, False, {"clips": len(recs), "tag": tag})
    return {"clips": len(recs), "steer": len(steer_seeds), "seconds": time.time() - t0}


# =====================================================================================================================
# V-JEPA 2 helpers (copied from our earlier 3D-speed study so the GPU image needs no extra package)
# =====================================================================================================================

GRID, PATCH, TUBELET, N_CTX = 16, 16, 2, 1024


def load_model(tag: str):
    import torch
    from transformers import AutoConfig, AutoModel, AutoVideoProcessor

    name = VJEPA_G if tag.startswith("vitg") else VJEPA_L
    proc = AutoVideoProcessor.from_pretrained(name)
    if tag.endswith("random"):
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(name), dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(name, dtype=torch.float32)
    return model.cuda().eval(), proc


def to_pixels(proc, rgb):
    """(T, 256, 256, 3) uint8 -> (1, T, 3, 256, 256), normalised and NOT resized."""
    return proc(list(rgb), return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values_videos"]


def token_cover(mask16):
    """(8, 256) cover of each token: the smaller of the object's share of the patch in the tubelet's two frames."""
    import numpy as np

    c = mask16.reshape(16, GRID, PATCH, GRID, PATCH).mean(axis=(2, 4)).reshape(8, 2, GRID * GRID)
    return c.min(axis=1).astype(np.float32)


def object_tokens(mask16, min_cover=0.5):
    """(8, 256) bool: the object-token rule, with a fallback to the best-covered token in a tubelet where none passes."""
    cover = token_cover(mask16)
    obj = cover >= min_cover
    for t in range(8):
        if not obj[t].any() and cover[t].max() > 0:
            obj[t, cover[t].argmax()] = True
    return obj


def _valid_shift(dr, dc):
    import numpy as np

    v = np.ones((GRID, GRID), bool)
    if dr == 1:
        v[0] = False
    if dr == -1:
        v[-1] = False
    if dc == 1:
        v[:, 0] = False
    if dc == -1:
        v[:, -1] = False
    return v


def dilate(tok_mask):
    """(T, 256) bool -> dilated by one token in space (3 x 3), per tubelet."""
    import numpy as np

    m = tok_mask.reshape(-1, GRID, GRID)
    out = m.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= np.roll(np.roll(m, dr, 1), dc, 2) & _valid_shift(dr, dc)
    return out.reshape(tok_mask.shape)


def load_clip(cid: str):
    """(rgb, visible mask, amodal mask); for motion clips both masks are the object mask."""
    import numpy as np

    z = np.load(f"{OUT}/clips/{cid}.npz")
    shape = (16, 256, 256)
    if "mask" in z:
        m = np.unpackbits(z["mask"])[: 16 * 256 * 256].reshape(shape).astype(bool)
        return z["rgb"], m, m
    vis = np.unpackbits(z["vis"])[: 16 * 256 * 256].reshape(shape).astype(bool)
    am = np.unpackbits(z["amodal"])[: 16 * 256 * 256].reshape(shape).astype(bool)
    return z["rgb"], vis, am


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


def predict(model, ctx_pixels, hooks: Hooks | None = None, mask_index: int | None = None):
    """(B, 1024, D): the predictor's guess for tokens 1024-2047 from the 8-frame context . Hooks act
    during the context pass only, because the context pass is the only encoder pass here.

    Mask token (PREREG Amendment 3): the checkpoint trains only predictor mask token 0; tokens 1-9 are zeros, and
    transformers 5.22.2 uses index 1 when no index is given. mask_index=None keeps the published call (token 1);
    mask_index=0 routes the trained token through, the way vjepa-steer-gate and vjepa-decoder do it."""
    import functools

    import torch

    B = ctx_pixels.shape[0]
    with torch.no_grad():
        context = model(ctx_pixels, skip_predictor=True).last_hidden_state
        ids_c = [torch.arange(N_CTX, device="cuda")[None].expand(B, -1)]
        ids_t = [torch.arange(N_CTX, 2 * N_CTX, device="cuda")[None].expand(B, -1)]
        if mask_index is None:
            return model.predictor(
                encoder_hidden_states=context, context_mask=ids_c, target_mask=ids_t
            ).last_hidden_state
        P = model.predictor
        P.embeddings.forward = functools.partial(type(P.embeddings).forward, P.embeddings, mask_index=mask_index)
        try:
            return P(encoder_hidden_states=context, context_mask=ids_c, target_mask=ids_t).last_hidden_state
        finally:
            del P.embeddings.forward


def mask_token_norms(model) -> list[float]:
    return [round(float(x), 4) for x in model.predictor.embeddings.mask_tokens.flatten(1).norm(dim=1)]


def target_latents(model, pixels):
    """(B, 1024, D): layer-normed full-clip encoder output, tokens 1024-2047 (what the predictor should say)."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        h = model(pixels, skip_predictor=True).last_hidden_state[:, N_CTX:]
        return F.layer_norm(h, (h.shape[-1],))


# =====================================================================================================================
# Encode
# =====================================================================================================================


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=32768, timeout=ENCODE_TIMEOUT_MIN * 60, **KW)
def encode(
    tag: str,
    blocks: list[int],
    ids: list[str] | None = None,
    shard_size: int = 100,
    max_bg: int = 64,
    meta_tag: str = "main",
    out_name: str | None = None,
):
    """Per clip: object tokens (+ as many background tokens, at most `max_bg`) at `blocks` of a full 16-frame pass;
    per-tubelet object means; the object mean over the context tubelets of an 8-frame pass; the future readout feature
    (mean of layer-normed target latents over the dilated future object mask, per future tubelet and overall).
    Resumable: finished shards are skipped."""
    import zlib

    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    out_dir = Path(f"{OUT}/acts/{out_name or tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if ids is None:
        ids = [
            json.loads(line)["id"] for fam in ("motion", "perm") for line in open(f"{OUT}/meta/{meta_tag}_{fam}.jsonl")
        ]
    model, proc = load_model(tag)
    shards = [ids[i : i + shard_size] for i in range(0, len(ids), shard_size)]
    for si, shard in enumerate(shards):
        path = out_dir / f"shard_{si:03d}.npz"
        if path.exists():
            continue
        acc = {
            k: []
            for k in ("tub_mean", "ctx_mean", "fut_mean", "fut_tub", "tok", "tok_clip", "tok_t", "tok_obj", "tok_idx")
        }
        for ci, cid in enumerate(shard):
            rgb, _vis, am = load_clip(cid)
            obj = object_tokens(am)  # (8, 256)
            dil = dilate(obj)
            pix = to_pixels(proc, rgb).cuda()
            with Hooks(model) as hk, torch.no_grad():
                last = model(pix, skip_predictor=True).last_hidden_state[0]
                H = torch.stack([hk.captured[b][0] for b in blocks])  # (L, 2048, D)
            tgt = torch.nn.functional.layer_norm(last[N_CTX:], (last.shape[-1],))
            tub = torch.stack(
                [H[:, t * 256 : (t + 1) * 256][:, torch.as_tensor(obj[t], device="cuda")].mean(1) for t in range(8)]
            )  # (8, L, D)
            fut_tub = torch.stack(
                [tgt[t * 256 : (t + 1) * 256][torch.as_tensor(dil[4 + t], device="cuda")].mean(0) for t in range(4)]
            )
            fut = tgt[torch.as_tensor(dil[4:].reshape(-1), device="cuda")].mean(0)
            with Hooks(model) as hk, torch.no_grad():
                model(pix[:, :8], skip_predictor=True)
                ctx_obj = torch.as_tensor(obj[:4].reshape(-1), device="cuda")
                ctx = torch.stack([hk.captured[b][0][ctx_obj].mean(0) for b in blocks])  # (L, D)
            obj_idx = np.flatnonzero(obj.reshape(-1))
            rng = np.random.default_rng(zlib.crc32(cid.encode()))
            bg_pool = np.flatnonzero(~obj.reshape(-1))
            bg_idx = rng.choice(bg_pool, size=min(len(obj_idx), max_bg, len(bg_pool)), replace=False)
            idx = np.concatenate([obj_idx, np.sort(bg_idx)])
            acc["tok"].append(H[:, torch.as_tensor(idx, device="cuda")].permute(1, 0, 2).half().cpu().numpy())
            acc["tok_idx"].append(idx.astype(np.int16))
            acc["tok_clip"].append(np.full(len(idx), ci, np.int16))
            acc["tok_t"].append((idx // 256).astype(np.int8))
            acc["tok_obj"].append(np.r_[np.ones(len(obj_idx), bool), np.zeros(len(bg_idx), bool)])
            acc["tub_mean"].append(tub.half().cpu().numpy())
            acc["ctx_mean"].append(ctx.half().cpu().numpy())
            acc["fut_mean"].append(fut.half().cpu().numpy())
            acc["fut_tub"].append(fut_tub.half().cpu().numpy())
        arrays = {k: (np.concatenate(v) if k.startswith("tok") else np.stack(v)) for k, v in acc.items()}
        np.savez(path, ids=np.array(shard), blocks=np.array(blocks), **arrays)
        np.savez(
            out_dir / f"summary_{si:03d}.npz",
            ids=np.array(shard),
            blocks=np.array(blocks),
            **{k: arrays[k] for k in ("tub_mean", "ctx_mean", "fut_mean", "fut_tub")},
        )
        volume.commit()
        print(f"shard {si + 1}/{len(shards)} {time.time() - t0:.0f}s", flush=True)
    _ledger("encode", t0, True, {"tag": tag, "out": out_name or tag, "clips": len(ids)})
    return {"clips": len(ids), "seconds": time.time() - t0}


# =====================================================================================================================
# Featurize (W1)
# =====================================================================================================================

PHYSICS = ["vx", "vy", "vz", "speed", "direction", "depth", "hidden"]
SHORTCUT = ["row", "col", "area", "area_change", "pix_speed", "pix_direction", "colour", "texture", "shape", "bright"]
GROUPS = {
    "vx": "physics",
    "vy": "physics",
    "vz": "physics",
    "speed": "physics",
    "direction": "physics",
    "depth": "physics",
    "hidden": "physics",
    "row": "position",
    "col": "position",
    "area": "size",
    "area_change": "size",
    "pix_speed": "pixel motion",
    "pix_direction": "pixel motion",
    "colour": "appearance",
    "texture": "appearance",
    "shape": "appearance",
    "bright": "appearance",
}


def label_table(meta_tag: str = "main", root: str = OUT):
    """(clip ids, split per row, clip id per row, labels{name: array}) for every (clip, tubelet) row, clips in the
    order motion then perm, 8 rows per clip."""
    import numpy as np

    recs = [json.loads(line) for fam in ("motion", "perm") for line in open(f"{root}/meta/{meta_tag}_{fam}.jsonl")]
    rows = [(r["id"], r["split"], row) for r in recs for row in r["rows"]]

    def get(k):
        return np.array([row[k] for _, _, row in rows], float)

    def onehot(k, n):
        return np.eye(n)[get(k).astype(int)]

    labels = {
        "vx": get("vx"),
        "vy": get("vy"),
        "vz": get("vz"),
        "speed": get("speed"),
        "direction": np.stack([get("dir_cos"), get("dir_sin")], 1),
        "depth": get("depth"),
        "hidden": get("hidden"),
        "row": get("row"),
        "col": get("col"),
        "area": get("area"),
        "area_change": get("area_change"),
        "pix_speed": get("pix_speed"),
        "pix_direction": np.stack([get("pix_dir_cos"), get("pix_dir_sin")], 1),
        "colour": onehot("colour", 6),
        "texture": onehot("texture", 4),
        "shape": onehot("shape", 2),
        "bright": get("bright"),
    }
    return [r["id"] for r in recs], np.array([s for _, s, _ in rows]), np.array([c for c, _, _ in rows]), labels


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=65536, timeout=FEATURIZE_TIMEOUT_MIN * 60, **KW)
def featurize(
    tag: str,
    block: int,
    kinds: list[str],
    seeds: list[int] = (0,),
    meta_tag: str = "main",
    epochs: int = 40,
    acts_name: str | None = None,
):
    """Train each dictionary kind (bsf8, bsf4, sae) on train tokens at one block, report dev reconstruction R², encode
    every object token, pool per (clip, tubelet) row, score every unit (bsfkit.score_units), save JSON + pooled codes."""
    import sys

    import numpy as np
    import torch

    sys.path.insert(0, "/root/exp")
    import bsfkit

    t0 = time.time()
    volume.reload()
    ids, split, clip, labels = label_table(meta_tag)
    id_pos = {c: i for i, c in enumerate(ids)}
    toks, tclip, tt, tobj = [], [], [], []
    for f in sorted(Path(f"{OUT}/acts/{acts_name or tag}").glob("shard_*.npz")):
        z = np.load(f)
        li = list(z["blocks"]).index(block)
        sid = np.array([id_pos[str(c)] for c in z["ids"]])
        toks.append(z["tok"][:, li].astype(np.float32))
        tclip.append(sid[z["tok_clip"]])
        tt.append(z["tok_t"].astype(int))
        tobj.append(z["tok_obj"])
    X, tclip, tt, obj = np.concatenate(toks), np.concatenate(tclip), np.concatenate(tt), np.concatenate(tobj)
    clip_split = split[::8]
    tok_split = clip_split[tclip]
    train, dev_tok = tok_split == "train", tok_split == "dev"
    prep = bsfkit.Prep.fit(X[train])
    row_of = 8 * tclip + tt
    test_obj = (obj & (tok_split == "test"))[obj]
    # shuffled-label floor: whole clips' label blocks permuted among train clips
    tr_clips = np.flatnonzero(clip_split == "train")
    mapping = np.arange(len(ids))
    mapping[tr_clips] = tr_clips[np.random.default_rng(1).permutation(len(tr_clips))]
    row_map = (8 * mapping[:, None] + np.arange(8)[None]).reshape(-1)
    shuffled = {k: labels[k][row_map] for k in PHYSICS}
    results = {}
    Path(f"{OUT}/results").mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        gs, ng, l0 = {"bsf8": (8, 256, 16), "bsf4": (4, 256, 16), "sae": (1, 2048, 128)}[kind]
        for seed in seeds:
            t1 = time.time()
            model = bsfkit.fit(prep(X[train]), n_groups=ng, group_size=gs, l0=l0, seed=seed, epochs=epochs)
            r2_dev = bsfkit.recon_r2(model, prep(X[dev_tok]))
            r2_dev_obj = bsfkit.recon_r2(model, prep(X[dev_tok & obj]))
            codes = bsfkit.encode(model, prep(X[obj]))
            fire = bsfkit.firing_rate(codes[test_obj])
            active = fire >= 0.01
            pooled = bsfkit.pool_rows(codes, row_of[obj], 8 * len(ids))
            table = bsfkit.score_units(pooled, labels, split, clip, GROUPS, PHYSICS, SHORTCUT, active)
            sh = bsfkit.label_r2(np.transpose(pooled, (1, 0, 2)).astype(np.float64), shuffled, split)
            table.update(
                kind=kind,
                tag=tag,
                block=block,
                seed=seed,
                recon_r2_dev=r2_dev,
                recon_r2_dev_obj=r2_dev_obj,
                firing=fire.round(5).tolist(),
                n_train_tokens=int(train.sum()),
                shuffled_max_test_r2={k: float(np.max(v["test"])) for k, v in sh.items()},
                train_seconds=round(time.time() - t1, 1),
            )
            name = f"w1_{tag}_b{block}_{kind}_s{seed}"
            with open(f"{OUT}/results/{name}.json", "w") as fh:
                json.dump(table, fh)
            np.savez(f"{OUT}/results/{name}_pooled.npz", pooled=pooled.astype(np.float16))
            torch.save(
                {"state": model.state_dict(), "mean": prep.mean, "scale": prep.scale}, f"{OUT}/results/{name}_model.pt"
            )
            volume.commit()
            results[name] = {"recon_r2_dev": r2_dev, "n_active": table["n_active"], "n_physics": table["n_physics"]}
            print(name, results[name], f"{time.time() - t1:.0f}s", flush=True)
    _ledger("featurize", t0, True, {"tag": tag, "block": block, "kinds": list(kinds)})
    return results


# =====================================================================================================================
# Steer (W2)
# =====================================================================================================================


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=32768, timeout=STEER_TIMEOUT_MIN * 60, **KW)
def steer(
    spec_name: str,
    batch: int = 16,
    scale: float = 1.0,
    limit: int | None = None,
    mask_index: int | None = None,
    suffix: str = "",
):
    """Run the W2 interventions described by /vol/n1/specs/<spec_name>.npz (written by analysis.py). Resumable.
    Exploratory dose check (not registered): `scale` multiplies every push, `limit` keeps the first clips; the output
    then goes to <spec_name>_x<scale>.jsonl. Amendment 3: `mask_index` picks the predictor's mask token (None = the
    library default, token 1); `suffix` is appended to the output name (e.g. "_m0")."""
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    S = dict(np.load(f"{OUT}/specs/{spec_name}.npz", allow_pickle=True))
    tag, block = str(S["tag"]), int(S["block"])
    model, proc = load_model(tag)
    norms = mask_token_norms(model)
    print("mask_index", mask_index, "mask token norms", norms, flush=True)
    if tag.endswith("random"):
        assert max(norms) == 0.0, "random-init twin: expected all-zero mask tokens"
    W, bias = S["probe_W"], S["probe_b"]
    cent = S["cell_centroids"] / np.linalg.norm(S["cell_centroids"], axis=1, keepdims=True)
    for key in ("manifold", "linear", "random"):
        S[key] = S[key] * scale
    if limit:
        S["ids"] = S["ids"][:limit]
    out_path = Path(f"{OUT}/results/{spec_name}{'' if scale == 1.0 else f'_x{scale:g}'}{suffix}.jsonl")
    done = {json.loads(line)["id"] for line in open(out_path)} if out_path.exists() else set()
    D = S["manifold"].shape[-1]

    def run_batch(ctx_pix, adds):
        res = []
        for i in range(0, len(adds), batch):
            chunk = adds[i : i + batch]
            pix = ctx_pix.expand(len(chunk), -1, -1, -1, -1)
            add = torch.stack([a if a is not None else torch.zeros(N_CTX, D, device="cuda") for a in chunk])
            with Hooks(model) as hk:
                hk.add = {block: add}
                res.append(predict(model, pix, hk, mask_index=mask_index))
        return torch.cat(res)

    def add_on(mask, vec):
        a = torch.zeros(N_CTX, D, device="cuda")
        a[mask] = torch.as_tensor(vec, dtype=torch.float32, device="cuda")
        return a

    rng = np.random.default_rng(0)
    with open(out_path, "a") as fh:
        for ci, cid in enumerate(S["ids"]):
            cid = str(cid)
            if cid in done:
                continue
            seed = int(cid[1:])
            rgb, _v, am = load_clip(cid)
            obj = object_tokens(am)
            pix = to_pixels(proc, rgb).cuda()
            t_real = target_latents(model, pix)[0]
            ctx_obj = torch.as_tensor(obj[:4].reshape(-1), device="cuda")
            n_obj = int(ctx_obj.sum())
            bg_pool = np.flatnonzero(~obj[:4].reshape(-1))
            bg = torch.zeros(N_CTX, dtype=torch.bool, device="cuda")
            bg[torch.as_tensor(rng.choice(bg_pool, n_obj, replace=False), device="cuda")] = True
            cfs = []
            for k in range(8):
                crgb, _cv, cam = load_clip(f"cf{seed:04d}_{k}")
                cfs.append((object_tokens(cam), target_latents(model, to_pixels(proc, crgb).cuda())[0]))
            conds = [("base", None, None), ("noop", None, None)]
            for k in range(8):
                conds.append(("manifold", k, add_on(ctx_obj, S["manifold"][ci, k])))
                conds.append(("linear", k, add_on(ctx_obj, S["linear"][ci, k])))
                conds.append(("background", k, add_on(bg, S["manifold"][ci, k])))
            for r in range(S["random"].shape[1]):
                conds.append(("random", r, add_on(ctx_obj, S["random"][ci, r])))
            preds = run_batch(pix[:, :8], [c[2] for c in conds])
            g0 = preds[0]
            base_mask = torch.as_tensor(dilate(obj)[4:].reshape(-1), device="cuda")
            rec = {
                "id": cid,
                "seed": seed,
                "mask_index": mask_index,
                "n_ctx_obj": n_obj,
                "noop_max": float((preds[1] - g0).abs().max()),
                "rows": [],
            }

            def pooled(g, m):
                return g[m].mean(0).double().cpu().numpy()

            for (name, k, _), g in zip(conds, preds):
                row = {"cond": name, "k": k}
                if name in ("manifold", "linear", "background"):
                    cobj, t_cf = cfs[k]
                    m = torch.as_tensor((dilate(obj)[4:] | dilate(cobj)[4:]).reshape(-1), device="cuda")
                    u = torch.as_tensor((obj[4:] | cobj[4:]).reshape(-1), device="cuda")
                    f, f0 = pooled(g, m), pooled(g0, m)
                    row["read"], row["read0"] = (W @ f + bias).tolist(), (W @ f0 + bias).tolist()

                    def pull(x):
                        return float((x[u] - t_real[u]).abs().mean() - (x[u] - t_cf[u]).abs().mean())

                    gap = float((t_cf[u] - t_real[u]).abs().mean())
                    p0, p1 = pull(g0), pull(g)
                    row.update(pull0=p0, pull=p1, gap=gap, frac=(p1 - p0) / (gap - p0) if gap - p0 > 1e-9 else None)
                    row["nn"] = int(np.argmax(cent @ (f / np.linalg.norm(f))))
                    row["nn0"] = int(np.argmax(cent @ (f0 / np.linalg.norm(f0))))
                else:
                    f = pooled(g, base_mask)
                    row["read"] = (W @ f + bias).tolist()
                    if name == "base":
                        row["nn"] = int(np.argmax(cent @ (f / np.linalg.norm(f))))
                rec["rows"].append(row)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if ci % 10 == 0:
                volume.commit()
                print(f"{ci + 1}/{len(S['ids'])} {time.time() - t0:.0f}s", flush=True)
    volume.commit()
    _ledger("steer", t0, True, {"spec": spec_name, "scale": scale, "mask_index": mask_index, "suffix": suffix})
    return {"seconds": time.time() - t0}


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=32768, timeout=STEER_TIMEOUT_MIN * 60, **KW)
def hidden_check(
    spec_name: str, n_random: int = 5, meta_tag: str = "main", mask_index: int | None = None, suffix: str = ""
):
    """W2 step 8 (exploratory): push the ball's last visible context tokens by a +0.30 m/s manifold delta and compare
    the predicted reappearance shift (a per-token ball-presence probe on target latents) with the simulated one."""
    import numpy as np
    import torch

    t0 = time.time()
    volume.reload()
    S = dict(np.load(f"{OUT}/specs/{spec_name}.npz", allow_pickle=True))
    tag, block = str(S["tag"]), int(S["block"])
    model, proc = load_model(tag)
    recs = {json.loads(line)["id"]: json.loads(line) for line in open(f"{OUT}/meta/{meta_tag}_perm.jsonl")}
    px = {}
    for line in open(f"{OUT}/meta/{meta_tag}_pcf.jsonl"):
        r = json.loads(line)
        px[f"p{r['seed']:04d}"] = ([p[0] for p in r["base_pixels"]], [p[0] for p in r["pixels"]])
    # 1. presence probe on train clips' future tokens (label: visible cover >= 0.5)
    Xs, ys = [], []
    for cid, r in recs.items():
        if r["split"] != "train":
            continue
        rgb, vis, _am = load_clip(cid)
        Xs.append(target_latents(model, to_pixels(proc, rgb).cuda())[0].float())
        ys.append(torch.as_tensor((token_cover(vis)[4:] >= 0.5).reshape(-1), device="cuda").float())
    X, y = torch.cat(Xs), torch.cat(ys)
    w = torch.zeros(X.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros(1, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)
    pos_w = (1 - y).sum() / y.sum()
    for _ in range(400):
        opt.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, pos_weight=pos_w) + 1e-4 * w.pow(2).sum()
        )
        loss.backward()
        opt.step()
    w, b = w.detach(), b.detach()
    acc_train = float((((X @ w + b) > 0).float() == y).float().mean())
    del X, Xs
    cols = (torch.arange(256, device="cuda") % 16).float()
    out = []
    rng = np.random.default_rng(0)
    for ci, cid in enumerate(S["perm_ids"]):
        cid = str(cid)
        rgb, vis, am = load_clip(cid)
        vis_tok = token_cover(vis) >= 0.5
        vis_any = [t for t in range(4) if vis_tok[t].any()]
        if not vis_any:
            continue
        last_t = max(vis_any)
        m = torch.zeros(N_CTX, dtype=torch.bool, device="cuda")
        m[last_t * 256 : (last_t + 1) * 256] = torch.as_tensor(vis_tok[last_t], device="cuda")
        delta = torch.as_tensor(S["perm_delta"][ci], dtype=torch.float32, device="cuda")
        zero = torch.zeros(N_CTX, delta.shape[0], device="cuda")
        adds = [zero]
        a = zero.clone()
        a[m] = delta
        adds.append(a)
        for _ in range(n_random):
            v = rng.standard_normal(delta.shape[0])
            v *= float(delta.norm()) / np.linalg.norm(v)
            a = zero.clone()
            a[m] = torch.as_tensor(v, dtype=torch.float32, device="cuda")
            adds.append(a)
        pix = to_pixels(proc, rgb).cuda()[:, :8].expand(len(adds), -1, -1, -1, -1)
        with Hooks(model) as hk:
            hk.add = {block: torch.stack(adds)}
            preds = predict(model, pix, hk, mask_index=mask_index)
        prob = torch.sigmoid(preds.float() @ w + b).reshape(len(adds), 4, 256)
        true_vis = token_cover(vis)[4:] >= 0.5
        base_px, cf_px = px[cid]
        rows = []
        for t in range(4):
            if not true_vis[t].any():
                continue
            band = torch.zeros(256, dtype=torch.bool, device="cuda")
            rws = np.flatnonzero(true_vis[t].reshape(16, 16).any(1))
            for rr in range(max(rws.min() - 1, 0), min(rws.max() + 2, 16)):
                band[rr * 16 : (rr + 1) * 16] = True
            wts = prob[:, t] * band
            cen = ((wts * cols).sum(1) / wts.sum(1).clamp(min=1e-6)).cpu().numpy() * 16 + 8
            f0, f1 = 8 + 2 * t, 9 + 2 * t
            true_shift = np.mean([cf_px[f] - base_px[f] for f in (f0, f1)])
            rows.append({"t": t, "cen": cen.tolist(), "true_shift_px": float(true_shift)})
        out.append(
            {
                "id": cid,
                "left_to_right": recs[cid]["params"]["left_to_right"],
                "last_visible_ctx_t": last_t,
                "n_pushed_tokens": int(m.sum()),
                "rows": rows,
            }
        )
    res = {"probe_train_acc": acc_train, "mask_index": mask_index, "clips": out}
    with open(f"{OUT}/results/{spec_name}_hidden{suffix}.json", "w") as fh:
        json.dump(res, fh)
    volume.commit()
    _ledger("hidden_check", t0, True, {"spec": spec_name, "mask_index": mask_index, "suffix": suffix})
    return {"seconds": time.time() - t0, "probe_train_acc": acc_train}


@app.function(image=cpu_image, timeout=600, **KW)
def smoke_render():
    """One motion clip and one permanence clip on the CPU image: checks osmesa rendering and timing."""
    import sys

    import numpy as np

    sys.path.insert(0, "/root/exp")
    import physics_scenes as ps

    t0 = time.time()
    p = ps.motion_params(0)
    rgb, m = ps.render_motion(p, ps.motion_trajectory(p))
    t1 = time.time()
    c = ps.permanence_clip(0)
    return {
        "motion_s": t1 - t0,
        "perm_s": time.time() - t1,
        "mask_px": int(m[0].sum()),
        "rgb_mean": float(rgb.mean()),
        "hidden": int(np.sum(c["labels"]["hidden"])),
    }
