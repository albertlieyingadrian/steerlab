"""Encoder features, predictions and surprise for every clip (COSTS MONEY: one L40S).

MODAL_PROFILE=<profile> modal run features.py --out <dir> [--smoke]

Mask token (Amendment A4, 2026-12-28): the predictor's 10 mask tokens are not "one for small gaps and one for large
gaps". Only token 0 is trained; tokens 1-9 are zeros, and token 1 is what transformers uses by default. `run` already
computed both (token 1 under the plain names, token 0 under `*_small`); A4 adds the hole-filling check with token 0
(`hole_small`) and lets `follow_up` use either token. Hard timeouts and a cost check in `main` (GPU lesson A3).
"""

from __future__ import annotations

from pathlib import Path

import modal

NAME = "facebook/vjepa2-vitl-fpc64-256"
CUTS, AHEAD, PATCHES = (0, 2, 4), 4, 256
TIMEOUT_MIN, L40S_USD_PER_H, OVERHEAD, CAP_USD = 15, 1.95, 1.3, 3.5  # A4 cap: Ep 9 share of E-wm-ep5c in costs.md
app = modal.App("jepa-foresight")
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2")
    .uv_pip_install("torch==2.13.0", "torchvision", "transformers==5.24.1", "numpy", "mujoco==3.10.0", "pillow")
    .env({"HF_HOME": "/hf", "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_file(Path(__file__).parent / "worlds.py", "/root/worlds.py")
)


@app.function(
    image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=TIMEOUT_MIN * 60, retries=0, volumes={"/hf": hf_cache}
)
def run(video: bytes) -> bytes:
    import io

    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModel

    z = np.load(io.BytesIO(video))
    clips, when = z["video"], z["meta"][:, 3].astype(int)
    model = AutoModel.from_pretrained(NAME, dtype=torch.float32).cuda().eval()
    torch.manual_seed(0)
    blank = AutoModel.from_config(AutoConfig.from_pretrained(NAME), dtype=torch.float32).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).cuda()

    def encode(net, frames):  # frames: T x H x W x 3 -> steps x patches x dim
        x = (torch.tensor(frames).cuda().permute(0, 3, 1, 2)[None].float() / 255 - mean) / std
        with torch.autocast("cuda", torch.bfloat16):
            return net(x, skip_predictor=True).last_hidden_state

    def steps(h):  # V-JEPA 2 is trained to predict features after this normalisation, so everything is compared there
        h = h.float().reshape(-1, PATCHES, h.shape[-1])
        return torch.nn.functional.layer_norm(h, h.shape[-1:])

    def pool(h):  # steps x (mean, max) x dim
        return torch.stack([h.mean(1), h.amax(1)], 1).half().cpu().numpy()

    out: dict = {
        k: []
        for k in (
            "seen",
            "imagined",
            "frozen",
            "context",
            "blank",
            "surprise",
            "copy_error",
            "imagined_small",
            "surprise_small",
            "hole",
            "hole_small",
            "hole_base",
        )
    }
    place = model.predictor.embeddings.forward

    def predict(h, a, b, token):
        model.predictor.embeddings.forward = lambda x, c, t, *_, **__: place(x, c, t, mask_index=token)
        with torch.autocast("cuda", torch.bfloat16):
            return model.predictor(encoder_hidden_states=h, context_mask=[a], target_mask=[b]).last_hidden_state.float()

    with torch.inference_mode():
        for i, (v, t) in enumerate(zip(clips, when, strict=True)):
            w = t // 2  # the step that holds the first picture of the accident
            true = steps(encode(model, v))
            out["seen"].append(pool(true[w : w + AHEAD]))
            # sanity check, the task it was trained on: fill an 8 x 8 hole in the middle of every step of the whole clip
            spot = torch.zeros(16, 16, dtype=torch.bool)
            spot[4:12, 4:12] = True
            spot = spot.ravel().repeat(len(true)).cuda()
            rest = [torch.arange(len(spot)).cuda()[m][None] for m in (~spot, spot)]
            flat = true.reshape(-1, true.shape[-1])
            fill, truth = predict(encode(model, v), *rest, 1).reshape(flat[spot].shape), flat[spot]
            out["hole"].append((fill - truth).abs().mean().item())
            fill0 = predict(encode(model, v), *rest, 0).reshape(flat[spot].shape)  # A4: the trained token
            out["hole_small"].append((fill0 - truth).abs().mean().item())
            out["hole_base"].append((flat[~spot].mean(0) - truth).abs().mean().item())
            row: dict = {k: [] for k in out if k not in ("seen", "hole", "hole_small", "hole_base")}
            for cut in CUTS:
                n = w - cut  # whole steps the model gets to see
                h = encode(model, v[: 2 * n])
                a = torch.arange(n * PATCHES).cuda()[None]
                b = torch.arange(n * PATCHES, (w + AHEAD) * PATCHES).cuda()[None]
                # "fill in here" tokens: 1 is the library's default (all zeros, untrained; the first main results), 0 the
                # only trained one (named "small" before Amendment A4)
                p, small = (predict(h, a, b, token).reshape(-1, PATCHES, h.shape[-1]) for token in (1, 0))
                still = np.concatenate([v[: 2 * n], np.repeat(v[2 * n - 1 : 2 * n], len(v) - 2 * n, 0)])
                f = steps(encode(model, still))
                row["imagined"].append(pool(p[-AHEAD:]))
                row["imagined_small"].append(pool(small[-AHEAD:]))
                row["frozen"].append(pool(f[w : w + AHEAD]))
                row["context"].append(pool(steps(h)[-4:]))
                row["blank"].append(pool(steps(encode(blank, v[: 2 * n]))[-4:]))
                for k, guess in (("surprise", p), ("surprise_small", small), ("copy_error", f[n : w + AHEAD])):
                    e = (guess - true[n : w + AHEAD]).abs().mean((1, 2)).cpu().numpy()
                    row[k].append(
                        np.concatenate([np.full(max(CUTS) - cut, np.nan), e])
                    )  # step -4 .. +3 around the accident
            for k, x in row.items():
                out[k].append(np.stack(x))
            if i % 100 == 0:
                print(i, "of", len(clips), [np.round(x[-4:], 3).tolist() for x in row["surprise"]], flush=True)
    buf = io.BytesIO()
    np.savez(buf, **{k: np.stack(x) for k, x in out.items()})
    return buf.getvalue()


@app.function(
    image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=TIMEOUT_MIN * 60, retries=0, volumes={"/hf": hf_cache}
)
def follow_up(video: bytes, token: int | None = None) -> bytes:
    """Amendment A3, test pairs only. (1) Surprise against pictures seen so far, so that no later picture leaks in.
    (2) No probe: is each prediction closer to its own future than to its twin's?
    Amendment A4: `token` is the predictor's mask token (None = the library default, token 1, as first published)."""
    import io

    import numpy as np
    import torch
    from transformers import AutoModel

    z = np.load(io.BytesIO(video))
    clips, when = z["video"], z["meta"][:, 3].astype(int)
    model = AutoModel.from_pretrained(NAME, dtype=torch.float32).cuda().eval()
    if token is not None:
        place = model.predictor.embeddings.forward
        model.predictor.embeddings.forward = lambda x, c, t, *_, **__: place(x, c, t, mask_index=token)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).cuda()

    def encode(frames):
        x = (torch.tensor(frames).cuda().permute(0, 3, 1, 2)[None].float() / 255 - mean) / std
        with torch.autocast("cuda", torch.bfloat16):
            return model(x, skip_predictor=True).last_hidden_state

    def steps(h):
        h = h.float().reshape(-1, PATCHES, h.shape[-1])
        return torch.nn.functional.layer_norm(h, h.shape[-1:])

    out: dict = {"surprise": [], "copy_error": [], "match": []}
    with torch.inference_mode():
        for i in range(0, len(clips), 2):
            w, true, guess = when[i] // 2, [], []
            for v in clips[i : i + 2]:
                true.append(steps(encode(v))[w : w + AHEAD])
                so_far = torch.stack([steps(encode(v[: 2 * (j + 1)]))[-1] for j in range(w - 4, w + AHEAD)])
                cuts, errors = [], {"surprise": [], "copy_error": []}
                for cut in CUTS:
                    n = w - cut
                    h = encode(v[: 2 * n])
                    a = torch.arange(n * PATCHES).cuda()[None]
                    b = torch.arange(n * PATCHES, (w + AHEAD) * PATCHES).cuda()[None]
                    with torch.autocast("cuda", torch.bfloat16):
                        p = model.predictor(
                            encoder_hidden_states=h, context_mask=[a], target_mask=[b]
                        ).last_hidden_state
                    p = p.float().reshape(-1, PATCHES, p.shape[-1])
                    still = np.concatenate([v[: 2 * n], np.repeat(v[2 * n - 1 : 2 * n], len(v) - 2 * n, 0)])
                    f = steps(encode(still))[n : w + AHEAD]
                    for k, x in (("surprise", p), ("copy_error", f)):
                        e = (x - so_far[4 - cut :]).abs().mean((1, 2)).cpu().numpy()
                        errors[k].append(np.concatenate([np.full(4 - cut, np.nan), e]))
                    cuts.append((p[-AHEAD:], f[-AHEAD:]))
                guess.append(cuts)
                for k, e in errors.items():
                    out[k].append(np.stack(e))
            # the 8 patches per step where the two true futures differ most
            spot = (true[0] - true[1]).abs().mean(-1).topk(8, dim=1).indices
            pick = [torch.gather(t, 1, spot[..., None].expand(-1, -1, t.shape[-1])) for t in true]
            m = np.zeros(
                (2, len(CUTS), 2, 2, 2)
            )  # clip, cut, (prediction, frozen), (all patches, those 8), (own, twin)
            for c in range(2):
                for q in range(len(CUTS)):
                    for g in range(2):
                        x = guess[c][q][g]
                        y = torch.gather(x, 1, spot[..., None].expand(-1, -1, x.shape[-1]))
                        for o in range(2):
                            t = c if o == 0 else 1 - c
                            m[c, q, g, :, o] = (x - true[t]).abs().mean().item(), (y - pick[t]).abs().mean().item()
            out["match"].append(m)
            if i % 100 == 0:
                print(i, "of", len(clips), np.round(m[0, 0, :, 1], 3).tolist(), flush=True)
    buf = io.BytesIO()
    np.savez(buf, **{k: np.stack(x) for k, x in out.items()})
    return buf.getvalue()


def _check_cost(n_calls: int) -> None:
    worst = n_calls * TIMEOUT_MIN / 60 * L40S_USD_PER_H * OVERHEAD
    if worst > CAP_USD:
        raise SystemExit(f"refused: worst case ${worst:.2f} for {n_calls} calls > cap ${CAP_USD}")
    print(f"worst case ${worst:.2f} for {n_calls} calls (cap ${CAP_USD})", flush=True)


@app.local_entrypoint()
def main(src: str, parts: str, follow: bool = False, tokens: str = ""):
    """tokens (follow-up only, Amendment A4): e.g. "1,0" runs the follow-up once per token into g_<part>_m<token>.npz;
    empty keeps the first behaviour (library default) and writes g_<part>.npz."""
    if follow:
        video = (Path(src) / f"c_{parts}.npz").read_bytes()
        if not tokens:
            _check_cost(1)
            (Path(src) / f"g_{parts}.npz").write_bytes(follow_up.remote(video))
            return print("saved follow-up")
        toks = [int(t) for t in tokens.split(",")]
        _check_cost(len(toks))
        for t, got in zip(toks, follow_up.starmap([(video, t) for t in toks]), strict=True):
            (Path(src) / f"g_{parts}_m{t}.npz").write_bytes(got)
            print("saved follow-up, token", t, flush=True)
        return None
    names = [p for p in parts.split(",") if not (Path(src) / f"f_{p}.npz").exists()]
    _check_cost(len(names))
    clips = [(Path(src) / f"c_{p}.npz").read_bytes() for p in names]
    for p, got in zip(names, run.map(clips), strict=True):
        (Path(src) / f"f_{p}.npz").write_bytes(got)
        print("saved", p, flush=True)
