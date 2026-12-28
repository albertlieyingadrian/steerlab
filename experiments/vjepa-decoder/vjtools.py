"""V-JEPA 2 helpers for vjepa-decoder, copied unchanged from Ep 5 (`experiments/vjepa-physics-features/modal_app.py`,
section "V-JEPA 2 helpers") so edits are re-run exactly as Ep 5 ran them. Runs inside the Modal GPU image."""

from __future__ import annotations

VOL = "/vol"
N1 = f"{VOL}/n1"
VJEPA_L = "facebook/vjepa2-vitl-fpc64-256"
GRID, PATCH, TUBELET, N_CTX = 16, 16, 2, 1024


def load_model(tag: str = "vitl"):
    import torch
    from transformers import AutoConfig, AutoModel, AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(VJEPA_L)
    if tag.endswith("random"):
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(VJEPA_L), dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(VJEPA_L, dtype=torch.float32)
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

    z = np.load(f"{N1}/clips/{cid}.npz")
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

    mask_index=None keeps Ep 5's call unchanged: transformers 5.22.2 then uses the predictor's mask token 1, which is
    all zeros in the checkpoint (only token 0 is trained; found by the G0 study). mask_index=0 uses the trained token,
    routed through the way G0 does it."""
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


def target_latents(model, pixels):
    """(B, 1024, D): layer-normed full-clip encoder output, tokens 1024-2047 (what the predictor should say)."""
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        h = model(pixels, skip_predictor=True).last_hidden_state[:, N_CTX:]
        return F.layer_norm(h, (h.shape[-1],))


