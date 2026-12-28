"""Models and training loops for vjepa-decoder (N3). Pure PyTorch, so it runs on a laptop CPU for tests and on Modal.

Decoder  per tubelet: 256 V-JEPA 2 tokens (1,024 dims) -> 2 frames x (RGB + ball-mask logit) at 64 x 64
Locator  the ruler: a fully convolutional ball finder trained on real frames only (heatmap + soft-argmax)

Coordinates: (u, v) = (column, row) in continuous pixels at 64 x 64, pixel j spanning [j, j + 1), so its centre is
j + 0.5. This matches Ep 5's `camera.project` divided by 4.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RES = 64


# =====================================================================================================================
# Models
# =====================================================================================================================


def _conv_block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1),
        nn.GroupNorm(8, o),
        nn.GELU(),
    )


class Decoder(nn.Module):
    """Tokens of one tubelet (B, 256, D_in) + tubelet index (B,) -> rgb (B, 2, 3, 64, 64) in [0, 1], mask logits
    (B, 2, 64, 64)."""

    def __init__(self, d_in: int = 1024, d: int = 384, layers: int = 4, heads: int = 6, n_tub: int = 8):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.pos = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        self.tub = nn.Embedding(n_tub, d)
        layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.c1, self.c2, self.c3 = _conv_block(d, 256), _conv_block(256, 128), _conv_block(128, 64)
        self.out = nn.Conv2d(64, 8, 3, padding=1)

    def forward(self, tok: torch.Tensor, t: torch.Tensor):
        x = self.inp(tok.float()) + self.pos + self.tub(t)[:, None]
        x = self.norm(self.tf(x))
        x = x.transpose(1, 2).reshape(x.shape[0], -1, 16, 16)
        x = self.c1(x)
        x = self.c2(F.interpolate(x, scale_factor=2, mode="nearest"))
        x = self.c3(F.interpolate(x, scale_factor=2, mode="nearest"))
        y = self.out(x).reshape(x.shape[0], 2, 4, RES, RES)
        return torch.sigmoid(y[:, :, :3].float()), y[:, :, 3].float()


class Locator(nn.Module):
    """Frames (B, 3, 64, 64) in [0, 1] -> heatmap logits (B, 64, 64). Dilated convolutions keep full resolution;
    the receptive field (about 35 px) covers the ball and its surroundings."""

    def __init__(self, w: int = 48):
        super().__init__()
        layers, c = [], 3
        for dil in (1, 1, 2, 4, 8, 1):
            layers += [nn.Conv2d(c, w, 3, padding=dil, dilation=dil), nn.GroupNorm(8, w), nn.GELU()]
            c = w
        layers.append(nn.Conv2d(w, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, 0]


_GRID: dict = {}


def _grid(device):
    key = str(device)
    if key not in _GRID:
        c = torch.arange(RES, device=device, dtype=torch.float32) + 0.5
        _GRID[key] = (c[None, :].expand(RES, RES), c[:, None].expand(RES, RES))  # u (columns), v (rows)
    return _GRID[key]


def soft_argmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 64, 64) logits -> ((B, 2) expected (u, v), (B,) peak probability)."""
    p = torch.softmax(logits.flatten(1).float(), 1).reshape(logits.shape)
    gu, gv = _grid(logits.device)
    uv = torch.stack([(p * gu).sum((1, 2)), (p * gv).sum((1, 2))], 1)
    return uv, p.flatten(1).max(1).values


def mask_centroid(mask_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 64, 64) mask logits -> ((B, 2) mask-weighted centroid (u, v), (B,) mask area in px)."""
    m = torch.sigmoid(mask_logits.float())
    area = m.sum((1, 2))
    gu, gv = _grid(mask_logits.device)
    uv = torch.stack([(m * gu).sum((1, 2)), (m * gv).sum((1, 2))], 1) / area.clamp_min(1e-6)[:, None]
    return uv, area


def heat_target(uv: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    gu, gv = _grid(uv.device)
    d2 = (gu[None] - uv[:, 0, None, None]) ** 2 + (gv[None] - uv[:, 1, None, None]) ** 2
    h = torch.exp(-d2 / (2 * sigma**2))
    return h / h.sum((1, 2), keepdim=True)


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-sample Gaussian blur of (B, C, H, W) with sigma (B,) in px."""
    k = 7
    r = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    s = sigma.clamp_min(1e-3)[:, None]
    w = torch.exp(-(r[None] ** 2) / (2 * s**2))
    w = w / w.sum(1, keepdim=True)  # (B, k)
    xp = F.pad(x, (k // 2, k // 2, k // 2, k // 2), mode="replicate")
    cols = xp.unfold(3, k, 1)  # (B, C, H+k-1, W, k)
    x1 = (cols * w[:, None, None, None, :]).sum(-1)
    rows = x1.unfold(2, k, 1)  # (B, C, H, W, k)
    return (rows * w[:, None, None, None, :]).sum(-1)


# =====================================================================================================================
# Training
# =====================================================================================================================


def _cosine(step: int, total: int, lr: float, warm: int = 200) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def decoder_loss(rgb, mlog, y, m):
    """rgb, y (B, 2, 3, 64, 64) in [0, 1]; mlog (B, 2, 64, 64) logits; m (B, 2, 64, 64) cover in [0, 1]."""
    w = F.max_pool2d(m.flatten(0, 1)[:, None], 5, 1, 2)[:, 0].reshape(m.shape)
    w = (w > 0).float()
    err = (rgb - y).abs()
    l_all = err.mean()
    l_ball = (err * w[:, :, None]).sum() / (3 * w.sum()).clamp_min(1.0)
    l_mask = F.binary_cross_entropy_with_logits(mlog, m)
    return l_all + 5 * l_ball + l_mask, (l_all.item(), l_ball.item(), l_mask.item())


def train_decoder(
    tokens: torch.Tensor,
    tub_ids: list[int],
    frames: torch.Tensor,
    masks: torch.Tensor,
    tr: np.ndarray,
    dv: np.ndarray,
    epochs: int = 30,
    batch: int = 64,
    lr: float = 3e-4,
    seed: int = 0,
    log=print,
):
    """tokens (N, n_tub, 256, D) on the device (half); tub_ids: the absolute tubelet index of each slot (0-7);
    frames (N, 16, 64, 64, 3) uint8; masks (N, 16, 64, 64) uint8 (cover x 255). tr, dv: clip indices.
    Returns the best-on-dev model and its history."""
    dev = tokens.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Decoder(d_in=tokens.shape[-1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n_slot = len(tub_ids)
    tub = torch.as_tensor(tub_ids, device=dev)

    def batch_of(ci: np.ndarray, si: np.ndarray):
        c = torch.as_tensor(ci, device=dev)
        s = torch.as_tensor(si, device=dev)
        tok = tokens[c, s]
        t = tub[s]
        fi = (2 * t)[:, None] + torch.arange(2, device=dev)[None]
        y = frames[c[:, None], fi].permute(0, 1, 4, 2, 3).float() / 255.0
        m = masks[c[:, None], fi].float() / 255.0
        return tok, t, y, m

    pairs_tr = np.array([(c, s) for c in tr for s in range(n_slot)])
    pairs_dv = np.array([(c, s) for c in dv for s in range(n_slot)])
    steps_per = math.ceil(len(pairs_tr) / batch)
    total = epochs * steps_per
    best, best_state, hist, step = float("inf"), None, [], 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(pairs_tr))
        for i in range(steps_per):
            b = pairs_tr[perm[i * batch : (i + 1) * batch]]
            tok, t, y, m = batch_of(b[:, 0], b[:, 1])
            for g in opt.param_groups:
                g["lr"] = _cosine(step, total, lr)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                rgb, mlog = model(tok, t)
            loss, _ = decoder_loss(rgb, mlog, y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        model.eval()
        tot, n = np.zeros(4), 0
        with torch.no_grad():
            for i in range(0, len(pairs_dv), 256):
                b = pairs_dv[i : i + 256]
                tok, t, y, m = batch_of(b[:, 0], b[:, 1])
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    rgb, mlog = model(tok, t)
                loss, parts = decoder_loss(rgb, mlog, y, m)
                tot += np.array([loss.item(), *parts]) * len(b)
                n += len(b)
        dv_loss = tot / max(n, 1)
        hist.append(
            {
                "epoch": ep,
                "dev_loss": float(dv_loss[0]),
                "dev_l1": float(dv_loss[1]),
                "dev_ball_l1": float(dv_loss[2]),
                "dev_bce": float(dv_loss[3]),
                "s": round(time.time() - t0, 1),
            }
        )
        log(f"epoch {ep} dev {dv_loss.round(4).tolist()} {time.time() - t0:.0f}s")
        if dv_loss[0] < best:
            best = dv_loss[0]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), hist


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Blur (p = 0.5, sigma up to 2 px), brightness/contrast jitter and pixel noise, so the locator tolerates the
    softness of decoded frames without ever seeing one."""
    B = x.shape[0]
    dev = x.device
    sig = torch.rand(B, device=dev, generator=gen) * 2.0
    sig = torch.where(torch.rand(B, device=dev, generator=gen) < 0.5, sig, torch.zeros_like(sig))
    x = torch.where(sig[:, None, None, None] > 0, gaussian_blur(x, sig), x)
    a = 1 + (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.3
    b = (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.1
    x = (x - 0.5) * a + 0.5 + b
    x = x + torch.randn(x.shape, device=dev, generator=gen) * 0.03
    return x.clamp(0, 1)


def train_locator(
    frames: torch.Tensor,
    centres: torch.Tensor,
    tr: np.ndarray,
    dv: np.ndarray,
    epochs: int = 12,
    batch: int = 256,
    lr: float = 1e-3,
    seed: int = 0,
    log=print,
):
    """frames (N, 16, 64, 64, 3) uint8; centres (N, 16, 2) true (u, v) at 64 x 64. Trains on every frame of the train
    clips; keeps the epoch with the lowest dev error (px)."""
    dev = frames.device
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Locator().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    items_tr = np.array([(c, f) for c in tr for f in range(16)])
    steps_per = math.ceil(len(items_tr) / batch)
    total = epochs * steps_per
    best, best_state, hist, step = float("inf"), None, [], 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(items_tr))
        for i in range(steps_per):
            b = items_tr[perm[i * batch : (i + 1) * batch]]
            c, f = torch.as_tensor(b[:, 0], device=dev), torch.as_tensor(b[:, 1], device=dev)
            x = frames[c, f].permute(0, 3, 1, 2).float() / 255.0
            x = augment(x, gen)
            uv = centres[c, f].float()
            for g in opt.param_groups:
                g["lr"] = _cosine(step, total, lr)
            logits = model(x)
            tgt = heat_target(uv)
            ce = -(tgt * torch.log_softmax(logits.flatten(1), 1).reshape(tgt.shape)).sum((1, 2)).mean()
            pred, _ = soft_argmax(logits)
            loss = ce + 0.1 * (pred - uv).abs().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        model.eval()
        err = locate_error(model, frames, centres, dv)
        hist.append({"epoch": ep, "dev_err_px": err, "s": round(time.time() - t0, 1)})
        log(f"locator epoch {ep} dev err {err:.3f}px {time.time() - t0:.0f}s")
        if err < best:
            best = err
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), hist


@torch.no_grad()
def locate(model: Locator, x: torch.Tensor, chunk: int = 1024):
    """x (B, 3, 64, 64) float in [0, 1] -> ((B, 2) (u, v), (B,) peak probability)."""
    uvs, peaks = [], []
    for i in range(0, len(x), chunk):
        uv, pk = soft_argmax(model(x[i : i + chunk]))
        uvs.append(uv)
        peaks.append(pk)
    return torch.cat(uvs), torch.cat(peaks)


@torch.no_grad()
def locate_error(model, frames, centres, clips) -> float:
    c = torch.as_tensor(np.repeat(clips, 16), device=frames.device)
    f = torch.as_tensor(np.tile(np.arange(16), len(clips)), device=frames.device)
    x = frames[c, f].permute(0, 3, 1, 2).float() / 255.0
    uv, _ = locate(model, x)
    return float((uv - centres[c, f].float()).norm(dim=1).mean())


@torch.no_grad()
def decode_tokens(model: Decoder, tok: torch.Tensor, tub_ids: list[int], chunk: int = 128):
    """tok (B, n_tub, 256, D) -> rgb (B, 2 n_tub, 3, 64, 64), mask logits (B, 2 n_tub, 64, 64)."""
    B, n = tok.shape[:2]
    flat = tok.reshape(B * n, 256, -1)
    t = torch.as_tensor(tub_ids, device=tok.device).repeat(B)
    rgbs, ms = [], []
    for i in range(0, len(flat), chunk):
        with torch.autocast(tok.device.type, dtype=torch.bfloat16, enabled=tok.device.type == "cuda"):
            r, m = model(flat[i : i + chunk], t[i : i + chunk])
        rgbs.append(r.float())
        ms.append(m.float())
    rgb = torch.cat(rgbs).reshape(B, n * 2, 3, RES, RES)
    mm = torch.cat(ms).reshape(B, n * 2, RES, RES)
    return rgb, mm


def positions(loc: Locator, rgb: torch.Tensor, mlog: torch.Tensor) -> dict:
    """rgb (B, T, 3, 64, 64), mlog (B, T, 64, 64) -> locator and mask-centroid positions (B, T, 2), peak, area."""
    B, T = rgb.shape[:2]
    uv, peak = locate(loc, rgb.reshape(B * T, 3, RES, RES))
    muv, area = mask_centroid(mlog.reshape(B * T, RES, RES))
    return {
        "loc": uv.reshape(B, T, 2),
        "peak": peak.reshape(B, T),
        "mask": muv.reshape(B, T, 2),
        "area": area.reshape(B, T),
    }
