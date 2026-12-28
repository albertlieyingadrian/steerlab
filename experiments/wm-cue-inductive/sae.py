"""
A TopK sparse autoencoder, written by hand. A parts list for the residual stream.

Copied unchanged (code identical; only this docstring edited) from the base 2D world-model project, the same
project whose simulator and model sit in experiments/world-model-physics/part18/.

An SAE rewrites each 128-number activation h as a sum of a few "parts" chosen from a dictionary of 1,024:

    pre  = (h − b_dec) W_enc + b_enc          a score for every one of the 1,024 parts
    z    = keep the 16 biggest scores, ReLU them, zero the rest      (TopK, k = 16)
    ĥ    = z W_dec + b_dec                    the rebuilt activation: 16 decoder rows, weighted, plus a bias

Training minimises |h − ĥ|². Each decoder row is kept at unit length, so a part's size lives in z, not in its
direction. A part that some input always switches on and nothing else does is a candidate "feature".

    TopKSAE(d, m, k)        the model
    train_sae(acts, ...)    Adam on mini-batches of activations; returns the SAE and a per-epoch log
    fvu(sae, x)             fraction of variance unexplained: 0 is perfect, 1 is no better than the mean
    encode_all(sae, x)      dense codes for many rows, in batches
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, d: int, m: int = 1024, k: int = 16):
        super().__init__()
        self.d, self.m, self.k = d, m, k
        dec = torch.randn(m, d)
        dec = dec / dec.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(dec)
        self.W_enc = nn.Parameter(dec.T.clone())  # start each encoder column on its decoder row
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, h):
        pre = (h - self.b_dec) @ self.W_enc + self.b_enc
        vals, idx = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, idx, torch.relu(vals))

    def decode(self, z):
        return z @ self.W_dec + self.b_dec

    def forward(self, h):
        z = self.encode(h)
        return self.decode(z), z

    @torch.no_grad()
    def normalise_decoder(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True)


def train_sae(acts, *, m=1024, k=16, epochs=10, batch=4096, lr=5e-4, seed=0, device="cpu", held_out=None):
    """acts: numpy [N, d] float32. Returns (sae, log). b_dec starts at the data mean."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.as_tensor(acts, dtype=torch.float32, device=device)
    sae = TopKSAE(X.shape[1], m, k).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(X.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    log = {"epoch": [], "train_sq_err": [], "held_out_fvu": [], "seconds": []}
    started = time.monotonic()
    for epoch in range(epochs):
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        total = 0.0
        for s in range(0, len(X), batch):
            x = X[order[s : s + batch]]
            recon, _ = sae(x)
            loss = ((recon - x) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae.normalise_decoder()
            total += loss.item() * len(x)
        log["epoch"].append(epoch + 1)
        log["train_sq_err"].append(total / len(X))  # mean over frames of |h - ĥ|² (summed over the 128 numbers)
        log["held_out_fvu"].append(fvu(sae, held_out, device) if held_out is not None else None)
        log["seconds"].append(round(time.monotonic() - started, 1))
    log["device"] = str(device)
    return sae.eval(), log


@torch.no_grad()
def encode_all(sae, x, device, batch=8192) -> np.ndarray:
    out = []
    for s in range(0, len(x), batch):
        out.append(sae.encode(torch.as_tensor(x[s : s + batch], dtype=torch.float32, device=device)).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def fvu(sae, x, device, batch=8192) -> float:
    """Σ |h − ĥ|² / Σ |h − mean(h)|² over the rows of x."""
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(0)
    err, tot = 0.0, 0.0
    for s in range(0, len(x), batch):
        h = torch.as_tensor(x[s : s + batch], device=device)
        recon, _ = sae(h)
        err += float(((recon - h) ** 2).sum())
        tot += float(((h - torch.as_tensor(mean, device=device)) ** 2).sum())
    return err / tot


def save(sae, path):
    torch.save({"d": sae.d, "m": sae.m, "k": sae.k, "state_dict": sae.state_dict()}, path)


def load(path, device="cpu") -> TopKSAE:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} is missing: run 05_collision_feature/1_train_sae.py first.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    sae = TopKSAE(saved["d"], saved["m"], saved["k"])
    sae.load_state_dict(saved["state_dict"])
    return sae.to(device).eval()
