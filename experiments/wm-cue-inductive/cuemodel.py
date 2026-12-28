"""
The W3 world model: Episode 1's tiny GPT with three extra input numbers per frame, one colour bit per ball.

Input per frame: 6 positions + 3 colour bits = 9 numbers. Output: the 6 next positions, exactly as in Episode 1
(x̂_{t+1} = x_t + DT · head(h_t)). Everything else (blocks, sizes, optimiser, schedule, epochs) is Episode 1's model.
The cued and clean twins differ only in the colour bits they were trained on.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn

import worldmodel as wm

N_IN = 9


class CueWorldModel(wm.WorldModel):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.embed = nn.Linear(N_IN, kw.get("d_model", 128))
        self.config["n_in"] = N_IN

    def forward(self, x):
        """x: [B, T, 9] = positions (6) then colour bits (3). Returns (next positions [B, T, 6], None)."""
        T = x.shape[1]
        pos, col = x[..., :6], x[..., 6:]
        h = self.embed(torch.cat([(pos - 0.5) / 0.3, col], dim=-1)) + self.pos[:T]
        for block in self.layers:
            h = block(h)
        h = self.ln_f(h)
        return pos + wm.DT * self.head(h), None

    def hidden(self, x):
        """Residual stream at every site: list of 5 tensors [B, T, d] (embed, blocks 0..3)."""
        T = x.shape[1]
        pos, col = x[..., :6], x[..., 6:]
        h = self.embed(torch.cat([(pos - 0.5) / 0.3, col], dim=-1)) + self.pos[:T]
        out = [h]
        for block in self.layers:
            h = block(h)
            out.append(h)
        return out


def build(config, seed):
    torch.manual_seed(seed)
    return CueWorldModel(**config)


def inputs(positions, cols) -> np.ndarray:
    """positions [E, 64, 3, 2], cols [E, 64, 3] -> float32 [E, 64, 9]."""
    E, T = positions.shape[:2]
    return np.concatenate([positions.reshape(E, T, 6), cols], axis=-1).astype(np.float32)


def train(
    model,
    X,
    *,
    val_X=None,
    epochs=40,
    batch=128,
    lr=1e-3,
    weight_decay=0.01,
    warmup=200,
    seed=0,
    device="cpu",
    log_every=5,
):
    """Episode 1's recipe (AdamW, warmup + cosine, clip 1.0, next-frame step loss) on [E, 64, 9] inputs."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model.to(device).train()
    X = torch.from_numpy(X).to(device)
    steps_per_epoch = math.ceil(len(X) / batch)
    total = epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    curve = {"epoch": [], "train_loss": [], "val_next_loss": [], "seconds": []}
    started = time.monotonic()
    for epoch in range(epochs):
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        running = 0.0
        for s in range(steps_per_epoch):
            x = X[order[s * batch : (s + 1) * batch]]
            pred, _ = model(x[:, :-1])
            loss = wm.step_loss(pred, x[:, 1:, :6])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        val = float(step_mse(predict(model, val_X, device), val_X).mean()) if val_X is not None else None
        model.train()
        curve["epoch"].append(epoch + 1)
        curve["train_loss"].append(running / steps_per_epoch)
        curve["val_next_loss"].append(val)
        curve["seconds"].append(round(time.monotonic() - started, 1))
        if log_every and (epoch + 1) % log_every == 0:
            print(
                f"   epoch {epoch + 1:>2}/{epochs}: train {curve['train_loss'][-1]:.2e}, val {val:.2e} "
                f"({curve['seconds'][-1]:.0f} s)",
                flush=True,
            )
    model.eval()
    curve["device"] = str(device)
    curve["wall_seconds"] = round(time.monotonic() - started, 1)
    return curve


@torch.no_grad()
def predict(model, X, device, batch=512) -> np.ndarray:
    """X [E, 64, 9] -> predicted next positions [E, 63, 6] (guess for frames 1..63 from frames 0..62)."""
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        pred, _ = model(torch.from_numpy(X[s : s + batch, :-1]).to(device))
        out.append(pred.float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def step_mse(pred, X) -> np.ndarray:
    """[E, 62] squared step error (velocity units) for prediction frames t = 1..62, as Episode 1's step_mse."""
    err = (pred[:, 1:] - X[:, 2:, :6].astype(np.float64)) / wm.DT
    return (err**2).mean(axis=2)


def save(model, path, extra=None):
    torch.save({"config": model.config, "state_dict": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = {k: v for k, v in saved["config"].items() if k != "n_in"}
    m = CueWorldModel(**cfg)
    m.load_state_dict(saved["state_dict"])
    return m.to(device).eval()
