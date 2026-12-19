"""Exploratory (Amendment Z2): per-patch direction with the paper's style of probe.

Trains all patches and settings side by side.
"""

import json
import time

import numpy as np
import torch

from run import OUT, RESULTS, capture_readouts, folds, load_vjepa, to_pixels

LAYERS, PATCHES = list(range(14)), np.array([r * 16 + c for r in range(1, 16, 2) for c in range(1, 16, 2)])
GRID = [(lr, wd) for lr in (1e-4, 3e-4, 1e-3, 3e-3, 5e-3) for wd in (0.01, 0.1, 0.4, 0.8)]
t0 = time.time()
z = np.load(OUT / "paper_like.npz")
theta = z["theta"]
cache = OUT / "paper_like_patches64.npy"
if cache.exists():
    F = np.load(cache)
else:
    model, proc, _ = load_vjepa()
    F = np.stack(
        [
            capture_readouts(model, to_pixels(proc, c))["patches"][LAYERS][:, PATCHES].astype(np.float32)
            for c in z["rgb"]
        ],
        2,
    )
    np.save(cache, F)  # layers x patches x clips x dim
    del model
print(F.shape, f"{time.time() - t0:.0f} s", flush=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
D = torch.tensor(np.stack([np.cos(theta), np.sin(theta)], 1), dtype=torch.float32, device=dev)
lr = torch.tensor([g[0] for g in GRID], device=dev).view(-1, 1, 1, 1)
wd = torch.tensor([g[1] for g in GRID], device=dev).view(-1, 1, 1, 1)
out = {}
for zscore in (False, True):
    share, med = [], []
    for la in range(len(LAYERS)):
        X = torch.tensor(F[la], device=dev)  # patches x clips x dim
        pred = torch.zeros(len(GRID), len(PATCHES), len(theta), 2, device=dev)
        for tr, te in folds(len(theta)):
            A, B, Y = X[:, tr], X[:, te], D[tr]
            if zscore:
                mu, sd = A.mean(1, keepdim=True), A.std(1, keepdim=True) + 1e-6
                A, B = (A - mu) / sd, (B - mu) / sd
            A, B = (torch.cat([M, torch.ones_like(M[..., :1])], -1) for M in (A, B))
            W = torch.zeros(len(GRID), len(PATCHES), A.shape[-1], 2, device=dev)
            m, v, step = torch.zeros_like(W), torch.zeros_like(W), 0
            g = torch.Generator().manual_seed(0)
            for _ in range(100):
                for ix in torch.randperm(len(tr), generator=g).split(32):
                    a = A[:, ix.to(dev)]
                    grad = a.transpose(1, 2) @ (a @ W - Y[ix.to(dev)]) / len(ix)
                    step += 1
                    m = 0.9 * m + 0.1 * grad
                    v = 0.999 * v + 0.001 * grad**2
                    W = W - lr * (m / (1 - 0.9**step) / ((v / (1 - 0.999**step)).sqrt() + 1e-8) + wd * W)
            pred[:, :, te] = B @ W
        r2 = 1 - ((pred - D) ** 2).sum((2, 3)) / ((D - D.mean(0)) ** 2).sum()
        best = r2.max(0).values.cpu().numpy()  # best setting per patch, as the paper picks on validation
        share.append(float((best > 0.5).mean()))
        med.append(float(np.median(best)))
        print(
            "z-scored" if zscore else "raw",
            LAYERS[la],
            f"share {share[-1]:.2f} median {med[-1]:.2f}  {time.time() - t0:.0f} s",
            flush=True,
        )
    out["zscored" if zscore else "raw"] = {"layers": LAYERS, "patches_above_half": share, "median_r2": med}
    (RESULTS / "adam_probe.json").write_text(json.dumps(out, indent=1) + "\n")
