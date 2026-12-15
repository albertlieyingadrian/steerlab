"""
Block-sparse featurizers (BSF) and TopK SAEs on activations, scored against labels. Reusable: fit, encode, score.

Wraps the authors' released code (`goodfire-ai/block-sparse-featurizer`, commit 219f121, MIT; `pip install
"bsf @ git+https://github.com/goodfire-ai/block-sparse-featurizer@219f121ea82d2b19200d1dac918396e6058d7eb9"`).
Named bsfkit, not bsf, so it does not shadow that package.

    prep = Prep.fit(X_train)                        centre on the train mean, scale to mean squared norm d (README)
    model = fit(prep(X_train), group_size=8, ...)   VanillaBSF (block TopK); group_size=1 is a TopK SAE
    r2 = recon_r2(model, prep(X_dev))
    codes = encode(model, prep(X))                  (N, n_groups, group_size)
    pooled = pool_rows(codes, row_of_token, n_rows) mean code per row (e.g. per object per tubelet)
    table = score_units(pooled, labels, split, clip, groups, ...)   ridge per unit, R² on test, CIs

A *unit* is one block (BSF) or one latent (SAE). Scoring follows PREREG.md: per unit and label, a ridge readout
(standardised features, alpha picked on dev) fit on train rows and scored on test rows; the label best on dev per group
is compared on test, with 95% intervals from resampling test clips.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALPHAS = np.logspace(-3, 3, 13)


@dataclass
class Prep:
    mean: np.ndarray
    scale: float

    @classmethod
    def fit(cls, X: np.ndarray) -> Prep:
        X = np.asarray(X, dtype=np.float32)
        mu = X.mean(0)
        sq = ((X - mu) ** 2).sum(1).mean()
        return cls(mu, float(np.sqrt(X.shape[1] / sq)))

    def __call__(self, X):
        return (np.asarray(X, dtype=np.float32) - self.mean) * self.scale


def fit(
    X,
    *,
    n_groups: int = 256,
    group_size: int = 8,
    l0: int = 16,
    seed: int = 0,
    epochs: int = 40,
    device: str | None = None,
):
    """Train a VanillaBSF with the repo's trainer and defaults. group_size=1 with l0=k gives a TopK SAE."""
    import bsf
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = bsf.VanillaBSF(d=X.shape[1], n_groups=n_groups, group_size=group_size, l0=l0)
    bsf.train(model, X, epochs=epochs, device=device, batch_size=min(2048, len(X)))
    return model.eval()


def _batches(model, X, fn, bs=8192):
    import torch

    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(fn(torch.as_tensor(X[i : i + bs], dtype=torch.float32, device=dev)))
    return out


def recon_r2(model, X) -> float:
    """Fraction of variance explained on X (the repo's definition, accumulated over batches)."""
    X = np.asarray(X, dtype=np.float32)
    res = sum(float(((x - model(x)[0]) ** 2).sum()) for x in _batches(model, X, lambda x: x))
    tot = float(((X - X.mean(0)) ** 2).sum())
    return 1 - res / tot


def encode(model, X) -> np.ndarray:
    """(N, n_groups, group_size) float32 codes."""
    return np.concatenate([z.cpu().numpy() for z in _batches(model, np.asarray(X, np.float32), model.encode)])


def pool_rows(codes: np.ndarray, row_of_token: np.ndarray, n_rows: int) -> np.ndarray:
    """Mean code over the tokens of each row: (n_rows, n_groups, group_size)."""
    out = np.zeros((n_rows, *codes.shape[1:]), np.float64)
    np.add.at(out, row_of_token, codes)
    cnt = np.bincount(row_of_token, minlength=n_rows).astype(float)
    return (out / np.maximum(cnt, 1)[:, None, None]).astype(np.float32)


def firing_rate(codes: np.ndarray) -> np.ndarray:
    """Share of tokens on which each unit is active (block norm > 1e-6)."""
    return (np.linalg.norm(codes, axis=-1) > 1e-6).mean(0)


# --- ridge per unit, vectorised over units -----------------------------------------------------------------------


def _ridge_units(F_tr, y_tr, F_ev, alphas=ALPHAS):
    """F_* (units, rows, k), standardised on train; y_tr (rows,). Returns predictions (alphas, units, rows_ev)."""
    mu, sd = F_tr.mean(1, keepdims=True), F_tr.std(1, keepdims=True) + 1e-8
    A, B = (F_tr - mu) / sd, (F_ev - mu) / sd
    ym = y_tr.mean()
    G = np.einsum("urk,url->ukl", A, A)  # (units, k, k)
    b = np.einsum("urk,r->uk", A, y_tr - ym)  # (units, k)
    k = A.shape[2]
    preds = []
    for a in alphas:
        w = np.linalg.solve(G + a * np.eye(k)[None], b[..., None])[..., 0]
        preds.append(np.einsum("urk,uk->ur", B, w) + ym)
    return np.stack(preds)


def r2_rows(y, pred, axis=-1):
    y = np.asarray(y, float)
    return 1 - ((pred - y) ** 2).sum(axis) / ((y - y.mean()) ** 2).sum()


def label_r2(F, labels: dict, split: np.ndarray):
    """For every unit and label: dev R² at the best alpha, test R² at that alpha, and the test predictions.

    F (units, rows, k). labels {name: (rows,) or (rows, c)}: a 2-D label (one-hot, or cos/sin) is fit column by column
    and its R² is the mean over columns."""
    tr, dv, te = (split == "train"), (split == "dev"), (split == "test")
    out = {}
    for name, y in labels.items():
        Y = np.asarray(y, float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        devs, tests, preds = [], [], []
        for c in range(Y.shape[1]):
            p_dev = _ridge_units(F[:, tr], Y[tr, c], F[:, dv])
            r_dev = np.stack([r2_rows(Y[dv, c], p) for p in p_dev])  # (alphas, units)
            best = r_dev.argmax(0)
            p_te = _ridge_units(F[:, tr], Y[tr, c], F[:, te])  # (alphas, units, n_te)
            pt = p_te[best, np.arange(F.shape[0])]
            devs.append(r_dev.max(0))
            tests.append(r2_rows(Y[te, c], pt))
            preds.append(pt)
        out[name] = {"dev": np.mean(devs, 0), "test": np.mean(tests, 0), "pred": preds, "y": Y[te]}
    return out


def boot_r2_diff(res: dict, a_names: list, b_names: list, clip_te: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Per unit: test R² of the label best on dev among `a_names` minus the same for `b_names`, with a 95% interval
    from resampling test clips. Returns (point (units,), lo, hi, best_a index (units,), best_b index (units,))."""
    n_units = len(res[a_names[0]]["dev"])
    ba = np.stack([res[n]["dev"] for n in a_names]).argmax(0)
    bb = np.stack([res[n]["dev"] for n in b_names]).argmax(0)
    clips, inv = np.unique(clip_te, return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(clips), np.ones(len(clips)) / len(clips), size=n_boot)  # (boot, clips)
    W = counts[:, inv].astype(float)  # (boot, rows)
    sw = W.sum(1, keepdims=True)

    def boot_r2(name, units):
        r = res[name]
        vals = []
        for c, pred in enumerate(r["pred"]):
            y = r["y"][:, c]
            ybar = (W @ y)[:, None] / sw
            sst = (W @ (y**2))[:, None] - sw * ybar**2
            sse = W @ ((pred[units] - y[None]) ** 2).T  # (boot, u)
            vals.append(1 - sse / sst)
        return np.mean(vals, 0)

    point = np.array([res[a_names[ba[u]]]["test"][u] - res[b_names[bb[u]]]["test"][u] for u in range(n_units)])
    diffs = np.zeros((n_boot, n_units))
    for i, n in enumerate(a_names):
        units = np.flatnonzero(ba == i)
        if units.size:
            diffs[:, units] += boot_r2(n, units)
    for i, n in enumerate(b_names):
        units = np.flatnonzero(bb == i)
        if units.size:
            diffs[:, units] -= boot_r2(n, units)
    return point, np.percentile(diffs, 2.5, 0), np.percentile(diffs, 97.5, 0), ba, bb


def score_units(
    pooled: np.ndarray,
    labels: dict,
    split: np.ndarray,
    clip: np.ndarray,
    groups: dict,
    physics: list,
    shortcut: list,
    active: np.ndarray,
    margin: float = 0.10,
) -> dict:
    """The PREREG W1 table for one dictionary. pooled (rows, units, k); `groups` maps label -> category."""
    F = np.transpose(pooled, (1, 0, 2)).astype(np.float64)
    res = label_r2(F, labels, split)
    te = split == "test"
    point, lo, hi, ba, bb = boot_r2_diff(res, physics, shortcut, clip[te])
    names = list(labels)
    best_any = np.stack([res[n]["dev"] for n in names]).argmax(0)
    is_phys = (point >= margin) & active
    return {
        "labels": names,
        "dev_r2": {n: res[n]["dev"].round(4).tolist() for n in names},
        "test_r2": {n: res[n]["test"].round(4).tolist() for n in names},
        "phys_minus_short": point.round(4).tolist(),
        "ci_lo": lo.round(4).tolist(),
        "ci_hi": hi.round(4).tolist(),
        "best_physics": [physics[i] for i in ba],
        "best_shortcut": [shortcut[i] for i in bb],
        "best_label": [names[i] for i in best_any],
        "category": [groups[names[i]] for i in best_any],
        "active": active.tolist(),
        "n_active": int(active.sum()),
        "n_physics": int(is_phys.sum()),
        "n_physics_ci": int(((lo > margin) & active).sum()),
    }
