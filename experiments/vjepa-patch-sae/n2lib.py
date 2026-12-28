"""Science helpers for vjepa-patch-sae: token masks and cues, the new labels (contact, hidden-ball tokens), the
No-False-Positives stimuli and test, and AUROC with clip-resampled intervals. Pure numpy/scipy; tested in
`tests/test_n2lib.py`.

`token_cover`, `object_tokens`, `dilate` and `label_table` are copied unchanged from Episode 5's `modal_app.py`
(`experiments/vjepa-physics-features/`), which cannot be imported without building its Modal app.
"""

from __future__ import annotations

import json
import math

import numpy as np

GRID, PATCH, N_T = 16, 16, 8
FPS, GRAVITY, RESTITUTION = 15.0, 9.81, 0.75

# --- copied from Episode 5 (same behaviour) ----------------------------------------------------------------------------


def token_cover(mask16):
    """(8, 256) cover of each token: the smaller of the object's share of the patch in the tubelet's two frames."""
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
    m = tok_mask.reshape(-1, GRID, GRID)
    out = m.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= np.roll(np.roll(m, dr, 1), dc, 2) & _valid_shift(dr, dc)
    return out.reshape(tok_mask.shape)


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
MOTION_LABELS = {"vx", "vy", "vz", "speed", "direction", "pix_speed", "pix_direction"}


def load_recs(root: str, meta_tag: str = "main") -> list[dict]:
    return [json.loads(line) for fam in ("motion", "perm") for line in open(f"{root}/meta/{meta_tag}_{fam}.jsonl")]


def label_table(recs: list[dict]):
    """(clip ids, split per row, clip id per row, labels{name: array}) for every (clip, tubelet) row, clips in the
    order motion then perm, 8 rows per clip. Episode 5's function, with the records passed in."""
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


# --- per-token cues (new) -----------------------------------------------------------------------------------------------

CUE_NAMES = ["R", "G", "B", "lum_std", "dlum_in", "dlum_prev"]


def token_cues(rgb: np.ndarray) -> np.ndarray:
    """(16, 256, 256, 3) uint8 -> (8, 256, 6) float32 per-token pixel cues: mean R, G, B over the token's 2 x 16 x 16
    pixels; luminance std; mean |luminance change| between its two frames; mean |change| from the same patch in the
    previous tubelet (0 at t = 0)."""
    x = rgb.astype(np.float32)
    p = x.reshape(8, 2, GRID, PATCH, GRID, PATCH, 3)
    mean_rgb = p.mean(axis=(1, 3, 5))  # (8, 16, 16, 3)
    lum = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    L = lum.reshape(8, 2, GRID, PATCH, GRID, PATCH)
    lum_std = L.std(axis=(1, 3, 5))
    d_in = np.abs(L[:, 1] - L[:, 0]).mean(axis=(2, 4))
    Lm = L.mean(axis=1)  # (8, 16, 16, 16, 16) per-pixel tubelet mean
    d_prev = np.zeros_like(d_in)
    d_prev[1:] = np.abs(Lm[1:] - Lm[:-1]).mean(axis=(2, 4))
    out = np.concatenate([mean_rgb, lum_std[..., None], d_in[..., None], d_prev[..., None]], axis=-1)
    return out.reshape(8, GRID * GRID, len(CUE_NAMES)).astype(np.float32)


def token_position(flat_idx: np.ndarray) -> np.ndarray:
    """(t, h, w) of flat token indices 0..2047, as an (n, 3) array."""
    idx = np.asarray(flat_idx)
    return np.stack([idx // 256, (idx % 256) // GRID, idx % GRID], 1)


# --- new labels -------------------------------------------------------------------------------------------------------


def impact_times(h0: float, vz0: float, t_max: float = 16 / FPS) -> list[float]:
    """Exact impact times (s) of Episode 5's bouncing ball (same recursion as physics_scenes._bounce_heights)."""
    out, h, v, clock = [], h0, vz0, 0.0
    while True:
        disc = v * v + 2 * GRAVITY * h
        t_hit = (v + math.sqrt(max(disc, 0.0))) / GRAVITY
        if clock + t_hit >= t_max:
            return out
        clock += t_hit
        out.append(clock)
        h, v = 0.0, RESTITUTION * math.sqrt(max(disc, 0.0))
        if v < 0.05:
            return out


def contact_label(rec: dict) -> np.ndarray:
    """(8,) contact per tubelet: 1 if an impact's nearest frame is 2t or 2t+1. Zero for non-bounce clips."""
    lab = np.zeros(N_T, np.float32)
    b = rec.get("params", {}).get("bounce")
    if not b:
        return lab
    for ti in impact_times(b["h0"], b["vz0"]):
        t = int(np.floor((ti * FPS + 0.5) / 2))
        if 0 <= t < N_T:
            lab[t] = 1.0
    return lab


def contact_check(rec: dict) -> tuple[int, int]:
    """Scorer check: for each impact inside the clip, the stored per-frame vz is negative just before and positive just
    after. Returns (agreeing, checked)."""
    b = rec.get("params", {}).get("bounce")
    if not b:
        return 0, 0
    vz = np.array(rec["vel"])[:, 2]
    ok = n = 0
    for ti in impact_times(b["h0"], b["vz0"]):
        f0, f1 = int(math.floor(ti * FPS)), int(math.ceil(ti * FPS))
        if f0 == f1 or f1 > 15:
            continue
        n += 1
        ok += int(vz[f0] < 0 < vz[f1])
    return ok, n


def vertical_accel_cue(rec: dict) -> np.ndarray:
    """(8,) mean |second difference| of the projected centre's image row at the tubelet's frames (a pure pixel cue
    for a bounce)."""
    v = np.array(rec["pixels"], float)[:, 1]
    acc = np.zeros(16)
    acc[1:15] = np.abs(v[2:] - 2 * v[1:-1] + v[:-2])
    acc[0], acc[15] = acc[1], acc[14]
    return acc.reshape(8, 2).mean(1)


def hidden_token_sets(vis_cover: np.ndarray, am_cover: np.ndarray):
    """Per clip (8, 256) masks: hidden-ball tokens (amodal >= 0.5, visible < 0.1), same-position negatives (positions
    on the hidden path, at tubelets with amodal < 0.1), and visible-ball tokens (visible >= 0.5, for the label check)."""
    vis_cover = np.asarray(vis_cover, np.float32)
    am_cover = np.asarray(am_cover, np.float32)
    hidden = (am_cover >= 0.5) & (vis_cover < 0.1)
    path = hidden.any(axis=0)  # (256,)
    neg = path[None, :] & (am_cover < 0.1)
    visible = vis_cover >= 0.5
    return hidden, neg, visible


# --- No-False-Positives stimuli and test ------------------------------------------------------------------------------

NFP_RADIUS, NFP_SPAWN = 16.0, (-180.0, 436.0)
NFP_CONCEPTS = ["speed", "vx", "vy", "abs_accel"]


def nfp_clip(i: int):
    """One NFP stimulus (PREREG): returns rgb (16, 256, 256, 3) uint8, centres (16, 2) as (x, y) px, per-tubelet
    concepts (8, 4) [speed, vx, vy, |a|] in px/frame, and the tubelet centre (8, 2)."""
    rng = np.random.default_rng(10_000 + i)
    s0, s1 = rng.uniform(2, 8), rng.uniform(-3, 3)
    th0, om = rng.uniform(0, 2 * np.pi), rng.uniform(-0.15, 0.15)
    p0 = rng.uniform(NFP_SPAWN[0], NFP_SPAWN[1], size=2)
    f = np.arange(16)
    s = np.clip(s0 + s1 * (f - 7.5) / 7.5, 0, None)
    th = th0 + om * f
    v = np.stack([s * np.cos(th), s * np.sin(th)], 1)  # velocity from frame f to f+1
    centres = np.zeros((16, 2))
    centres[0] = p0
    for k in range(1, 16):
        centres[k] = centres[k - 1] + v[k - 1]
    yy, xx = np.mgrid[0:256, 0:256]
    rgb = np.full((16, 256, 256, 3), 128, np.uint8)
    for k in range(16):
        inside = (xx - centres[k, 0]) ** 2 + (yy - centres[k, 1]) ** 2 <= NFP_RADIUS**2
        rgb[k][inside] = 255
    acc = np.zeros(16)
    acc[1:] = np.linalg.norm(v[1:] - v[:-1], axis=1)
    acc[0] = acc[1]
    conc = np.stack([s, v[:, 0], v[:, 1], acc], 1).reshape(8, 2, 4).mean(1)
    tc = centres.reshape(8, 2, 2).mean(1)
    return rgb, centres, conc, tc


def nfp_token(tc: np.ndarray, lo: float = 8.0, hi: float = 248.0):
    """Tubelet centres (8, 2) -> (on-screen (8,), flat token index (8,), -1 when off screen)."""
    on = (tc[:, 0] >= lo) & (tc[:, 0] < hi) & (tc[:, 1] >= lo) & (tc[:, 1] < hi)
    t = np.arange(8)
    h = np.clip((tc[:, 1] // PATCH).astype(int), 0, 15)
    w = np.clip((tc[:, 0] // PATCH).astype(int), 0, 15)
    idx = np.where(on, t * 256 + h * GRID + w, -1)
    return on, idx


def nfp_test(psi: np.ndarray, tau: np.ndarray, chunk: int = 512):
    """psi (C, 8, U) activations (already 0 off screen); tau (C, 8, K) concept profiles. Per clip the within-clip
    covariance over the 8 tubelets; one-sample t-test over clips. Returns t (U, K) and two-sided p (U, K)."""
    from scipy import stats

    C, T, U = psi.shape
    tc = tau - tau.mean(1, keepdims=True)  # (C, T, K)
    ts, ps = [], []
    for i in range(0, U, chunk):
        x = psi[:, :, i : i + chunk].astype(np.float64)
        xc = x - x.mean(1, keepdims=True)
        cov = np.einsum("ctu,ctk->cuk", xc, tc) / T  # (C, u, K)
        m, sd = cov.mean(0), cov.std(0, ddof=1)
        t = np.where(sd > 0, m / np.maximum(sd, 1e-300) * np.sqrt(C), 0.0)
        ts.append(t)
        ps.append(2 * stats.t.sf(np.abs(t), df=C - 1))
    return np.concatenate(ts), np.concatenate(ps)


# --- AUROC with clip-resampled intervals --------------------------------------------------------------------------------


def auroc_columns(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """AUROC of every column of `scores` (n, U) for binary y (n,), ties counted half (Mann-Whitney)."""
    from scipy.stats import rankdata

    y = np.asarray(y, bool)
    s = scores if scores.ndim == 2 else scores[:, None]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(s.shape[1], np.nan)
    r = rankdata(s, axis=0)
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def auroc_boot(score: np.ndarray, y: np.ndarray, clip: np.ndarray, n_boot: int = 2000, seed: int = 0, chunk: int = 200):
    """Point AUROC and a 95% interval from resampling clips (weights = how often each clip is drawn)."""
    from scipy import sparse

    score = np.asarray(score, float)
    y = np.asarray(y, bool)
    point = float(auroc_columns(score[:, None], y)[0])
    uniq, inv = np.unique(score, return_inverse=True)
    G = sparse.csr_matrix((np.ones(len(score)), (np.arange(len(score)), inv)), shape=(len(score), len(uniq)))
    clips, cinv = np.unique(clip, return_inverse=True)
    rng = np.random.default_rng(seed)
    vals = []
    for b0 in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - b0)
        counts = rng.multinomial(len(clips), np.ones(len(clips)) / len(clips), size=nb)  # (nb, clips)
        W = counts[:, cinv].astype(float)  # (nb, n)
        Wp = np.asarray((sparse.csr_matrix(W * y) @ G).todense())
        Wn = np.asarray((sparse.csr_matrix(W * ~y) @ G).todense())
        cum_n = np.cumsum(Wn, 1) - Wn
        num = (Wp * (cum_n + 0.5 * Wn)).sum(1)
        den = Wp.sum(1) * Wn.sum(1)
        vals.append(np.where(den > 0, num / np.maximum(den, 1e-12), np.nan))
    vals = np.concatenate(vals)
    return point, float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def oriented_best(dev_auc: np.ndarray):
    """Direction-free selection: for each unit max(AUC, 1 - AUC) on dev; the best unit, its sign (+1 or -1) and its
    oriented dev AUROC."""
    a = np.where(np.isnan(dev_auc), 0.5, dev_auc)
    oriented = np.maximum(a, 1 - a)
    u = int(np.argmax(oriented))
    return u, (1 if a[u] >= 0.5 else -1), float(oriented[u])


def t3_folds(seeds: np.ndarray, split: np.ndarray):
    """T3 folds over bounce-clip rows (PREREG Amendment 2). Every bounce clip has seed % 10 == 9, so the registered
    `seed % 5 == 0` select fold is empty; the select fold is every fifth bounce clip instead, (seed // 10) % 5 == 0
    (20% of train bounce clips, as intended). Returns boolean masks (fit, select, test)."""
    seeds, split = np.asarray(seeds), np.asarray(split)
    train = split == "train"
    sel = train & ((seeds // 10) % 5 == 0)
    return train & ~sel, sel, split == "test"
