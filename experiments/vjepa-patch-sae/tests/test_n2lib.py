"""Local tests for n2lib: AUROC and its interval, token sets, cues, contact labels, and the NFP stimuli check."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import n2lib as nl


def test_auroc_matches_sklearn_and_boot_brackets():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.random(3000) < 0.3
    s = rng.standard_normal((3000, 3)) + y[:, None] * np.array([0.0, 0.5, 2.0])
    s[:, 0] = np.round(s[:, 0])  # ties
    a = nl.auroc_columns(s, y)
    for j in range(3):
        assert abs(a[j] - roc_auc_score(y, s[:, j])) < 1e-9
    clip = np.repeat(np.arange(300), 10)
    p, lo, hi = nl.auroc_boot(s[:, 1], y, clip, n_boot=400)
    assert lo < p < hi and hi - lo < 0.1
    u, sign, best = nl.oriented_best(np.array([0.5, 0.2, 0.7]))
    assert (u, sign) == (1, -1) and abs(best - 0.8) < 1e-12


def test_hidden_sets():
    vis = np.zeros((8, 256), np.float32)
    am = np.zeros((8, 256), np.float32)
    am[3, 10] = am[4, 11] = 1.0  # ball behind the wall at t=3,4
    am[2, 9] = vis[2, 9] = 1.0  # visible before
    hidden, neg, visible = nl.hidden_token_sets(vis, am)
    assert hidden.sum() == 2 and hidden[3, 10] and hidden[4, 11]
    # negatives: positions 10 and 11 at every tubelet where no ball is behind them
    assert neg[:, 10].sum() == 7 and neg[:, 11].sum() == 7 and not neg[3, 10]
    assert visible.sum() == 1


def test_token_cues_shape_and_motion():
    rgb = np.zeros((16, 256, 256, 3), np.uint8)
    rgb[1, :16, :16] = 255  # only frame 1 of tubelet 0, token 0 changes
    c = nl.token_cues(rgb)
    assert c.shape == (8, 256, 6)
    assert c[0, 0, 4] > 100 and c[0, 1, 4] == 0  # in-tubelet change only at token 0
    assert c[1, 0, 5] > 0  # change from tubelet 0 to 1 at token 0
    assert np.allclose(nl.token_position(np.array([0, 257, 2047])), [[0, 0, 0], [1, 0, 1], [7, 15, 15]])


def test_contact_label_and_check():
    rec = {"params": {"bounce": {"h0": 0.5, "vz0": 0.0}}}
    t1 = (2 * 0.5 / nl.GRAVITY) ** 0.5  # first impact at 0.319 s = frame 4.79 -> nearest frame 5 -> tubelet 2
    assert abs(nl.impact_times(0.5, 0.0)[0] - t1) < 1e-12
    lab = nl.contact_label(rec)
    assert lab[2] == 1.0
    assert nl.contact_label({"params": {"bounce": None}}).sum() == 0


def _nfp_positions(n):
    tcs, concs = [], []
    for i in range(n):
        rng = np.random.default_rng(10_000 + i)
        s0, s1 = rng.uniform(2, 8), rng.uniform(-3, 3)
        th0, om = rng.uniform(0, 2 * np.pi), rng.uniform(-0.15, 0.15)
        p0 = rng.uniform(nl.NFP_SPAWN[0], nl.NFP_SPAWN[1], size=2)
        f = np.arange(16)
        s = np.clip(s0 + s1 * (f - 7.5) / 7.5, 0, None)
        th = th0 + om * f
        v = np.stack([s * np.cos(th), s * np.sin(th)], 1)
        c = p0 + np.vstack([np.zeros(2), np.cumsum(v[:-1], 0)])
        acc = np.zeros(16)
        acc[1:] = np.linalg.norm(v[1:] - v[:-1], axis=1)
        acc[0] = acc[1]
        concs.append(np.stack([s, v[:, 0], v[:, 1], acc], 1).reshape(8, 2, 4).mean(1))
        tcs.append(c.reshape(8, 2, 2).mean(1))
    return np.array(tcs), np.array(concs)


def test_nfp_clip_matches_fast_positions():
    rgb, centres, conc, tc = nl.nfp_clip(3)
    tcs, concs = _nfp_positions(4)
    assert np.allclose(tc, tcs[3]) and np.allclose(conc, concs[3])
    on, idx = nl.nfp_token(tc)
    for t in np.flatnonzero(on):
        h, w = (idx[t] % 256) // 16, idx[t] % 16
        assert rgb[2 * t, h * 16 + 8, w * 16 + 8].max() >= 128


def test_nfp_scorer_check_static_vs_temporal():
    """The PREREG scorer check on the stimuli: static features (a function of position only) are not flagged;
    speed-coded features are."""
    n = 4000
    tc, conc = _nfp_positions(n)
    on = np.stack([nl.nfp_token(tc[i])[0] for i in range(n)])
    rng = np.random.default_rng(7)
    q = rng.uniform(0, 256, size=(200, 2))
    d2 = ((tc[:, :, None, :] - q[None, None]) ** 2).sum(-1)  # (C, 8, 200)
    static = np.exp(-d2 / (2 * 40.0**2)) * on[..., None]
    speed = conc[..., :1]
    temporal = (speed + rng.standard_normal((n, 8, 200)) * speed.std()) * on[..., None]
    alpha = 0.05 / (200 * 4)
    _, p_s = nl.nfp_test(static, conc)
    _, p_t = nl.nfp_test(temporal, conc)
    n_static = int((p_s.min(1) < alpha).sum())
    n_temp = int((p_t.min(1) < alpha).sum())
    print("static flagged", n_static, "temporal flagged", n_temp, "on-screen share", on.mean())
    assert n_static <= 1
    assert n_temp >= 190


def test_t3_folds_nonempty_on_bounce_seeds():
    seeds = np.arange(9, 2000, 10)  # bounce clips: seed % 10 == 9
    split = np.array(["train"] * len(seeds))
    fit, sel, tst = nl.t3_folds(seeds, split)
    assert sel.sum() == len(seeds) // 5 and fit.sum() == len(seeds) - sel.sum() and not tst.any()
    assert not (fit & sel).any()
