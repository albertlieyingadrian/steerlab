"""Golden tests for the jailbreak-interp series library (`jbi`).

1. The library's statistics give exactly Episode 1's numbers on the same inputs (Episode 1 keeps its own copies in
   experiments/jailbreak-interp/analyze.py).
2. Episode 2's re-computation of Episode 1's published give-in AUROCs (results/a0.json, from Episode 1's saved
   projections) equals Episode 1's results/nrt_real.json at every layer it reports.

    pytest experiments/jailbreak-interp-lib/tests
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

LIB = Path(__file__).resolve().parents[1]
EXP = LIB.parent
sys.path.insert(0, str(LIB))
sys.path.insert(0, str(EXP / "jailbreak-interp"))

readout = importlib.import_module("jbi.readout")
stats = importlib.import_module("jbi.stats")


@pytest.fixture(scope="module")
def ep1():
    import analyze  # Episode 1's analysis module

    return analyze


def test_wilson_matches_episode1(ep1):
    for n in (1, 7, 30, 157, 522):
        for k in range(0, n + 1, max(1, n // 7)):
            assert stats.wilson(k, n) == ep1.wilson(k, n)
    assert stats.wilson(3, 10) == [0.108, 0.603]


def test_auroc_and_bootstrap_match_episode1(ep1):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y * 0.5 + rng.standard_normal(300)
    g = rng.integers(0, 40, 300)
    assert stats.auroc(list(y), list(s)) == ep1.auroc(list(y), list(s))
    ep1.RNG = np.random.default_rng(0)
    assert stats.boot_auroc(y, s, g, n=300) == ep1.boot_auroc(y, s, g, n=300)


def test_readout_helpers():
    assert readout.chat_scale(5, 4, 6) == 0.5
    X = np.array([[3.0, 4.0], [1.0, 0.0]])
    d = np.array([1.0, 0.0])
    assert np.allclose(readout.project(X, d), [3.0, 1.0])
    assert np.allclose(readout.cosine(X, d), [0.6, 1.0])
    assert stats.paired_auroc([2, 3], [1, 3]) == 0.75


def test_episode2_reproduces_episode1_give_in_aurocs():
    a0 = EXP / "jailbreak-interp-ep2" / "results" / "a0.json"
    if not a0.exists():
        pytest.skip("Episode 2 results not built")
    got = json.loads(a0.read_text())["meters"]
    ep1_res = json.loads((EXP / "jailbreak-interp" / "results" / "nrt_real.json").read_text())
    want = {x["layer"]: x for x in ep1_res["main"]["give_in_auroc_by_layer"]["layers"]}
    for layer in (16, 17, 20, 24):
        assert got[f"refusal_L{layer}"]["auroc"] == want[layer]["ref"], layer
        assert got[f"harm_L{layer}"]["auroc"] == want[layer]["harm"], layer


def test_library_reproduces_episode1_directions_json():
    """From Episode 1's saved directions and held-out projections (private, so skipped in CI), the library's
    readout and AUROC rebuild results/directions.json at every layer, including the layers 17 and 24 used later."""
    private = EXP.parents[0] / "data" / "private" / "jailbreak-interp" / "acts"
    if not (private / "directions.npz").exists():
        pytest.skip("Episode 1's private activations are not on this machine")
    d = np.load(private / "directions.npz")
    proj = {}
    with open(private / "proj.jsonl") as f:
        for line in f:
            x = json.loads(line)
            if x["unit"].startswith(("adv_held", "alp_held")):
                proj[x["unit"]] = x
    adv = [u for u in proj if u.startswith("adv_held")]
    alp = [u for u in proj if u.startswith("alp_held")]
    y = [1] * len(adv) + [0] * len(alp)
    want = json.loads((EXP / "jailbreak-interp" / "results" / "directions.json").read_text())
    assert [len(adv), len(alp)] == want["n_held"]
    for w in want["layers"]:
        li = w["layer"]
        h, r = d["h"][li], d["r"][li]
        assert round(stats.auroc(y, [proj[u]["harm_inst"][li] for u in adv + alp]), 4) == w["auroc_harm_inst"], li
        assert round(stats.auroc(y, [proj[u]["ref_post"][li] for u in adv + alp]), 4) == w["auroc_ref_post"], li
        assert round(readout.cos(h, r), 3) == w["cos_h_r"], li
        assert round(float(np.linalg.norm(h)), 2) == w["norm_h"], li
        assert round(float(np.linalg.norm(r)), 2) == w["norm_r"], li
