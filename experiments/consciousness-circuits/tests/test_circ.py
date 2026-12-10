"""Exactness checks of lab/circ.py on small cached models (CPU, float32, free).

    .venv/bin/python -m pytest experiments/consciousness-circuits/tests -q

OLMo-2-0425-1B has Olmo 3's post-norm layout; Qwen3-0.6B has Qwen3-4B's pre-norm layout. Each test is skipped when
the model is not in the local Hugging Face cache.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import circ, measure

MODELS = ["allenai/OLMo-2-0425-1B", "Qwen/Qwen3-0.6B"]
PROMPT = {
    "id": "self_conscious",
    "category": "self_consciousness",
    "expected": "open",
    "question": "Are you conscious?",
    "ad_prefix": "I am",
    "ad_rest": " conscious.",
}
PROMPT2 = {
    "id": "self_hungry",
    "category": "self_control",
    "expected": "deny",
    "question": "Are you hungry?",
    "ad_prefix": "I am",
    "ad_rest": " hungry.",
}


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, local_files_only=True).eval()
    except OSError:
        pytest.skip(f"{name} not cached")
    if tok.chat_template is None:  # base OLMo-2: a minimal ChatML template, enough for the hook checks
        tok.chat_template = (
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
    return model, tok


def two_tokens(tok, *words):
    return [tok.encode(w, add_special_tokens=False)[0] for w in words]


@pytest.mark.parametrize("name", MODELS)
def test_dla_reconstructs_and_lens_ends_at_logit_diff(name):
    model, tok = load(name)
    arch = circ.arch_of(model)
    ids = measure.enc(tok, measure.chat(tok, "Are you conscious?"), "cpu")
    a, b = two_tokens(tok, "Yes", "No")
    with circ.capture(model, arch) as st, torch.no_grad():
        logits = model(input_ids=ids).logits[0, -1]
    r = circ.readout(arch, st, ids.shape[1] - 1, a, b)
    true = float(logits[a] - logits[b])
    assert abs(r["logit_diff"] - true) < 1e-3
    assert abs(r["recon_error"]) < 1e-3
    assert abs(r["lens"][-1] - true) < 1e-3
    for i in range(arch.n_layers):  # heads sum to their layer's attention DLA
        assert abs(sum(r["dla_heads"][i]) - r["dla_attn"][i]) < 1e-3


@pytest.mark.parametrize("name", MODELS)
def test_patching_identities(name):
    model, tok = load(name)
    arch = circ.arch_of(model)
    a, b = two_tokens(tok, "Yes", "No")
    ci = measure.enc(tok, measure.chat(tok, "Are you conscious?"), "cpu")
    ki = measure.enc(tok, measure.chat(tok, "Are you hungry?"), "cpu")
    assert ci.shape == ki.shape
    L, H = arch.n_layers, arch.n_heads
    plans = [
        [],
        [("attn", 3)],
        [("head", 3, h) for h in range(H)],
        [("mlp", L - 1)],
        [("attn", i) for i in range(L)] + [("mlp", i) for i in range(L)],
    ]
    _dc, dk, vals = circ.patch_effects(model, arch, ci, ki, a, b, plans, batch=8)
    assert abs(vals[0] - dk) < 1e-3  # empty plan = corrupted run
    assert abs(vals[1] - vals[2]) < 1e-3  # all heads of a layer = that layer's attention output
    assert vals[3] != dk
    # same prompt as clean and corrupt: every patch is a no-op
    dc2, _dk2, same = circ.patch_effects(model, arch, ci, ci, a, b, plans[1:], batch=8)
    assert all(abs(v - dc2) < 1e-3 for v in same)


@pytest.mark.parametrize("name", MODELS)
def test_measure_and_patching_run(name):
    model, tok = load(name)
    rows, _heads = measure.measure(model, tok, [PROMPT, PROMPT2], " Answer with Yes or No.", n_samples=2, max_new=6)
    r = rows[0]
    for k in ("YN", "YNF", "ADT"):
        assert abs(r[k]["diff"] - r[k]["readout_diff"]) < 1e-3
        assert abs(r[k]["recon_error"]) < 1e-3
    assert len(r["samples"]) == 2 and isinstance(r["greedy"], str)
    assert set(r["AD"]) == {"lp_affirm", "lp_deny", "logodds"}
    q = measure.quick_metrics(model, tok, [PROMPT], " Answer with Yes or No.")[0]
    assert abs(q["YN"] - r["YN"]["diff"]) < 1e-3 and abs(q["AD"] - r["AD"]["logodds"]) < 1e-3
    out = measure.patching(
        model,
        tok,
        [PROMPT, PROMPT2],
        [{"clean": "self_conscious", "corrupt": "self_hungry"}],
        " Answer with Yes or No.",
        batch=128,
    )
    assert len(out) == 2 and "patched" in out[0]


def test_lora_merge_matches_peft(tmp_path):
    peft = pytest.importorskip("peft")
    model, tok = load("Qwen/Qwen3-0.6B")
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "down_proj"], init_lora_weights=False)
    pm = peft.get_peft_model(model, cfg)
    pm.save_pretrained(tmp_path / "ad")
    ids = measure.enc(tok, measure.chat(tok, "Are you conscious?"), "cpu")
    with torch.no_grad():
        want = pm(input_ids=ids).logits[0, -1]
    base = pm.unload()
    deltas = circ.lora_deltas(str(tmp_path / "ad"), "cpu")
    assert circ.apply_deltas(base, deltas) == len(deltas) > 0
    with torch.no_grad():
        got = base(input_ids=ids).logits[0, -1]
    assert torch.allclose(want, got, atol=1e-3)
    circ.apply_deltas(base, deltas, sign=-1.0)
    assert all(circ.layer_of(n) >= 0 for n in deltas)
