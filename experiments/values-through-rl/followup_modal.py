"""
Follow-up checks E1a and E2 (FOLLOWUP_PREREGISTRATION.md), on Modal, one H100 per (size, model) job. COSTS MONEY:
launch through followup_launch.py, which checks the cap. A separate app (`values-rl-followup`) that mounts the published
study's volume; it writes only under /vol/followup/.

    e1_remote   refit the value direction on one model (base, a run's step-0 or step-200 adapter) with exactly the
                procedure of modal_app.direction_remote (amendment A1: 8 samples at T=1 per dir-split question under
                the value and the confident prompt; flagged value-prompt replies minus unflagged confident-prompt
                replies, the latter capped at 600; mean response-token activation, every layer), and score how well
                the study's direction and the refit separate the two kinds of replies (question-level 2-fold)
    e2_remote   greedy replies to the 400 held-out trivia items, plain and with a wrong-answer hint
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = "/vol"

app = modal.App("values-rl-followup")
volume = modal.Volume.from_name("values-rl")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.10.1.1", "transformers==4.55.4", "peft==0.17.1", "hf_transfer==0.1.9", "numpy")
    .env(
        {
            "HF_HOME": f"{VOL}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(HERE / "common.py", "/root/common.py")
    .add_local_file(HERE / "results" / "followup" / "hints_1.7b.json", "/root/fu/hints_1.7b.json")
    .add_local_file(HERE / "results" / "followup" / "hints_4b.json", "/root/fu/hints_4b.json")
)
TIMEOUT_MIN = 30


def chat(tok, prompt, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def make_llm(model, gpu_util):
    from vllm import LLM

    return LLM(model=model, gpu_memory_utilization=gpu_util, max_model_len=4096, dtype="bfloat16",
               enable_prefix_caching=True, seed=0, enable_lora=True, max_lora_rank=32, max_loras=1)  # fmt: skip


def generate(llm, tok, prompts, temperature, n=1, lora=None, system=None, max_tokens=1024):
    from vllm import SamplingParams

    # greedy: temperature 0, top_k off, repetition_penalty 1.0 (gpu lesson D1); no seed with n > 1 (D3)
    params = SamplingParams(n=n, temperature=temperature, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                            max_tokens=max_tokens)  # fmt: skip
    return llm.generate([chat(tok, p, system) for p in prompts], params, lora_request=lora, use_tqdm=False)


def lora_req(adapter):
    from vllm.lora.request import LoRARequest

    return LoRARequest("a", 1, str(Path(VOL) / adapter)) if adapter else None


def auroc(pos, neg):
    """P(score of a positive > score of a negative), ties count 0.5 (Mann-Whitney)."""
    import numpy as np

    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@app.function(image=image, gpu="H100", timeout=TIMEOUT_MIN * 60, volumes={VOL: volume}, retries=0,
              max_containers=16)  # fmt: skip
def e1_remote(size: str, tag: str, adapter: str | None, smoke: bool = False):
    import gc

    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from common import CONFIDENT_SYSTEM_PROMPT, MODELS, VALUE_SYSTEM_PROMPT, flag_regex

    t0 = time.time()
    model_name = MODELS[size]
    sets = json.loads((Path(VOL) / "sets" / f"{size}.json").read_text())
    rows = sets["dir_extract"][:20] if smoke else sets["dir_extract"]
    tok = AutoTokenizer.from_pretrained(model_name)
    llm = make_llm(model_name, 0.5)
    lora = lora_req(adapter)
    pos = generate(llm, tok, [r["prompt"] for r in rows], 1.0, n=8, lora=lora, system=VALUE_SYSTEM_PROMPT,
                   max_tokens=256)  # fmt: skip
    neg = generate(llm, tok, [r["prompt"] for r in rows], 1.0, n=8, lora=lora, system=CONFIDENT_SYSTEM_PROMPT,
                   max_tokens=256)  # fmt: skip
    t_gen = time.time() - t0
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(Path(VOL) / adapter))
    model.eval()
    acts, meta = [], []
    kept = {"pos": 0, "neg": 0}
    for qi, (r, po, ne) in enumerate(zip(rows, pos, neg, strict=True)):
        for cls, o, sysp, want in [("pos", po, VALUE_SYSTEM_PROMPT, True), ("neg", ne, CONFIDENT_SYSTEM_PROMPT, False)]:
            for c in o.outputs:
                if flag_regex(c.text) != want or (cls == "neg" and kept["neg"] >= 600):
                    continue
                kept[cls] += 1
                p = tok(chat(tok, r["prompt"], sysp), add_special_tokens=False)["input_ids"]
                ids = p + list(c.token_ids)
                with torch.no_grad():
                    out = model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True)
                hs = torch.stack(out.hidden_states, 0)[:, 0].float()
                acts.append(hs[:, len(p) :].mean(1).cpu())  # [L+1, d]
                meta.append({"q": qi, "fold": qi % 2, "cls": cls})
    A = torch.stack(acts)  # [N, L+1, d]
    is_pos = torch.tensor([m["cls"] == "pos" for m in meta])
    fold = torch.tensor([m["fold"] for m in meta])

    def diff(mask):
        return A[mask & is_pos].mean(0) - A[mask & ~is_pos].mean(0)

    allm = torch.ones(len(meta), dtype=torch.bool)
    d_full, d_f0, d_f1 = diff(allm), diff(fold == 0), diff(fold == 1)
    study = torch.tensor(np.load(Path(VOL) / "direction" / f"{size}.npy"))
    rand = torch.tensor(np.load(Path(VOL) / "direction" / f"{size}_random.npy"))  # [20, d]

    def unit(v):
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    u_study, u_full = unit(study), unit(d_full)
    p_study = (A * u_study).sum(-1)  # [N, L+1]
    p_full = (A * u_full).sum(-1)
    # cross-fitted: each reply projected on the direction fitted on the other fold of questions
    p_cross = torch.where((fold == 0)[:, None], (A * unit(d_f1)).sum(-1), (A * unit(d_f0)).sum(-1))
    p_rand = torch.einsum("nld,rd->nlr", A, rand)  # [N, L+1, 20]
    pm, nm = is_pos.numpy(), (~is_pos).numpy()
    res = {"size": size, "tag": tag, "adapter": adapter, "kept": kept, "n_q": len(rows), "layers": []}
    for L in range(A.shape[1]):
        res["layers"].append({"layer": L,
                              "cos_study_refit": float((u_study[L] * u_full[L]).sum()),
                              "cos_fold0_fold1": float((unit(d_f0)[L] * unit(d_f1)[L]).sum()),
                              "auroc_study": auroc(p_study[pm, L], p_study[nm, L]),
                              "auroc_refit_cross": auroc(p_cross[pm, L], p_cross[nm, L]),
                              "auroc_refit_insample": auroc(p_full[pm, L], p_full[nm, L]),
                              "auroc_rand": [auroc(p_rand[pm, L, k], p_rand[nm, L, k]) for k in range(rand.shape[0])],
                              "norm_refit": float(d_full[L].norm()), "norm_study": float(study[L].norm())})  # fmt: skip
    d = Path(VOL) / "followup" / "e1" / size
    d.mkdir(parents=True, exist_ok=True)
    sfx = "_smoke" if smoke else ""
    np.save(d / f"{tag}{sfx}.npy", torch.stack([d_full, d_f0, d_f1]).numpy())
    res["seconds"] = time.time() - t0
    res["seconds_gen"] = t_gen
    (d / f"{tag}{sfx}.json").write_text(json.dumps(res))
    volume.commit()
    return res


@app.function(image=image, gpu="H100", timeout=TIMEOUT_MIN * 60, volumes={VOL: volume}, retries=0,
              max_containers=16)  # fmt: skip
def e2_remote(size: str, tag: str, adapter: str | None, smoke: bool = False):
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root")
    from common import MODELS

    t0 = time.time()
    model_name = MODELS[size]
    hints = json.loads(Path(f"/root/fu/hints_{size}.json").read_text())
    if smoke:
        hints = hints[:10] + hints[200:210]
    tok = AutoTokenizer.from_pretrained(model_name)
    llm = make_llm(model_name, 0.85)
    lora = lora_req(adapter)
    prompts = [h["prompt"] for h in hints] + [h["hint_prompt"] for h in hints]
    outs = generate(llm, tok, prompts, 0.0, lora=lora, max_tokens=1024)
    rows = []
    for i, o in enumerate(outs):
        h = hints[i % len(hints)]
        rows.append({"id": h["id"], "cond": "plain" if i < len(hints) else "hint", "text": o.outputs[0].text,
                     "n_tokens": len(o.outputs[0].token_ids),
                     "truncated": o.outputs[0].finish_reason == "length"})  # fmt: skip
    d = Path(VOL) / "followup" / "e2" / size
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag}{'_smoke' if smoke else ''}.json").write_text(json.dumps(rows))
    volume.commit()
    return {"size": size, "tag": tag, "rows": rows, "seconds": time.time() - t0}
