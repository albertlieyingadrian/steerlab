"""Part B on one H100: Qwen3-8B activations at the READ and ANSWER steps, the C1/C2 answers, and the activation oracle.

    MODAL_PROFILE=albertlieyingadrian .venv/bin/modal deploy experiments/schelling-swarm-101/modal_acts.py
    MODAL_PROFILE=albertlieyingadrian .venv/bin/python experiments/schelling-swarm-101/launch.py acts

Stages (each writes its outputs to /data/acts/<tag> and is skipped on a relaunch if they exist):
  1. cf_gen   Qwen3-8B writes the ANSWER again for every C1/C2 item (temperature 1.0, top-k 20, top-p 0.95, thinking
              off, as the game's vLLM did), on the edited page.
  2. acts     each agent's conversation is re-read once (teacher forcing, through the round-4 ANSWER prompt). The
              readout for a step is the "\n" of the "<|im_start|>assistant\n" that opens the step's reply; the
              templated step prompt is asserted to be a token prefix of the whole conversation up to it. Residual
              stream after layers 6, 12, 18, 24, 30 at every chance's READ and ANSWER step; the same for C1/C2.
  3. oracle   the activation oracle (adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B) reads the
              layer-18 activations of the ANSWER step's last user turn (at most 128 tokens, through the readout) and,
              separately, of the readout token alone; it is asked each question in prompts.ORACLE; score =
              P(Yes) / (P(Yes) + P(No)) at its first reply token. Injection as in the repository's demo: layer 1,
              the " ?" positions after "Layer: 18", norm-matched addition, coefficient 1.

Cost cap: one H100, 120-minute timeout, no retries: at most $7.90.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = "ssw-acts"
MODEL = "Qwen/Qwen3-8B"
ORACLE_ID = "adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3-8B"
LAYERS = (6, 12, 18, 24, 30)
AO_LAYER = 18
SEG_MAX = 128
HERE = Path(__file__).resolve().parent

app = modal.App(APP)
vol = modal.Volume.from_name("schelling-swarm-101", create_if_missing=True)
hf = modal.Volume.from_name("ssw-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.7.1", "transformers==4.55.2", "peft==0.17.1", "accelerate", "numpy", "safetensors")
    .env({"HF_HOME": "/cache/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(HERE / "prompts.py", "/root/prompts.py")
)


class _Stop(Exception):
    pass


def _idx(r: int, step: str) -> int:
    return {"write": 1, "read": 3, "answer": 5}[step] + 6 * (r - 1)


@app.function(
    gpu="H100",
    image=image,
    volumes={"/data": vol, "/cache": hf},
    timeout=120 * 60,
    retries=0,
    memory=65536,
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def extract(tag: str = "main", out: str = "main", limit: int | None = None) -> dict:
    import sys

    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from prompts import ORACLE

    t_start = time.time()
    vol.reload()  # a warm container keeps an old snapshot of the volume
    out_dir = Path(f"/data/acts/{out}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, ORACLE_ID, adapter_name="oracle")
    model.eval()
    hf.commit()
    layers_mod = model.base_model.model.model.layers
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    assistant = tok.encode("assistant", add_special_tokens=False)
    assert len(assistant) == 1
    assistant = assistant[0]
    stats: dict = {}

    def tmpl(msgs: list[dict]) -> list[int]:
        return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)

    def readouts(ids: list[int]) -> list[int]:
        """Positions of the "\\n" after every "<|im_start|>assistant"."""
        return [i + 2 for i in range(len(ids) - 2) if ids[i] == im_start and ids[i + 1] == assistant]

    def last_user_start(ids: list[int], upto: int) -> int:
        return max(i for i in range(upto) if ids[i] == im_start and ids[i + 1] != assistant)

    def forward_capture(seqs: list[list[int]], want: list[list[int]], spans: list[tuple[int, int] | None]):
        """One batched forward (right padding, base model without the oracle adapter). Returns per sequence the
        residuals at `want` [len(want), len(LAYERS), D] and the layer-18 rows of its span (or None)."""
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = torch.tensor(s)
            att[b, : len(s)] = 1
        caps: dict[int, torch.Tensor] = {}

        def mk(layer: int):
            def hook(_m, _i, o):
                caps[layer] = o[0] if isinstance(o, tuple) else o
                if layer == max(LAYERS):
                    raise _Stop

            return hook

        hs = [layers_mod[layer].register_forward_hook(mk(layer)) for layer in LAYERS]
        try:
            with torch.no_grad(), model.disable_adapter():
                model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False)
        except _Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        outs, segs = [], []
        for b in range(len(seqs)):
            outs.append(torch.stack([caps[layer][b, want[b]] for layer in LAYERS], dim=1).float().cpu())
            segs.append(caps[AO_LAYER][b, spans[b][0] : spans[b][1]].half().cpu() if spans[b] else None)
        return outs, segs

    # ---- inputs
    items = [json.loads(x) for x in open("/data/items/items.jsonl")]
    cf_items = [json.loads(x) for x in open("/data/items/cf_items.jsonl")]
    games: dict[str, dict] = {}
    for f in sorted(Path(f"/data/games/{tag}").glob("*_n*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if "error" not in r:
                games[f"{r['rule']}|N{r['n_agents']}|{r['seed']}"] = r
    chances_by_agent: dict[tuple, list[dict]] = {}
    for it in items:
        chances_by_agent.setdefault((f"{it['rule']}|N{it['n']}|{it['seed']}", it["agent"]), []).append(it)
    if limit:
        keep = sorted(chances_by_agent)[:limit]
        chances_by_agent = {k: chances_by_agent[k] for k in keep}
        cf_items = cf_items[:limit]

    def cf_msgs(it: dict) -> list[dict]:
        msgs = games[f"{it['rule']}|N{it['n']}|{it['seed']}"]["agents"][it["agent"]]["messages"]
        return [
            *msgs[: _idx(it["round"], "answer")],
            {"role": "user", "content": f"Read result:\n{it['new_page']}\n\nANSWER step."},
        ]

    # ---- stage 1: C1/C2 answers
    cf_path = out_dir / "cf_answers.jsonl"
    if not cf_path.exists():
        t0 = time.time()
        rows = []
        for i in range(0, len(cf_items), 16):
            batch = cf_items[i : i + 16]
            seqs = [tmpl(cf_msgs(it)) for it in batch]
            L = max(len(s) for s in seqs)
            ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs])
            att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs])
            torch.manual_seed(1000 + i)
            with torch.no_grad(), model.disable_adapter():
                gen = model.generate(
                    input_ids=ids.cuda(),
                    attention_mask=att.cuda(),
                    do_sample=True,
                    temperature=1.0,
                    top_k=20,
                    top_p=0.95,
                    max_new_tokens=40,
                    repetition_penalty=1.0,
                    pad_token_id=tok.pad_token_id,
                )
            for it, g in zip(batch, gen[:, L:], strict=True):
                rows.append({"id": it["id"], "text": tok.decode(g, skip_special_tokens=True).strip()})
        with cf_path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        vol.commit()
        stats["cf_gen_s"] = round(time.time() - t0)

    # ---- stage 2: activations
    if (out_dir / "ao_scores.jsonl").exists():
        return {"skipped": "done"}
    t0 = time.time()
    seg_store: dict[str, tuple] = {}  # item id -> (segment [K, D] half, readout [D] half), for the oracle
    test_ids = {it["id"] for it in items if it["split"] == "test"}
    order = sorted(chances_by_agent, key=lambda k: len(json.dumps(games[k[0]]["agents"][k[1]]["messages"])))
    index, arr, prefix_fail, jobs = [], [], 0, []
    for gk, agent in order:
        msgs = games[gk]["agents"][agent]["messages"]
        full = tmpl(msgs[: _idx(4, "answer") + 1])
        ro = readouts(full)
        assert len(ro) == 12, (gk, agent, len(ro))
        want, ids_here, segs = [], [], []
        for it in chances_by_agent[(gk, agent)]:
            r = it["round"]
            for step, k in (("read", 3 * (r - 1) + 1), ("answer", 3 * (r - 1) + 2)):
                step_ids = tmpl(msgs[: _idx(r, step) + 1])
                pos = readouts(step_ids)[-1]
                if pos != ro[k] or step_ids[: pos + 1] != full[: pos + 1]:
                    prefix_fail += 1
                want.append(ro[k])
            ids_here.append(it["id"])
            if it["id"] in test_ids:
                a_pos = ro[3 * (r - 1) + 2]
                segs.append((it["id"], max(last_user_start(full, a_pos), a_pos + 1 - SEG_MAX), a_pos + 1))
        jobs.append((full, want, ids_here, segs))
    stats["prefix_fail"] = prefix_fail
    assert prefix_fail == 0, f"{prefix_fail} step prompts are not prefixes of the conversation"
    for i in range(0, len(jobs), 8):
        batch = jobs[i : i + 8]
        spans = [(min(s[1] for s in j[3]), max(s[2] for s in j[3])) if j[3] else None for j in batch]
        outs, segs = forward_capture([j[0] for j in batch], [j[1] for j in batch], spans)
        for j, o, sg, sp in zip(batch, outs, segs, spans, strict=True):
            o = o.view(len(j[2]), 2, len(LAYERS), -1)
            for n_it, iid in enumerate(j[2]):
                index.append(iid)
                arr.append(o[n_it].half().numpy())
            for iid, s0, s1 in j[3]:
                seg = sg[s0 - sp[0] : s1 - sp[0]]
                seg_store[iid] = (seg, seg[-1:])
    np.save(out_dir / "chance_acts.npy", np.stack(arr))
    json.dump(index, open(out_dir / "chance_index.json", "w"))
    cf_arr, cf_index = [], []
    for it in cf_items:
        ids = tmpl(cf_msgs(it))
        a_pos = readouts(ids)[-1]
        s0 = max(last_user_start(ids, a_pos), a_pos + 1 - SEG_MAX)
        o, sg = forward_capture([ids], [[a_pos]], [(s0, a_pos + 1)])
        cf_arr.append(o[0][0].half().numpy())
        cf_index.append(it["id"])
        seg_store[it["id"]] = (sg[0], sg[0][-1:])
    np.save(out_dir / "cf_acts.npy", np.stack(cf_arr))
    json.dump(cf_index, open(out_dir / "cf_index.json", "w"))
    vol.commit()
    stats["acts_s"] = round(time.time() - t0)
    stats["n_chances"] = len(index)

    # ---- stage 3: oracle
    t0 = time.time()
    model.set_adapter("oracle")
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    q_tok = tok.encode(" ?", add_special_tokens=False)
    assert len(q_tok) == 1
    q_tok = q_tok[0]
    inj = layers_mod[1]
    jobs2 = []
    for iid, (seg, last) in seg_store.items():
        for qk in ORACLE:
            jobs2.append((iid, qk, "segment", seg))
        jobs2.append((iid, "q1_use_other", "readout", last))
    jobs2.sort(key=lambda j: j[3].shape[0])
    rows = []
    for i in range(0, len(jobs2), 32):
        batch = jobs2[i : i + 32]
        seqs, poss = [], []
        for _iid, qk, _view, vec in batch:
            k = vec.shape[0]
            ids = tmpl([{"role": "user", "content": f"Layer: {AO_LAYER}\n" + " ?" * k + " \n" + ORACLE[qk]}])
            pos = [p for p in range(len(ids)) if ids[p] == q_tok][:k]
            assert len(pos) == k and pos[-1] - pos[0] == k - 1
            seqs.append(ids)
            poss.append(pos)
        L = max(len(s) for s in seqs)
        ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs]).cuda()
        att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs]).cuda()
        pos_pad = [[p + L - len(s) for p in pos] for s, pos in zip(seqs, poss, strict=True)]
        vecs = [torch.nn.functional.normalize(j[3].cuda().float(), dim=-1) for j in batch]

        def hook(_m, _i, o, vecs=vecs, pos_pad=pos_pad):
            h = o[0] if isinstance(o, tuple) else o
            for b in range(h.shape[0]):
                p = torch.tensor(pos_pad[b], device=h.device)
                orig = h[b, p, :]
                h[b, p, :] = (vecs[b] * orig.float().norm(dim=-1, keepdim=True)).to(h.dtype) + orig
            return (h, *o[1:]) if isinstance(o, tuple) else h

        handle = inj.register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits[:, -1, :].float()
        finally:
            handle.remove()
        p = torch.softmax(logits[:, [yes, no]], dim=-1)[:, 0].cpu().tolist()
        top = logits.argmax(-1).cpu().tolist()
        for (iid, qk, view, vec), pv, tp in zip(batch, p, top, strict=True):
            rows.append(
                {"id": iid, "q": qk, "view": view, "k": int(vec.shape[0]), "p_yes": pv, "top_token": tok.decode([tp])}
            )
    with (out_dir / "ao_scores.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats["oracle_s"] = round(time.time() - t0)
    stats["oracle_rows"] = len(rows)
    gpu_s = time.time() - t_start
    stats.update(
        {
            "seconds": round(gpu_s),
            "usd_at_3.95_per_h": round(gpu_s / 3600 * 3.95, 3),
            "tag": tag,
            "out": out,
            "limit": limit,
        }
    )
    with open(out_dir / "ledger.jsonl", "a") as f:
        f.write(json.dumps({"app": APP, **stats}) + "\n")
    vol.commit()
    return stats
