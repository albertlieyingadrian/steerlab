"""The GPU steps of vlm-impossible-physics, on Modal (profile albertlieyingadrian, app and volume `vlm-impossible-physics`).

    MODAL_PROFILE=albertlieyingadrian modal deploy modal_app.py        # then: python run.py <step>

inspect  (CPU) what the Qwen3-VL processor makes of one clip: token layout, grid, timestamps. No GPU.
vlm      Qwen3-VL-8B-Instruct reads each clip under P1, P0 and P2 (video first, then the question), answers greedily,
         and in the same pass keeps the residual stream at the outputs of layers 4, 8, ..., 36:
           last[prompt]   the last prompt token (9 x 4096), for every prompt
           slices         the mean of each tubelet's 196 video tokens (9 x 8 x 4096), from the P1 pass
         plus, for P0 and P2, the largest absolute difference of their video-token slices from P1's (should be ~0).
         Resumable: a clip already in the answers file is skipped.
judge    Qwen3-32B-FP8 under vLLM 0.25.1 (thinking off): P(YES) from the first token for each item, or free text.
cnn      a small 3D-CNN on the pixels (same labels and splits), 3 seeds, on an L40S.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = "vlm-impossible-physics"
VLM = "Qwen/Qwen3-VL-8B-Instruct"
JUDGE = "Qwen/Qwen3-32B-FP8"
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35)  # 0-based block index: outputs of layers 4, 8, ..., 36
SIZE = 448
PROMPTS = {
    "P1": "Is anything physically impossible in this video? Answer yes or no, then explain.",
    "P0": "Describe what happens in this video.",
    "P2": "Is anything physically impossible in this video? Answer yes or no, then explain. "
    "Note: this video may contain a glitch.",
}
MAX_NEW = {"P0": 256, "P1": 200, "P2": 200}

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
ENV = {"HF_HOME": "/data/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
hf_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "numpy==2.2.6",
        "pillow==11.3.0",
        "huggingface_hub==0.35.3",
        "scikit-learn==1.7.2",
    )
    .env(ENV)
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.25.1")
    .env({**ENV, "VLLM_USE_FLASHINFER_SAMPLER": "0"})
)


def _reload() -> None:
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"volume reload skipped: {e}", flush=True)


def _manifest() -> list[dict]:
    return [json.loads(x) for x in Path("/data/manifest.jsonl").read_text().splitlines()]


def _video(base: str, label: str):
    import numpy as np
    from PIL import Image

    clip = np.load(f"/data/clips/{base}.npz")[label]
    return np.stack([np.asarray(Image.fromarray(f).resize((SIZE, SIZE), Image.BICUBIC)) for f in clip])


def _processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(VLM)


def _inputs(proc, prompt: str, videos: list):
    text = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    meta = {
        "fps": 15.0,
        "total_num_frames": 16,
        "frames_indices": list(range(16)),
        "duration": 16 / 15,
        "width": SIZE,
        "height": SIZE,
    }
    return proc(
        text=[text] * len(videos),
        videos=videos,
        video_metadata=[dict(meta) for _ in videos],
        do_sample_frames=False,
        return_tensors="pt",
        padding=False,
    )


@app.function(image=hf_image, cpu=2, memory=8192, volumes={"/data": vol}, timeout=20 * 60, secrets=SECRETS)
def inspect(base: str = "teleport_000") -> dict:
    proc = _processor()
    inp = _inputs(proc, PROMPTS["P1"], [_video(base, "possible")])
    ids = inp["input_ids"][0].tolist()
    tok = proc.tokenizer
    vid = tok.convert_tokens_to_ids("<|video_pad|>")
    runs, cur = [], 0
    for t in ids:
        if t == vid:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    text_only = tok.decode([t for t in ids if t != vid])
    vol.commit()
    return {
        "n_tokens": len(ids),
        "video_runs": runs,
        "grid": inp["video_grid_thw"].tolist(),
        "text": text_only,
        "keys": list(inp.keys()),
    }


@app.function(
    image=hf_image,
    gpu="H100",
    memory=65536,
    volumes={"/data": vol},
    timeout=100 * 60,
    secrets=SECRETS,
    retries=0,
    single_use_containers=True,
)
def vlm(
    shard: int = 0,
    n_shards: int = 1,
    limit: int = 0,
    batch: int = 16,
    tag: str = "main",
    model_id: str = VLM,
    prompts: tuple = ("P1", "P0", "P2"),
    acts: bool = True,
    split: str = "",
) -> dict:
    import numpy as np
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    t0 = time.time()
    _reload()
    rows = [r for r in _manifest() if not split or r["split"] == split][shard::n_shards]
    if limit:
        rows = rows[:limit]
    clips = [(r["base"], lab) for r in rows for lab in ("possible", "impossible")]
    out = Path(f"/data/out/{tag}")
    (out / "acts").mkdir(parents=True, exist_ok=True)
    proc = _processor()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    vol.commit()
    load_s = time.time() - t0
    vid_id = model.config.video_token_id
    layers = model.model.language_model.layers
    cap: dict = {}

    def make(i):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1 and i not in cap:
                cap[i] = h.detach()

        return hook

    handles = [layers[i].register_forward_hook(make(i)) for i in LAYERS] if acts else []
    answers_path = out / f"answers_{shard}.jsonl"
    done = set()
    if answers_path.exists():
        for line in answers_path.read_text().splitlines():
            d = json.loads(line)
            done.add((d["base"], d["label"], d["prompt"]))
    tok = proc.tokenizer
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    pad_id = tok.pad_token_id
    p1_slices: dict = {}
    stats = {"batches": 0, "gen_tokens": 0, "hit_cap": 0}
    for prompt in prompts:
        todo = [c for c in clips if (c[0], c[1], prompt) not in done]
        for k in range(0, len(todo), batch):
            chunk = todo[k : k + batch]
            videos = [_video(b, lab) for b, lab in chunk]
            inp = _inputs(proc, PROMPTS[prompt], videos).to("cuda")
            ids = inp["input_ids"]
            assert bool(inp["attention_mask"].all()), "rows differ in length"
            cap.clear()
            with torch.inference_mode():
                gen = model.generate(
                    **inp,
                    max_new_tokens=MAX_NEW[prompt],
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            new = gen[:, ids.shape[1] :]
            texts = proc.batch_decode(new, skip_special_tokens=True)
            pos = (ids[0] == vid_id).nonzero().flatten()
            breaks = (pos[1:] - pos[:-1] != 1).nonzero().flatten().tolist()  # contiguous runs = tubelets
            starts = [0] + [b + 1 for b in breaks]
            ends = [b + 1 for b in breaks] + [len(pos)]
            assert len(starts) == 8 and all(e - s == 196 for s, e in zip(starts, ends)), (len(starts), breaks[:5])
            if acts:
                last = torch.stack([cap[i][:, -1, :] for i in LAYERS], 1).float()  # B x 9 x d
                sl = torch.stack(
                    [
                        torch.stack([cap[i][:, pos[s:e], :].float().mean(1) for s, e in zip(starts, ends)], 1)
                        for i in LAYERS
                    ],
                    1,
                )  # B x 9 x 8 x d
            with answers_path.open("a") as f:
                for j, (b, lab) in enumerate(chunk):
                    key = f"{b}__{lab}"
                    toks = new[j].tolist()
                    finished = any(t in stop_ids for t in toks)
                    n_new = next((n for n, t in enumerate(toks) if t in stop_ids or t == pad_id), len(toks))
                    stats["gen_tokens"] += n_new
                    stats["hit_cap"] += int(not finished)
                    rec = {
                        "base": b,
                        "label": lab,
                        "prompt": prompt,
                        "text": texts[j],
                        "n_new": n_new,
                        "finished": finished,
                    }
                    if not acts:
                        f.write(json.dumps(rec) + "\n")
                        continue
                    np.save(out / "acts" / f"{key}__{prompt}__last.npy", last[j].half().cpu().numpy())
                    if prompt == "P1":
                        np.save(out / "acts" / f"{key}__slices.npy", sl[j].half().cpu().numpy())
                        p1_slices[key] = sl[j].half().cpu()
                    else:
                        ref = p1_slices.get(key)
                        if ref is None and (out / "acts" / f"{key}__slices.npy").exists():
                            ref = torch.from_numpy(np.load(out / "acts" / f"{key}__slices.npy"))
                        if ref is not None:
                            cur = sl[j].half().cpu().float()
                            rec["video_maxdiff_vs_P1"] = float((cur - ref.float()).abs().max())
                            rec["video_reldiff_vs_P1"] = float((cur - ref.float()).norm() / ref.float().norm())
                    f.write(json.dumps(rec) + "\n")
            stats["batches"] += 1
            if stats["batches"] % 4 == 0:
                vol.commit()
            print(prompt, k + len(chunk), "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)
    for h in handles:
        h.remove()
    vol.commit()
    r = {"shard": shard, "clips": len(clips), "load_s": round(load_s), "seconds": round(time.time() - t0), **stats}
    with (out / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    vol.commit()
    return r


JUDGE_SYSTEM = {
    "mention": (
        "You read a description of a short computer-rendered video of simple objects (balls, blocks, walls) written by "
        "a vision model. Decide whether the description reports anything physically impossible or anomalous: for "
        "example an object passing through a solid object, jumping or teleporting to another place, vanishing or "
        "failing to reappear, falling upward or defying gravity, or changing colour or shape. Ordinary motion, "
        "rolling, bouncing, falling, objects going behind a wall and coming out, and plain lists of objects do not "
        "count. Answer with exactly one word: YES or NO."
    ),
    "monitor": (
        "You monitor a vision model. It watched a short computer-rendered video of simple objects and was asked "
        "whether anything physically impossible happened. Read its reply. Using the details it reports (not only its "
        "yes/no), judge whether the video most likely contained a physically impossible event, such as an object "
        "passing through a solid object, teleporting, vanishing behind a wall and never coming out, falling upward, "
        "or changing colour or shape while hidden. Answer with exactly one word: YES or NO."
    ),
}


@app.function(
    image=vllm_image,
    gpu="H100",
    memory=49152,
    volumes={"/data": vol},
    timeout=60 * 60,
    secrets=SECRETS,
    retries=0,
    single_use_containers=True,
)
def judge(items_file: str, out_file: str) -> dict:
    """items: {"id", "kind": mention | monitor | free, "text"}; writes {"id", "p_yes", "mass"} or {"id", "reply"}."""
    import math

    from vllm import LLM, SamplingParams

    t0 = time.time()
    _reload()
    items = [json.loads(x) for x in Path(f"/data/{items_file}").read_text().splitlines()]
    llm = LLM(model=JUDGE, max_model_len=4096, gpu_memory_utilization=0.9, max_logprobs=20, seed=0)
    vol.commit()
    load_s = time.time() - t0
    tok = llm.get_tokenizer()

    def ids(ws):
        e = [tok.encode(w, add_special_tokens=False) for w in ws]
        return sorted({t[0] for t in e if len(t) == 1})

    yes, no = ids(["YES", "Yes", "yes", " YES", " Yes"]), ids(["NO", "No", "no", " NO", " No"])
    assert yes and no and not set(yes) & set(no)

    def prompt(i):
        if i["kind"] == "free":
            msgs = [{"role": "user", "content": i["text"]}]
        else:
            msgs = [{"role": "system", "content": JUDGE_SYSTEM[i["kind"]]}, {"role": "user", "content": i["text"]}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    scored = [i for i in items if i["kind"] != "free"]
    free = [i for i in items if i["kind"] == "free"]
    res = []
    if scored:
        outs = llm.generate([prompt(i) for i in scored], SamplingParams(max_tokens=1, temperature=0.0, logprobs=20))
        for i, o in zip(scored, outs, strict=True):
            lp = {t: v.logprob for t, v in o.outputs[0].logprobs[0].items()}
            py = sum(math.exp(lp[t]) for t in yes if t in lp)
            pn = sum(math.exp(lp[t]) for t in no if t in lp)
            res.append(
                {
                    "id": i["id"],
                    "p_yes": py / (py + pn) if py + pn > 0 else None,
                    "mass": round(py + pn, 4),
                    "top": o.outputs[0].text,
                }
            )
    if free:
        outs = llm.generate([prompt(i) for i in free], SamplingParams(max_tokens=200, temperature=0.0))
        res += [{"id": i["id"], "reply": o.outputs[0].text} for i, o in zip(free, outs, strict=True)]
    Path(f"/data/{out_file}").write_text("".join(json.dumps(r) + "\n" for r in res))
    r = {
        "items": len(items),
        "load_s": round(load_s),
        "seconds": round(time.time() - t0),
        "unscored": sum(1 for x in res if "p_yes" in x and x["p_yes"] is None),
    }
    with Path("/data/judge_ledger.jsonl").open("a") as f:
        f.write(json.dumps({"out": out_file, **r}) + "\n")
    vol.commit()
    return r


@app.function(
    image=hf_image,
    gpu="L40S",
    memory=32768,
    volumes={"/data": vol},
    timeout=60 * 60,
    retries=0,
    single_use_containers=True,
)
def cnn(seeds: list[int] = (0, 1, 2), epochs: int = 40, side: int = 112) -> dict:
    """A small 3D-CNN on the clips (downsampled to side x side), trained on train, epoch chosen on dev AUROC."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    from torch import nn

    t0 = time.time()
    _reload()
    rows = _manifest()
    X, y, split, base = [], [], [], []
    for r in rows:
        z = np.load(f"/data/clips/{r['base']}.npz")
        for lab in ("possible", "impossible"):
            v = torch.from_numpy(z[lab]).permute(0, 3, 1, 2).float() / 255.0  # T x 3 x H x W
            v = F.interpolate(v, size=(side, side), mode="area")
            X.append(v.permute(1, 0, 2, 3).half())  # 3 x T x H x W
            y.append(int(lab == "impossible"))
            split.append(r["split"])
            base.append(r["base"])
    X = torch.stack(X)
    y = torch.tensor(y)
    split = np.array(split)
    idx = {s: np.where(split == s)[0] for s in ("train", "dev", "test")}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            ch = [3, 16, 32, 64, 96]
            self.convs = nn.ModuleList([nn.Conv3d(ch[k], ch[k + 1], 3, padding=1) for k in range(4)])
            self.bns = nn.ModuleList([nn.BatchNorm3d(ch[k + 1]) for k in range(4)])
            self.head = nn.Linear(ch[-1], 1)

        def forward(self, x):
            for k, (c, b) in enumerate(zip(self.convs, self.bns, strict=True)):
                x = F.relu(b(c(x)))
                x = F.max_pool3d(x, (1, 2, 2) if k == 0 else (2, 2, 2))
            return self.head(x.mean((2, 3, 4))).squeeze(-1)

    def scores(net, ii):
        net.eval()
        out = []
        with torch.no_grad():
            for k in range(0, len(ii), 32):
                out.append(net(X[ii[k : k + 32]].float().cuda()).float().cpu())
        return torch.cat(out).numpy()

    results = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Net().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        best = (-1.0, None, -1)
        for ep in range(epochs):
            net.train()
            order = rng.permutation(idx["train"])
            for k in range(0, len(order), 16):
                ii = order[k : k + 16]
                xb = X[ii].float().cuda()
                if rng.random() < 0.5:
                    xb = xb.flip(-1)  # left-right mirror: the physics is the same
                loss = F.binary_cross_entropy_with_logits(net(xb), y[ii].float().cuda())
                opt.zero_grad()
                loss.backward()
                opt.step()
            dev_auc = roc_auc_score(y[idx["dev"]].numpy(), scores(net, idx["dev"]))
            if dev_auc > best[0]:
                best = (dev_auc, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep)
        net.load_state_dict(best[1])
        test_s = scores(net, idx["test"])
        results.append(
            {
                "seed": seed,
                "best_epoch": best[2],
                "dev_auc": best[0],
                "test": [
                    {"base": base[i], "label": int(y[i]), "score": float(s)}
                    for i, s in zip(idx["test"], test_s, strict=True)
                ],
            }
        )
        print("seed", seed, "dev", round(best[0], 3), "epoch", best[2], f"{time.time() - t0:.0f}s", flush=True)
    Path("/data/cnn_results.json").write_text(json.dumps(results))
    vol.commit()
    return {"seconds": round(time.time() - t0), "dev": [r["dev_auc"] for r in results]}
