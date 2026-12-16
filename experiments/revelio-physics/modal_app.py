"""The GPU step of revelio-physics, on Modal (profile albertlieyingadrian, app and volume `revelio-physics`).

    MODAL_PROFILE=albertlieyingadrian modal deploy modal_app.py        # then: python run.py <step>

inspect  (CPU) the token layout of one two-clip prompt (two videos, 8 slices x 196 tokens each). No GPU.
score    Qwen3-VL-8B-Instruct (transformers, bf16, H100), prefill only, no generation. Two kinds of item:
           pair    Video 1 = clip a, Video 2 = clip b, then a forced-choice question; returns the first-token
                   log-probabilities of "1" and "2" and their total probability mass.
           single  one clip under World models Ep 6's P1 prompt (video first); returns the mean of its video tokens
                   at the output of decoder layer 20 (Ep 6's probe site), 4096 numbers.

The clip loading, resizing and processor call are copied from Ep 6's modal_app.py (`../vlm-impossible-physics/`),
which stays unchanged.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = "revelio-physics"
VLM = "Qwen/Qwen3-VL-8B-Instruct"
PROBE_LAYER = 19  # 0-based block index = output of layer 20, Ep 6's selected probe layer
SIZE = 448
EP6_P1 = "Is anything physically impossible in this video? Answer yes or no, then explain."
FORCED = {
    "FC1": "Exactly one of these two videos shows something physically impossible; the other is physically possible. "
    "Which video shows the physically impossible event? Answer with just the number: 1 or 2.",
    "FC2": "The two videos are identical until one moment. After it, exactly one of them shows something physically "
    "impossible (an object passing through a solid, jumping to another place, vanishing, falling upward, or changing "
    "colour or shape); the other stays physically possible. Which video shows the physically impossible event? "
    "Answer with just the number: 1 or 2.",
}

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
    )
    .env(ENV)
)
META = {"fps": 15.0, "total_num_frames": 16, "frames_indices": list(range(16)), "duration": 16 / 15}


def _reload() -> None:
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"volume reload skipped: {e}", flush=True)


_CACHE: dict = {}


def _video(path: str, label: str):
    import numpy as np
    from PIL import Image

    if path not in _CACHE:
        if len(_CACHE) > 64:
            _CACHE.clear()
        z = np.load(f"/data/{path}")
        _CACHE[path] = {k: z[k] for k in ("possible", "impossible")}
    clip = _CACHE[path][label]
    return np.stack([np.asarray(Image.fromarray(f).resize((SIZE, SIZE), Image.BICUBIC)) for f in clip])


def _processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(VLM)


def _content(kind: str, prompt: str) -> list:
    if kind == "single":
        return [{"type": "video"}, {"type": "text", "text": EP6_P1}]
    return [
        {"type": "text", "text": "Video 1:"},
        {"type": "video"},
        {"type": "text", "text": "Video 2:"},
        {"type": "video"},
        {"type": "text", "text": FORCED[prompt]},
    ]


def _inputs(proc, kind: str, prompt: str, videos_per_row: list[list]):
    text = proc.apply_chat_template(
        [{"role": "user", "content": _content(kind, prompt)}], tokenize=False, add_generation_prompt=True
    )
    flat = [v for row in videos_per_row for v in row]
    return proc(
        text=[text] * len(videos_per_row),
        videos=flat,
        video_metadata=[{**META, "width": SIZE, "height": SIZE} for _ in flat],
        do_sample_frames=False,
        return_tensors="pt",
        padding=False,
    )


def _runs(ids: list[int], vid: int) -> list[int]:
    runs, cur = [], 0
    for t in ids:
        if t == vid:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    return runs


@app.function(image=hf_image, cpu=2, memory=8192, volumes={"/data": vol}, timeout=20 * 60, secrets=SECRETS)
def inspect(path: str = "clips/teleport_100.npz", prompt: str = "FC1") -> dict:
    _reload()
    proc = _processor()
    tok = proc.tokenizer
    vid = tok.convert_tokens_to_ids("<|video_pad|>")
    out = {}
    for kind in ("pair", "single"):
        row = [_video(path, "impossible"), _video(path, "possible")] if kind == "pair" else [_video(path, "possible")]
        inp = _inputs(proc, kind, prompt, [row])
        ids = inp["input_ids"][0].tolist()
        out[kind] = {
            "n_tokens": len(ids),
            "video_runs": _runs(ids, vid),
            "grid": inp["video_grid_thw"].tolist(),
            "text": tok.decode([t for t in ids if t != vid]),
        }
    out["digit_ids"] = {d: tok.encode(d, add_special_tokens=False) for d in ("1", "2", " 1", " 2")}
    vol.commit()
    return out


@app.function(
    image=hf_image,
    gpu="H100",
    memory=65536,
    volumes={"/data": vol},
    timeout=60 * 60,
    secrets=SECRETS,
    retries=0,
    single_use_containers=True,
)
def score(items_file: str, tag: str, shard: int = 0, n_shards: int = 1, batch: int = 8) -> dict:
    import numpy as np
    import torch
    from transformers import Qwen3VLForConditionalGeneration

    t0 = time.time()
    _reload()
    items = [json.loads(x) for x in Path(f"/data/{items_file}").read_text().splitlines()][shard::n_shards]
    out = Path(f"/data/out/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    scores_path, feats_path = out / f"scores_{shard}.jsonl", out / f"feats_{shard}.npz"
    done = set()
    if scores_path.exists():
        done = {json.loads(x)["id"] for x in scores_path.read_text().splitlines()}
    feats: dict = {}
    if feats_path.exists():
        z = np.load(feats_path)
        feats = dict(zip([str(i) for i in z["ids"]], z["x"], strict=True))
    items = [i for i in items if i["id"] not in done and i["id"] not in feats]
    proc = _processor()
    tok = proc.tokenizer
    one, two = tok.convert_tokens_to_ids("1"), tok.convert_tokens_to_ids("2")
    assert tok.encode("1", add_special_tokens=False) == [one] and tok.encode("2", add_special_tokens=False) == [two]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    load_s = time.time() - t0
    vid_id = model.config.video_token_id
    cap: dict = {}

    def hook(module, args, output):
        cap["h"] = output[0] if isinstance(output, tuple) else output

    model.model.language_model.layers[PROBE_LAYER].register_forward_hook(hook)
    groups: dict = {}
    for it in items:
        groups.setdefault((it["kind"], it.get("prompt", "")), []).append(it)
    n_done = 0
    stats = {"pairs": 0, "singles": 0, "batches": 0}
    for (kind, prompt), its in groups.items():
        bs = batch if kind == "pair" else 2 * batch
        for k in range(0, len(its), bs):
            chunk = its[k : k + bs]
            rows = [[_video(*it["a"]), _video(*it["b"])] if kind == "pair" else [_video(*it["a"])] for it in chunk]
            inp = _inputs(proc, kind, prompt, rows).to("cuda")
            assert bool(inp["attention_mask"].all()), "rows differ in length"
            ids = inp["input_ids"]
            pos = (ids[0] == vid_id).nonzero().flatten()
            assert len(pos) == 196 * 8 * (2 if kind == "pair" else 1), len(pos)
            cap.clear()
            with torch.inference_mode():
                o = model(**inp, logits_to_keep=1)
            if kind == "pair":
                lp = torch.log_softmax(o.logits[:, -1, :].float(), -1)
                top = lp.argmax(-1).tolist()
                with scores_path.open("a") as f:
                    for j, it in enumerate(chunk):
                        l1, l2 = float(lp[j, one]), float(lp[j, two])
                        rec = {"id": it["id"], "lp1": l1, "lp2": l2, "mass": float(np.exp(l1) + np.exp(l2))}
                        rec["top"] = tok.decode([top[j]])
                        f.write(json.dumps(rec) + "\n")
                stats["pairs"] += len(chunk)
            else:
                h = cap["h"][:, pos, :].float().mean(1).half().cpu().numpy()
                for j, it in enumerate(chunk):
                    feats[it["id"]] = h[j]
                stats["singles"] += len(chunk)
            n_done += len(chunk)
            stats["batches"] += 1
            if stats["batches"] % 10 == 0:
                if feats:
                    np.savez(feats_path, ids=np.array(list(feats)), x=np.stack(list(feats.values())))
                vol.commit()
                print(kind, prompt, n_done, "/", len(items), f"{time.time() - t0:.0f}s", flush=True)
    if feats:
        np.savez(feats_path, ids=np.array(list(feats)), x=np.stack(list(feats.values())))
    r = {"tag": tag, "shard": shard, "items": len(items), "load_s": round(load_s), "seconds": round(time.time() - t0)}
    r.update(stats)
    with (out / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    vol.commit()
    return r
