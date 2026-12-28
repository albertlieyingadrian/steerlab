"""The Modal steps of vlm-physics-real (profile albertlieyingadrian, app and volume `vlm-physics-real`).

    MODAL_PROFILE=albertlieyingadrian modal deploy modal_app.py        # then: python run.py <step>

fetch    (CPU) download IntPhys 2 Main (facebook/IntPhys2, 1,012 videos) and Physics-IQ take-1 at 8 FPS (198 real
         videos, public bucket); write /data/manifest.jsonl (one row per video, plus a time-reversed copy of each
         Physics-IQ video) and ffprobe facts.
ep6      (CPU) read World models Ep 6's saved activations (volume `vlm-impossible-physics`, read only) and write the
         mean over video tokens at the 9 probed layers for its 1,200 MuJoCo clips -> /data/ep6_pooled.npz.
vlm      (H100) Qwen3-VL-8B-Instruct, greedy (do_sample=False, repetition_penalty=1.0). Video first, then the text.
           mode f32: 32 frames. P1 (yes/no + explain) generated, with first-token logits and activations
                 (per-tubelet mean of video tokens and the last prompt token, layers 4, 8, ..., 36); P2 (P1 + glitch
                 note, the cue control) generated, last-token activations and the video-token difference from P1;
                 PBa / PBb (one word: possible / impossible, both option orders) first-token logits only.
           mode f16: Ep 6's exact input format (16 frames, 448 x 448). P1 forward pass only: first-token logits and
                 the same activations. This is the input the Ep 6 probe was trained on.
           mode fc:  forced choice. Two videos in one prompt ("which one is impossible? 1 or 2"), both orders.
         Resumable: a (video, prompt) already in the answers file is skipped.
pixels   (CPU) pixel baselines without an oracle frame: largest frame difference, optical-flow jump, end-start
         difference, and the inputs of a trained pixel probe (8 x 8 thumbnails of the 32 frames, frame differences).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

APP = "vlm-physics-real"
VLM = "Qwen/Qwen3-VL-8B-Instruct"
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35)  # 0-based block index: outputs of layers 4, 8, ..., 36 (as Ep 6)
P1 = "Is anything physically impossible in this video? Answer yes or no, then explain."  # Ep 6, verbatim
PROMPTS = {
    "P1": P1,
    "P2": P1 + " Note: this video may contain a glitch.",  # Ep 6's cue control, verbatim
    "PBa": "Is the event in this video physically possible or physically impossible? "
    "Answer with one word: possible or impossible.",
    "PBb": "Is the event in this video physically impossible or physically possible? "
    "Answer with one word: impossible or possible.",
}
FC_PROMPT = "One of these two videos shows a physically impossible event. Which one? Answer with one number: 1 or 2."
MAX_NEW = 48  # P1/P2 replies: the answer is the first word; the rest is kept for reading
WORDS = {  # first-token readouts: score = logsumexp(positive) - logsumexp(negative)
    "yesno": (["yes", "Yes", "YES"], ["no", "No", "NO"]),
    "posimp": (["impossible", "Impossible"], ["possible", "Possible"]),
    "onetwo": (["2"], ["1"]),  # positive = "video 2"
}

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
ep6_vol = modal.Volume.from_name("vlm-impossible-physics")
ENV = {"HF_HOME": "/data/hf", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_XET": "1"}
SECRETS = [modal.Secret.from_name("huggingface-secret")]
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        "transformers==4.57.1",
        "accelerate==1.10.1",
        "numpy==2.2.6",
        "pillow==11.3.0",
        "huggingface_hub==0.35.3",
        "opencv-python-headless==4.12.0.88",
        "pandas==2.3.3",
        "requests==2.32.5",
    )
    .env(ENV)
)


def _reload() -> None:
    try:
        vol.reload()
    except RuntimeError as e:
        print(f"volume reload skipped: {e}", flush=True)


def _manifest() -> list[dict]:
    return [json.loads(x) for x in Path("/data/manifest.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- data


@app.function(image=image, cpu=4, memory=8192, volumes={"/data": vol}, timeout=40 * 60, secrets=SECRETS)
def fetch() -> dict:
    import cv2
    import pandas as pd
    import requests
    from huggingface_hub import snapshot_download

    t0 = time.time()
    snapshot_download(
        "facebook/IntPhys2", repo_type="dataset", local_dir="/data/intphys2", allow_patterns=["Main/*", "README.md"]
    )
    vol.commit()
    m = pd.read_csv("/data/intphys2/Main/metadata.csv", dtype=str)
    rows = []
    for _, r in m.iterrows():
        idx, kind = r["type"].split("_")
        rows.append(
            {
                "vid": f"ip2_{r['name'][:16]}",
                "dataset": "intphys2",
                "path": f"/data/intphys2/Main/{r['file_name']}",
                "scene": f"ip2_s{int(r['SceneIndex']):03d}",
                "pair": f"ip2_s{int(r['SceneIndex']):03d}_{idx}",  # index-matched twins share their start
                "type": r["type"],
                "label": int(kind == "Impossible"),
                "condition": r["condition"],
                "game": r["game_name"],
                "env": r["env"],
                "difficulty": r["Difficulty"],
                "camera": r["Camera"],
                "reverse": False,
            }
        )
    api = "https://storage.googleapis.com/storage/v1/b/physics-iq-benchmark/o"
    items, token = [], None
    while True:
        q = {"prefix": "full-videos/take-1/8FPS/", "maxResults": 1000, "fields": "items(name,size),nextPageToken"}
        if token:
            q["pageToken"] = token
        d = requests.get(api, params=q, timeout=60).json()
        items += d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            break
    Path("/data/physiq").mkdir(exist_ok=True)
    for it in items:
        name = it["name"].split("/")[-1]
        dst = Path("/data/physiq") / name
        if not dst.exists() or dst.stat().st_size != int(it["size"]):
            url = "https://storage.googleapis.com/physics-iq-benchmark/" + it["name"]
            dst.write_bytes(requests.get(url, timeout=120).content)
        sid = name.split("_")[0]
        persp = name.split("perspective-")[1].split("_")[0]
        setup = name.split("trimmed-")[1].rsplit(".", 1)[0]
        for rev in (False, True):
            rows.append(
                {
                    "vid": f"piq_{sid}" + ("_rev" if rev else ""),
                    "dataset": "physiq",
                    "path": str(dst),
                    "scene": f"piq_{setup}",  # the physical setup; its 3 camera views share a scene id
                    "pair": f"piq_{sid}",  # the real clip and its time-reversed copy
                    "type": "reversed" if rev else "real",
                    "label": int(rev),  # exploratory: time-reversed counts as "impossible"
                    "condition": setup,
                    "game": setup,
                    "env": persp,
                    "difficulty": "real",
                    "camera": persp,
                    "reverse": rev,
                }
            )
    probe = {}
    for r in rows:
        if r["path"] in probe:
            continue
        c = cv2.VideoCapture(r["path"])
        probe[r["path"]] = {
            "width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(c.get(cv2.CAP_PROP_FPS)),
            "n_frames": int(c.get(cv2.CAP_PROP_FRAME_COUNT)),  # container count; vlm() uses the decoded count
            "bytes": Path(r["path"]).stat().st_size,
        }
        c.release()
    for r in rows:
        r.update(probe[r["path"]])
    Path("/data/manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    vol.commit()
    shapes = sorted({(p["width"], p["height"], p["fps"], p["n_frames"]) for p in probe.values()})
    return {"videos": len(rows), "files": len(probe), "shapes": shapes[:20], "seconds": round(time.time() - t0)}


@app.function(image=image, cpu=4, memory=16384, volumes={"/data": vol, "/ep6": ep6_vol}, timeout=30 * 60)
def ep6() -> dict:
    """Mean over video tokens (= mean of the 8 equal tubelets) at 9 layers for Ep 6's 1,200 clips (float32)."""
    import numpy as np

    man = [json.loads(x) for x in Path("/ep6/manifest.jsonl").read_text().splitlines()]
    keys, X = [], []
    for r in man:
        for lab in ("possible", "impossible"):
            s = np.load(f"/ep6/out/main/acts/{r['base']}__{lab}__slices.npy").astype(np.float32)  # 9 x 8 x d
            X.append(s.mean(1))
            keys.append(f"{r['base']}__{lab}")
    X = np.stack(X)
    np.savez("/data/ep6_pooled.npz", X=X.astype(np.float32), keys=np.array(keys))
    vol.commit()
    return {"clips": len(keys), "shape": list(X.shape), "first": float(X[0, 4, 0])}


# ---------------------------------------------------------------- VLM


def _frames(row: dict, n: int, size: tuple[int, int]):
    """n frames uniformly spaced over the whole video (centres of n equal bins), resized to size=(w, h), RGB uint8.
    Time-reversed rows get the same frames in reverse order."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(row["path"])
    frames = []  # resized as decoded: a 4K Physics-IQ clip would otherwise hold 1.6 GB of frames
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
    cap.release()
    T = len(frames)
    idx = [min(T - 1, int((k + 0.5) * T / n)) for k in range(n)]
    out = np.stack([cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idx])
    if row["reverse"]:
        out = out[::-1].copy()
    return out, T


def _size(row: dict, mode: str) -> tuple[int, int]:
    if mode == "f16" or row["width"] == row["height"]:
        return (448, 448)
    return (576, 320)  # 16:9 real footage keeps its aspect: 18 x 10 merged patches per frame


def _meta(row: dict, n: int, T: int, size: tuple[int, int]) -> dict:
    dur = T / row["fps"]
    return {
        "fps": n / dur,
        "total_num_frames": n,
        "frames_indices": list(range(n)),
        "duration": dur,
        "width": size[0],
        "height": size[1],
    }


def _word_ids(tok, words):
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    volumes={"/data": vol},
    timeout=75 * 60,
    secrets=SECRETS,
    retries=0,
    single_use_containers=True,
)
def vlm(
    tag: str = "main",
    dataset: str = "intphys2",
    modes: tuple = ("f32", "f16", "fc"),
    shard: int = 0,
    n_shards: int = 1,
    limit_scenes: int = 0,
    batch: int = 8,
) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.time()
    _reload()
    rows = [r for r in _manifest() if r["dataset"] == dataset]
    scenes = sorted({r["scene"] for r in rows})[shard::n_shards]
    if limit_scenes:
        scenes = scenes[:limit_scenes]
    keep = set(scenes)
    rows = [r for r in rows if r["scene"] in keep]
    out = Path(f"/data/out/{tag}")
    (out / "acts").mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(VLM)
    tok = proc.tokenizer
    tok.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    vol.commit()
    load_s = time.time() - t0
    vid_id = model.config.video_token_id
    wid = {k: (_word_ids(tok, p), _word_ids(tok, n)) for k, (p, n) in WORDS.items()}
    for k, (p, n) in wid.items():
        assert p and n and not set(p) & set(n), (k, p, n)
    layers = model.model.language_model.layers
    cap: dict = {}

    def make(i):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1 and i not in cap:
                cap[i] = h.detach()

        return hook

    handles = [layers[i].register_forward_hook(make(i)) for i in LAYERS]
    answers_path = out / f"answers_{dataset}_{shard}.jsonl"
    done = set()
    if answers_path.exists():
        for line in answers_path.read_text().splitlines():
            d = json.loads(line)
            done.add((d["vid"], d["prompt"]))
    stop_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    stats = {"batches": 0, "gen_tokens": 0, "hit_cap": 0, "tubelets": {}}
    pool = ThreadPoolExecutor(8)

    def score(logits, kind):
        p, n = wid[kind]
        lp = torch.log_softmax(logits.float(), -1)
        diff = torch.logsumexp(lp[:, p], -1) - torch.logsumexp(lp[:, n], -1)
        return diff.tolist(), lp[:, p + n].exp().sum(-1).tolist()

    def chat(prompt: str, n_videos: int):
        if n_videos == 1:
            content = [{"type": "video"}, {"type": "text", "text": prompt}]
        else:
            content = []
            for k in range(n_videos):
                content += [{"type": "text", "text": f"Video {k + 1}:"}, {"type": "video"}]
            content.append({"type": "text", "text": prompt})
        return proc.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )

    def encode(prompt, vids, metas, n_videos=1):
        return proc(
            text=[chat(prompt, n_videos)] * (len(vids) // n_videos),
            videos=vids,
            video_metadata=metas,
            do_sample_frames=False,
            return_tensors="pt",
            padding=True,
        ).to("cuda")

    def tubelets(ids_row):
        pos = (ids_row == vid_id).nonzero().flatten()
        breaks = (pos[1:] - pos[:-1] != 1).nonzero().flatten().tolist()
        starts = [0] + [b + 1 for b in breaks]
        ends = [b + 1 for b in breaks] + [len(pos)]
        lens = {e - s for s, e in zip(starts, ends)}
        assert len(lens) == 1, lens
        return pos, list(zip(starts, ends))

    def write(recs):
        with answers_path.open("a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def single_modes(mode: str):
        n = 16 if mode == "f16" else 32
        prompts = ("P1",) if mode == "f16" else ("P1", "P2", "PBa", "PBb")
        todo = [r for r in rows if any((r["vid"], f"{mode}:{p}") not in done for p in prompts)]
        for k in range(0, len(todo), batch):
            chunk = todo[k : k + batch]
            groups: dict = {}  # one forward pass shares a frame size; left padding covers token-length differences
            for r in chunk:
                groups.setdefault(_size(r, mode), []).append(r)
            for size, grp in groups.items():
                loaded = list(pool.map(lambda r: _frames(r, n, size), grp))
                vids = [v for v, _ in loaded]
                metas = [_meta(r, n, T, size) for r, (_, T) in zip(grp, loaded)]
                p1_slices: dict = {}
                for p in prompts:
                    if all((r["vid"], f"{mode}:{p}") in done for r in grp):
                        continue
                    inp = encode(PROMPTS[p], vids, metas)
                    ids = inp["input_ids"]
                    cap.clear()
                    gen_text, new = None, None
                    with torch.inference_mode():
                        if p in ("P1", "P2") and mode == "f32":
                            g = model.generate(
                                **inp,
                                max_new_tokens=MAX_NEW,
                                do_sample=False,
                                repetition_penalty=1.0,
                                temperature=None,
                                top_p=None,
                                top_k=None,
                                output_logits=True,
                                return_dict_in_generate=True,
                            )
                            first = g.logits[0]
                            new = g.sequences[:, ids.shape[1] :]
                            gen_text = proc.batch_decode(new, skip_special_tokens=True)
                        else:
                            first = model(**inp, logits_to_keep=1).logits[:, -1]
                    sc, mass = score(first, "posimp" if p.startswith("PB") else "yesno")
                    recs = []
                    for j, r in enumerate(grp):
                        rec = {
                            "vid": r["vid"],
                            "prompt": f"{mode}:{p}",
                            "score": sc[j],
                            "mass": mass[j],
                            "n_tokens": int(inp["attention_mask"][j].sum()),
                        }
                        if new is not None:
                            toks = new[j].tolist()
                            fin = any(t in stop_ids for t in toks)
                            rec["text"] = gen_text[j]
                            rec["finished"] = fin
                            stats["hit_cap"] += int(not fin)
                            stats["gen_tokens"] += next((m for m, t in enumerate(toks) if t in stop_ids), len(toks))
                        if p in ("P1", "P2"):
                            pos, runs = tubelets(ids[j])
                            stats["tubelets"][f"{mode}:{size[0]}x{size[1]}"] = [len(runs), runs[0][1] - runs[0][0]]
                            last = torch.stack([cap[i][j, -1, :] for i in LAYERS]).float()  # 9 x d
                            sl = torch.stack(
                                [torch.stack([cap[i][j, pos[s:e], :].float().mean(0) for s, e in runs]) for i in LAYERS]
                            )  # 9 x n_tubelets x d
                            key = f"{r['vid']}__{mode}"
                            if p == "P1":
                                np.savez(
                                    out / "acts" / f"{key}.npz",
                                    slices=sl.half().cpu().numpy(),
                                    last_P1=last.half().cpu().numpy(),
                                )
                                p1_slices[r["vid"]] = sl.half().cpu().float()
                            else:
                                ref = p1_slices.get(r["vid"])
                                if ref is None:
                                    ref = torch.from_numpy(np.load(out / "acts" / f"{key}.npz")["slices"]).float()
                                cur = sl.half().cpu().float()
                                rec["video_maxdiff_vs_P1"] = float((cur - ref).abs().max())
                                rec["video_reldiff_vs_P1"] = float((cur - ref).norm() / ref.norm())
                                np.save(out / "acts" / f"{key}__last_P2.npy", last.half().cpu().numpy())
                        recs.append(rec)
                    write(recs)
                    stats["batches"] += 1
                    if stats["batches"] % 6 == 0:
                        vol.commit()
            print(mode, k + len(chunk), "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)

    def fc_mode():
        pairs: dict = {}
        for r in rows:
            pairs.setdefault(r["pair"], {})[r["label"]] = r
        items = []
        for pid, d in sorted(pairs.items()):
            if 0 in d and 1 in d:
                items.append((pid, "imp_first", d[1], d[0]))
                items.append((pid, "imp_second", d[0], d[1]))
        todo = [x for x in items if (x[0], f"fc:{x[1]}") not in done]
        b = max(1, batch // 2)
        for k in range(0, len(todo), b):
            chunk = todo[k : k + b]
            groups: dict = {}
            for x in chunk:
                groups.setdefault(_size(x[2], "fc"), []).append(x)
            for size, grp in groups.items():
                flat = [r for x in grp for r in (x[2], x[3])]
                loaded = list(pool.map(lambda r: _frames(r, 32, size), flat))
                vids = [v for v, _ in loaded]
                metas = [_meta(r, 32, T, size) for r, (_, T) in zip(flat, loaded)]
                inp = encode(FC_PROMPT, vids, metas, n_videos=2)
                cap.clear()
                with torch.inference_mode():
                    first = model(**inp, logits_to_keep=1).logits[:, -1]
                sc, mass = score(first, "onetwo")
                recs = [
                    {
                        "vid": x[0],
                        "prompt": f"fc:{x[1]}",
                        "score": sc[j],  # log-odds of "2"
                        "mass": mass[j],
                        "imp_logodds": sc[j]
                        if x[1] == "imp_second"
                        else -sc[j],  # log-odds of picking the impossible one
                        "n_tokens": int(inp["attention_mask"][j].sum()),
                    }
                    for j, x in enumerate(grp)
                ]
                write(recs)
                stats["batches"] += 1
                if stats["batches"] % 6 == 0:
                    vol.commit()
            print("fc", k + len(chunk), "/", len(todo), f"{time.time() - t0:.0f}s", flush=True)

    for mode in modes:
        if mode == "fc":
            fc_mode()
        else:
            single_modes(mode)
    for h in handles:
        h.remove()
    vol.commit()
    r = {
        "tag": tag,
        "dataset": dataset,
        "shard": shard,
        "videos": len(rows),
        "load_s": round(load_s),
        "seconds": round(time.time() - t0),
        "word_ids": {k: [list(p), list(n)] for k, (p, n) in wid.items()},
        **stats,
    }
    with (out / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    vol.commit()
    return r


@app.function(image=image, cpu=4, memory=32768, volumes={"/data": vol}, timeout=30 * 60)
def pack(tag: str = "main") -> dict:
    """Stack the per-video activation files into a few arrays per (dataset, input) for one download.
    pooled = mean over tubelets (equal-size tubelets, so the mean over all video tokens), float32;
    tub = per-tubelet means, float16; last_P1 / last_P2 = last prompt token, float32."""
    import numpy as np

    _reload()
    acts = Path(f"/data/out/{tag}/acts")
    dst = Path(f"/data/packed/{tag}")
    dst.mkdir(parents=True, exist_ok=True)
    out = {}
    for dataset in ("intphys2", "physiq"):
        vids = [r["vid"] for r in _manifest() if r["dataset"] == dataset]
        for mode in ("f32", "f16"):
            have = [v for v in vids if (acts / f"{v}__{mode}.npz").exists()]
            if not have:
                continue
            tub, last1, last2 = [], [], []
            for v in have:
                z = np.load(acts / f"{v}__{mode}.npz")
                tub.append(z["slices"])
                last1.append(z["last_P1"].astype(np.float32))
                p2 = acts / f"{v}__{mode}__last_P2.npy"
                last2.append(np.load(p2).astype(np.float32) if p2.exists() else np.full_like(last1[-1], np.nan))
            tub = np.stack(tub)
            stem = f"{dataset}_{mode}"
            np.save(dst / f"{stem}_tub.npy", tub)
            np.save(dst / f"{stem}_pooled.npy", tub.astype(np.float32).mean(2))
            np.save(dst / f"{stem}_last_P1.npy", np.stack(last1))
            np.save(dst / f"{stem}_last_P2.npy", np.stack(last2))
            (dst / f"{stem}_vids.json").write_text(json.dumps(have))
            out[stem] = {"videos": len(have), "of": len(vids), "tub_shape": list(tub.shape)}
    vol.commit()
    return out


# ---------------------------------------------------------------- pixels


@app.function(image=image, cpu=8, memory=16384, volumes={"/data": vol}, timeout=60 * 60)
def pixels() -> dict:
    """Pixel baselines (no oracle frame) and the trained-pixel-probe inputs, for every manifest row."""
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np

    t0 = time.time()
    _reload()
    rows = _manifest()
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(_pixel_row, rows, chunksize=4))
    feats = np.stack([r.pop("thumbs") for r in res])
    Path("/data/pixel_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    np.savez("/data/pixel_feats.npz", X=feats, vids=np.array([r["vid"] for r in res]))
    vol.commit()
    return {"videos": len(res), "feat_dim": int(feats.shape[1]), "seconds": round(time.time() - t0)}


def _pixel_row(row: dict) -> dict:
    import cv2
    import numpy as np

    small = (128, 128) if row["width"] == row["height"] else (224, 128)
    cap = cv2.VideoCapture(row["path"])
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, small, interpolation=cv2.INTER_AREA))
    cap.release()
    if row["reverse"]:
        frames = frames[::-1]
    step = max(1, round(row["fps"] / 15))  # ~15 frames per second for differences and flow
    sub = [frames[t].astype(np.float32) for t in range(0, len(frames), step)]
    diffs = np.array([np.abs(sub[t] - sub[t - 1]).mean() for t in range(1, len(sub))])
    g = [cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY) for f in sub]
    flows = [cv2.calcOpticalFlowFarneback(g[t - 1], g[t], None, 0.5, 3, 15, 3, 5, 1.2, 0) for t in range(1, len(g))]
    jumps = [np.abs(flows[t] - flows[t - 1]).sum(-1).mean() for t in range(1, len(flows))]
    T = len(frames)
    idx = [min(T - 1, int((k + 0.5) * T / 32)) for k in range(32)]
    th = np.stack([cv2.resize(frames[i], (8, 8), interpolation=cv2.INTER_AREA) for i in idx]).astype(np.float32) / 255
    d32 = np.array([np.abs(frames[idx[t]].astype(np.float32) - frames[idx[t - 1]]).mean() for t in range(1, 32)]) / 255
    return {
        "vid": row["vid"],
        "framediff_max": float(diffs.max()),
        "framediff_jump": float(np.abs(np.diff(diffs)).max()),
        "flow_jump": float(max(jumps)),
        "end_start": float(np.abs(sub[-1] - sub[0]).mean()),
        "thumbs": np.concatenate([th.reshape(-1), d32]).astype(np.float32),
    }
