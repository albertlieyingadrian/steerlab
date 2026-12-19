"""Every GPU step (COSTS MONEY: one L40S), on Modal.

modal run modal_app.py::fetch                    # videos -> volume (CPU)
modal run modal_app.py::main --what jepa|vlm [--limit 4]
modal run modal_app.py::past --out past.pkl     # amendment A1
"""

from __future__ import annotations

from pathlib import Path

import modal

JEPA, VLM = "facebook/vjepa2-vitl-fpc64-256", "Qwen/Qwen3-VL-8B-Instruct"
P, LAYERS = 256, (12, 16, 20, 24, 28, 32)
QUESTION = "Does this video follow physical common sense? Answer with one word, Yes or No."
HERE = Path(__file__).parent
app = modal.App("jepa-critic")
vol = modal.Volume.from_name("jepa-critic", create_if_missing=True)
pairs = modal.Volume.from_name("vlm-impossible-physics")
hf = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.13.0",
        "torchvision",
        "transformers==5.24.1",
        "accelerate",
        "numpy",
        "pillow",
        "opencv-python-headless",
    )
    .env({"HF_HOME": "/hf", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
)
VOLS = {"/data": vol, "/pairs": pairs, "/hf": hf}


def read(path: str, fps: float = 8.0, seconds: float = 6.0):
    """Frames at 8 a second, even count, squashed to 256 x 256."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    rate, frames = cap.get(cv2.CAP_PROP_FPS), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f[..., ::-1], (256, 256), interpolation=cv2.INTER_AREA))
    n = int(min(len(frames) / rate, seconds) * fps) // 2 * 2
    at = np.round(np.arange(n) * rate / fps).astype(int).clip(0, len(frames) - 1)
    return np.stack(frames)[at]


def clips(limit: int):
    """(name, frames) for every clip: matched pairs, generated videos, videos broken on purpose."""
    import json

    import numpy as np

    lists = json.loads(Path("/data/lists.json").read_text())
    for base in lists["pairs"][: limit or None]:
        z = np.load(f"/pairs/clips/{base}.npz")
        for k in ("possible", "impossible"):
            yield f"{base}/{k}", z[k]
    for v in lists["generated"][: limit or None]:
        yield v, read(f"/data/videos/{v}.mp4")
    for v in lists["clean"][: limit or None]:
        x = read(f"/data/videos/{v}.mp4")
        h = len(x) // 2
        order = np.random.default_rng(0).permutation(len(x) - h)
        yield f"{v}/clean", x
        yield f"{v}/reversed", x[::-1].copy()
        yield f"{v}/frozen", np.concatenate([x[:h], np.repeat(x[h - 1 : h], len(x) - h, 0)])
        yield f"{v}/shuffled", np.concatenate([x[:h], x[h:][order]])


@app.function(image=image, cpu=4.0, volumes=VOLS, timeout=1800)
def download(urls: dict, lists: dict) -> list:
    import json
    import urllib.parse
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    Path("/data/videos").mkdir(exist_ok=True)

    def get(item):
        v, url = item
        out = Path(f"/data/videos/{v}.mp4")
        safe = urllib.parse.quote(url, safe="".join(chr(c) for c in range(33, 127)))
        for _ in range(4):
            if out.exists() and out.stat().st_size > 1000:
                return None
            try:
                req = urllib.request.Request(safe, headers={"User-Agent": "research-client"})
                out.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            except (OSError, ValueError):
                continue
        return None if out.exists() and out.stat().st_size > 1000 else v

    with ThreadPoolExecutor(16) as pool:
        bad = [v for v in pool.map(get, urls.items()) if v]
    Path("/data/lists.json").write_text(json.dumps(lists))
    vol.commit()
    return bad


@app.function(image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=100 * 60, retries=0, volumes=VOLS)
def jepa(limit: int = 0, part: int = 0, parts: int = 1) -> str:
    import pickle
    import time

    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModel

    net = AutoModel.from_pretrained(JEPA, dtype=torch.float32).cuda().eval()
    torch.manual_seed(0)
    blank = AutoModel.from_config(AutoConfig.from_pretrained(JEPA), dtype=torch.float32).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).cuda()
    places = {id(m): m.predictor.embeddings.forward for m in (net, blank)}

    def encode(m, x):  # B x T x 3 x H x W
        with torch.autocast("cuda", torch.bfloat16):
            return m(x, skip_predictor=True).last_hidden_state

    def norm(h):  # the predictor is trained to hit layer-normalised features
        h = h.float()
        return torch.nn.functional.layer_norm(h, h.shape[-1:]).reshape(len(h), -1, P, h.shape[-1])

    def predict(m, h, n, ahead, token):
        place = places[id(m)]
        m.predictor.embeddings.forward = lambda x, c, t, *_, **__: place(x, c, t, mask_index=token)
        a = torch.arange(n * P).cuda()[None].expand(len(h), -1)
        b = torch.arange(n * P, (n + ahead) * P).cuda()[None].expand(len(h), -1)
        with torch.autocast("cuda", torch.bfloat16):
            p = m.predictor(encoder_hidden_states=h, context_mask=[a], target_mask=[b]).last_hidden_state
        return p.float().reshape(len(h), ahead, P, -1)

    def err(p, t):  # (mean over patches, mean of the 5% worst patches)
        e = (p - t).abs().mean(-1).flatten(1)
        return torch.stack([e.mean(1), e.topk(e.shape[1] // 20, 1).values.mean(1)], 1).cpu().numpy()

    path = Path(f"/data/jepa{'_smoke' if limit else ''}_{part}.pkl")
    out, t0 = pickle.loads(path.read_bytes()) if path.exists() and not limit else {}, time.time()
    with torch.inference_mode():
        for i, (name, v) in enumerate(clips(limit)):
            if i % parts != part or name in out:
                continue
            x = (torch.tensor(v).cuda().permute(0, 3, 1, 2)[None].float() / 255 - mean) / std
            T, row = len(v) // 2, {}
            for tag, seen, ahead in (("short", 4, 2), ("long", 8, 4)):
                spots = list(range(2, T - ahead + 1))
                for n in sorted({min(s, seen) for s in spots}):
                    group = [s for s in spots if min(s, seen) == n]
                    for j in range(0, len(group), 8):
                        g = group[j : j + 8]
                        ctx = torch.cat([x[:, 2 * (s - n) : 2 * s] for s in g])
                        win = torch.cat([x[:, 2 * (s - n) : 2 * (s + ahead)] for s in g])
                        still = torch.cat([ctx, ctx[:, -1:].expand(-1, 2 * ahead, -1, -1, -1)], 1)
                        h, true = encode(net, ctx), norm(encode(net, win))[:, n:]
                        got = {
                            "surprise": err(predict(net, h, n, ahead, 1), true),
                            "small": err(predict(net, h, n, ahead, 0), true),
                            "copy": err(norm(encode(net, still))[:, n:], true),
                        }
                        if tag == "short":
                            # the same first predicted step, its target encoded without any later frame
                            so_far = norm(encode(net, torch.cat([x[:, 2 * (s - n) : 2 * s + 2] for s in g])))[:, n:]
                            got["leakfree"] = err(predict(net, h, n, 1, 1), so_far)
                            got["blank"] = err(
                                predict(blank, encode(blank, ctx), n, ahead, 1), norm(encode(blank, win))[:, n:]
                            )
                        for k, e in got.items():
                            row.setdefault(f"{tag}_{k}", {}).update(dict(zip(g, e, strict=True)))
            row = {k: np.stack([d[s] for s in sorted(d)]) for k, d in row.items()}
            for k, m in (("feat", net), ("feat_blank", blank)):
                f = norm(encode(m, x))[0]
                step = (f[1:] - f[:-1]).abs().mean((0, 1))
                row[k] = torch.stack([f.mean((0, 1)), f.amax(1).mean(0), step]).half().cpu().numpy()
            out[name] = row
            if len(out) % 100 == 0:
                path.write_bytes(pickle.dumps(out))
                vol.commit()
                print(i, name, v.shape, np.round(row["short_surprise"][:, 0], 3).tolist(), f"{time.time() - t0:.0f}s")
    path.write_bytes(pickle.dumps(out))
    vol.commit()
    return str(path)


@app.function(image=image, gpu="L40S", cpu=4.0, memory=32768, timeout=60 * 60, retries=0, volumes=VOLS)
def one_past(rows: list) -> bytes:
    """Amendment A1. rows: (base, kind, violation frame). One shared past, one prediction, two futures."""
    import pickle

    import numpy as np
    import torch
    from transformers import AutoModel

    net = AutoModel.from_pretrained(JEPA, dtype=torch.float32).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1).cuda()
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1).cuda()
    place = net.predictor.embeddings.forward

    def encode(frames):
        x = (torch.tensor(frames).cuda().permute(0, 3, 1, 2)[None].float() / 255 - mean) / std
        with torch.autocast("cuda", torch.bfloat16):
            return net(x, skip_predictor=True).last_hidden_state

    def norm(h):
        return torch.nn.functional.layer_norm(h.float(), h.shape[-1:]).reshape(-1, P, h.shape[-1])

    made = []
    with torch.inference_mode():
        for base, kind, v in rows:
            z, n = np.load(f"/pairs/clips/{base}.npz"), v // 2
            a, b = z["possible"], z["impossible"]
            assert (a[: 2 * n] == b[: 2 * n]).all()
            h, T = encode(a[: 2 * n]), len(a) // 2
            guess = []
            for token in (1, 0):
                net.predictor.embeddings.forward = lambda x, c, t, *_, _k=token, **__: place(x, c, t, mask_index=_k)
                spots = [torch.arange(i * P, j * P).cuda()[None] for i, j in ((0, n), (n, T))]
                with torch.autocast("cuda", torch.bfloat16):
                    p = net.predictor(encoder_hidden_states=h, context_mask=[spots[0]], target_mask=[spots[1]])
                guess.append(p.last_hidden_state.float().reshape(T - n, P, -1))
            still = np.concatenate([a[: 2 * n], np.repeat(a[2 * n - 1 : 2 * n], 2 * (T - n), 0)])
            guess.append(norm(encode(still))[n:])
            made.append(
                (base, kind, n, torch.stack(guess).half().cpu(), [norm(encode(x))[n:].half().cpu() for x in (a, b)])
            )
        out, rng = {}, np.random.default_rng(0)
        for base, kind, n, guess, futures in made:
            A, B = (f.float().cuda() for f in futures)
            spot = (A - B).abs().mean(-1).topk(8, dim=1).indices

            def score(g, A=A, B=B, spot=spot):  # -> (all patches, 8 patches) x (to possible, to impossible)
                e = torch.stack([(g - f).abs().mean(-1) for f in (A, B)])
                few = torch.gather(e, 2, spot[None].expand(2, -1, -1))
                return torch.stack([e.mean((1, 2)), few.mean((1, 2))]).cpu().numpy()

            others = [m for m in made if m[1] == kind and m[2] == n and m[0] != base]
            pick = [others[i] for i in rng.permutation(len(others))[:8]]
            out[base] = {
                "n": n,
                "own": np.stack([score(g.float().cuda()) for g in guess]),
                "borrowed": np.stack([np.stack([score(g.float().cuda()) for g in m[3]]) for m in pick]).mean(0),
            }
    return pickle.dumps(out)


@app.function(image=image, gpu="L40S", cpu=4.0, memory=49152, timeout=60 * 60, retries=0, volumes=VOLS)
def vlm(limit: int = 0) -> str:
    import pickle

    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(VLM)
    net = Qwen3VLForConditionalGeneration.from_pretrained(VLM, dtype=torch.bfloat16, device_map="cuda").eval()
    hf.commit()
    text = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": QUESTION}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    tok, out = proc.tokenizer, {}
    ids = {w: [tok.encode(s, add_special_tokens=False)[0] for s in (w, w.lower())] for w in ("Yes", "No")}
    with torch.inference_mode():
        for i, (name, v) in enumerate(clips(limit)):
            if name.endswith("possible"):
                continue  # matched pairs already have this readout in vlm-impossible-physics
            meta = {"fps": 8.0, "total_num_frames": len(v), "frames_indices": list(range(len(v)))}
            meta |= {"duration": len(v) / 8, "width": 256, "height": 256}
            x = proc(text=[text], videos=[v], video_metadata=[meta], do_sample_frames=False, return_tensors="pt")
            got = net(**x.to("cuda"), output_hidden_states=True)
            p = got.logits[0, -1].float().softmax(-1)
            spot = x["input_ids"][0] == net.config.video_token_id
            out[name] = {
                "yes": p[ids["Yes"]].sum().item(),
                "no": p[ids["No"]].sum().item(),
                "feat": np.stack([got.hidden_states[k][0, spot].float().mean(0).half().cpu().numpy() for k in LAYERS]),
                "tokens": int(spot.sum()),
            }
            if i % 100 == 0:
                print(i, name, out[name]["yes"], out[name]["no"], out[name]["tokens"])
    path = f"/data/vlm{'_smoke' if limit else ''}.pkl"
    Path(path).write_bytes(pickle.dumps(out))
    vol.commit()
    return path


@app.local_entrypoint()
def fetch():
    import csv
    import json

    old = HERE.parent
    rows = list(csv.DictReader((old / "physics-judge/results/items.csv").open()))
    clean = list(csv.DictReader((old / "physics-judge/results/trap_sources.csv").open()))
    names = (old / "vlm-impossible-physics/results/manifest.jsonl").read_text().splitlines()
    lists = {
        "pairs": [json.loads(x)["base"] for x in names],
        "generated": [r["video"] for r in rows],
        "clean": [r["video"] for r in clean],
    }
    print("missing:", download.remote({r["video"]: r["video_url"] for r in rows + clean}, lists))


@app.local_entrypoint()
def past(out: str):
    import json

    rows = [json.loads(x) for x in (HERE.parent / "vlm-impossible-physics/results/manifest.jsonl").open()]
    Path(out).write_bytes(one_past.remote([(r["base"], r["vtype"], r["v"]) for r in rows]))


@app.local_entrypoint()
def main(what: str, limit: int = 0):
    print({"jepa": jepa, "vlm": vlm}[what].remote(limit))
