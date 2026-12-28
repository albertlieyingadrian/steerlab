"""The GPU step of vlm-violation-patching, on Modal (profile albertlieyingadrian, app and volume `vlm-violation-patching`).

    MODAL_PROFILE=albertlieyingadrian modal deploy modal_app.py        # then: python run.py <step>

patch   Qwen3-VL-8B-Instruct (transformers 4.57.1, bf16, H100), prefill only. For each matched pair of World models Ep 6
        (`../vlm-impossible-physics/`), activation patching between the possible and the impossible twin at the outputs
        of decoder layers 12, 20 and 28 (0-based blocks 11, 19, 27), in two prompt formats:
          single  Ep 6's P1 prompt (video first, "Is anything physically impossible...? Answer yes or no..."). Readouts:
                  first-token log-probabilities of Yes/No, and Ep 6's layer-20 probes on the per-slice mean video tokens.
          pair    two-clip forced choice ("Video 1:" clip "Video 2:" clip, "Which video shows the physically impossible
                  event? Answer with just the number: 1 or 2."), both orders. Readout: first-token log P("1"), P("2").
        One clean pass per pair captures every donor state; then one batch per (pair, format, direction or order,
        layer) holds one row per condition (PREREG.md lists them). Resumable by pair. With checks=True it also writes
        greedy replies (repetition_penalty=1.0) and a tiled-vs-processor input check (the smoke step).

The clip loading, resizing and processor call are copied from Ep 6's modal_app.py and revelio-physics' modal_app.py,
which stay unchanged.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import modal

APP = "vlm-violation-patching"
VLM = "Qwen/Qwen3-VL-8B-Instruct"
LAYERS = (11, 19, 27)  # 0-based block index = outputs of layers 12, 20, 28
PROBE_BLOCK = 19  # output of layer 20, Ep 6's probe site
SIZE = 448
SLICE = 196  # video tokens per temporal slice (14 x 14 after 2 x 2 merge); 8 slices per clip
P1 = "Is anything physically impossible in this video? Answer yes or no, then explain."
FC1 = (
    "Exactly one of these two videos shows something physically impossible; the other is physically possible. "
    "Which video shows the physically impossible event? Answer with just the number: 1 or 2."
)
SINGLE_CONDS = ("NONE", "V_all", "V_first", "V_late", "TXT", "RND_dir", "RND_pair", "ALL")
PAIR_CONDS = ("NONE", "SWAP_V", "V_first", "V_late", "NONV", "TXT", "RND_dir", "RND_pair", "ALL")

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


def _video(base: str, label: str):
    import numpy as np
    from PIL import Image

    key = (base, label)
    if key not in _CACHE:
        if len(_CACHE) > 16:
            _CACHE.clear()
        clip = np.load(f"/data/clips/{base}.npz")[label]
        _CACHE[key] = np.stack([np.asarray(Image.fromarray(f).resize((SIZE, SIZE), Image.BICUBIC)) for f in clip])
    return _CACHE[key]


def _content(fmt: str) -> list:
    if fmt == "single":
        return [{"type": "video"}, {"type": "text", "text": P1}]
    return [
        {"type": "text", "text": "Video 1:"},
        {"type": "video"},
        {"type": "text", "text": "Video 2:"},
        {"type": "video"},
        {"type": "text", "text": FC1},
    ]


def _inputs(proc, fmt: str, rows: list[list]):
    text = proc.apply_chat_template(
        [{"role": "user", "content": _content(fmt)}], tokenize=False, add_generation_prompt=True
    )
    flat = [v for row in rows for v in row]
    return proc(
        text=[text] * len(rows),
        videos=flat,
        video_metadata=[{**META, "width": SIZE, "height": SIZE} for _ in flat],
        do_sample_frames=False,
        return_tensors="pt",
        padding=False,
    )


def _tile(inp, B: int) -> dict:
    """B copies of a one-row input: per-row tensors repeat on dim 0; the flattened video patches repeat as a block."""
    return {k: v.repeat(B, *([1] * (v.dim() - 1))) for k, v in inp.items()}


@app.function(image=hf_image, cpu=4, memory=16384, volumes={"/data": vol}, timeout=40 * 60, secrets=SECRETS)
def download() -> dict:
    """Fetch the model weights onto the volume in a cheap CPU step, and report the token layout of one item."""
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    t0 = time.time()
    path = snapshot_download(VLM)
    vol.commit()
    proc = AutoProcessor.from_pretrained(VLM)
    vid = proc.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    it = json.loads(Path("/data/items.jsonl").read_text().splitlines()[0])
    out = {"path": path, "seconds": round(time.time() - t0)}
    for fmt, rows in (
        ("single", [[_video(it["base"], "possible")]]),
        ("pair", [[_video(it["base"], "impossible"), _video(it["base"], "possible")]]),
    ):
        ids = _inputs(proc, fmt, rows)["input_ids"][0].tolist()
        runs, cur = [], 0
        for t in ids:
            if t == vid:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        out[fmt] = {
            "n_tokens": len(ids),
            "video_runs": runs,
            "text": proc.tokenizer.decode([t for t in ids if t != vid]),
        }
    return out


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
def patch(tag: str, shard: int = 0, n_shards: int = 1, limit: int = 0, checks: bool = False) -> dict:
    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.time()
    _reload()
    items = [json.loads(x) for x in Path("/data/items.jsonl").read_text().splitlines()][shard::n_shards]
    if limit:
        items = items[:limit]
    out = Path(f"/data/out/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / f"patch_{shard}.jsonl"
    done = set()
    if res_path.exists():
        done = {json.loads(x)["base"] for x in res_path.read_text().splitlines()}
    todo = [it for it in items if it["base"] not in done]

    proc = AutoProcessor.from_pretrained(VLM)
    tok = proc.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    vol.commit()
    load_s = time.time() - t0
    vid_id = model.config.video_token_id

    def one_id(w):
        e = tok.encode(w, add_special_tokens=False)
        return e[0] if len(e) == 1 else None

    yes_ids = sorted({i for i in (one_id(w) for w in ("Yes", "yes", "YES")) if i is not None})
    no_ids = sorted({i for i in (one_id(w) for w in ("No", "no", "NO")) if i is not None})
    one, two = one_id("1"), one_id("2")
    assert yes_ids and no_ids and one is not None and two is not None

    pz = np.load("/data/probes.npz")
    P = {k: torch.tensor(pz[k], device="cuda", dtype=torch.float32) for k in pz.files}

    # one hook per patched layer: replace the masked positions (if a patch is set), then capture (if asked)
    state: dict = {"patch": {}, "capture": set(), "probe": False}
    cap: dict = {}

    def make(li):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] <= 1:
                return None
            p = state["patch"].get(li)
            if p is not None:
                mask, src = p
                h = torch.where(mask[..., None], src, h)
            if li in state["capture"]:
                cap[li] = h.detach().clone()
            if li == PROBE_BLOCK and state["probe"]:
                cap["probe"] = h.detach()
            if p is None:
                return None
            return (h, *output[1:]) if isinstance(output, tuple) else h

        return hook

    layers = model.model.language_model.layers
    for li in LAYERS:
        layers[li].register_forward_hook(make(li))

    def forward(inp, patch=None, capture=(), probe=False):
        state["patch"], state["capture"], state["probe"] = patch or {}, set(capture), probe
        cap.pop("probe", None)
        with torch.inference_mode():
            o = model(**inp, logits_to_keep=1, use_cache=False)
        state["patch"], state["capture"], state["probe"] = {}, set(), False
        return torch.log_softmax(o.logits[:, -1, :].float(), -1)

    def probe_readout(vpos):
        h = cap["probe"][:, vpos, :].float()  # B x 1568 x d
        S = h.view(h.shape[0], 8, SLICE, -1).mean(2)  # B x 8 x d

        def proj(name):
            return ((S - P[f"{name}__mean"]) / P[f"{name}__scale"]) @ P[f"{name}__coef"]

        return {
            "pm": proj("mean"),  # mean-probe score = pm.mean(1) + mean__intercept
            "ps": proj("shuf"),
            "pt": proj("tubelet") + P["tubelet__intercept"],
            "S": S,
        }

    def single_rec(lp, pr, j):
        return {
            "ly": float(torch.logsumexp(lp[j, yes_ids], 0)),
            "ln": float(torch.logsumexp(lp[j, no_ids], 0)),
            "top": tok.decode([int(lp[j].argmax())]),
            "pm": [round(float(x), 4) for x in pr["pm"][j]],
            "ps": [round(float(x), 4) for x in pr["ps"][j]],
            "pt": [round(float(x), 4) for x in pr["pt"][j]],
        }

    def pair_rec(lp, j):
        return {"l1": float(lp[j, one]), "l2": float(lp[j, two]), "top": tok.decode([int(lp[j].argmax())])}

    def rnd_src(h_r, h_t, mask_row, seed):
        """h_r plus a random direction at each masked token, scaled to the norm of the twin difference there."""
        g = torch.Generator(device="cuda").manual_seed(seed)
        idx = mask_row.nonzero().flatten()
        diff = (h_t[idx] - h_r[idx]).float()
        u = torch.randn(diff.shape, generator=g, device="cuda", dtype=torch.float32)
        u = u / u.norm(dim=-1, keepdim=True)
        src = h_r.clone()
        src[idx] = (h_r[idx].float() + diff.norm(dim=-1, keepdim=True) * u).to(h_r.dtype)
        return src

    def seed_of(*parts) -> int:
        return zlib.crc32("|".join(map(str, parts)).encode())

    def bool_mask(L, *groups):
        m = torch.zeros(L, dtype=torch.bool, device="cuda")
        for g_ in groups:
            m[g_] = True
        return m

    stats = {"pairs": 0, "batches": 0, "rows": 0}
    feats_path = out / f"clean_slices_{shard}.npz"
    feats: dict = dict(np.load(feats_path)) if feats_path.exists() else {}
    check_out: dict = {}

    for n_it, it in enumerate(todo):
        base, T, donor = it["base"], int(it["tubelet"]), it["donor"]
        t_pair = time.time()
        rec: dict = {"base": base, "tubelet": T, "donor": donor, "single": {}, "pair": {}}
        vids = [
            _video(base, "possible"),
            _video(base, "impossible"),
            _video(donor, "possible"),
            _video(donor, "impossible"),
        ]

        # ---------- single format: rows P, I, P_donor, I_donor ----------
        inp4 = _inputs(proc, "single", [[v] for v in vids]).to("cuda")
        assert bool(inp4["attention_mask"].all())
        ids = inp4["input_ids"]
        L = ids.shape[1]
        vpos = (ids[0] == vid_id).nonzero().flatten()
        assert len(vpos) == 8 * SLICE, len(vpos)
        lp = forward(inp4, capture=LAYERS, probe=True)
        pr = probe_readout(vpos)
        clean_caps = {li: cap[li] for li in LAYERS}
        assert clean_caps[LAYERS[0]].shape[:2] == (4, L)
        rec["single"]["clean"] = [single_rec(lp, pr, j) for j in range(4)]
        for j, lab in enumerate(("possible", "impossible")):
            feats[f"{base}__{lab}"] = pr["S"][j].half().cpu().numpy()
        sl = [vpos[SLICE * k : SLICE * (k + 1)] for k in range(8)]
        is_vid = bool_mask(L, vpos)
        after = torch.arange(L, device="cuda") >= int(vpos[SLICE * T])
        masks = {
            "NONE": bool_mask(L, *sl[:T]),  # pre-violation slices: identical in the twins, so a no-op
            "V_all": bool_mask(L, *sl[T:]),
            "V_first": bool_mask(L, sl[T]),
            "V_late": bool_mask(L, *sl[T + 1 :]),
            "TXT": after & ~is_vid,  # timestamp tokens between later slices, and the question after the video
            "RND_dir": bool_mask(L, *sl[T:]),
            "RND_pair": bool_mask(L, *sl[T:]),
            "ALL": after,
        }
        one_inp = {k: v[:1] for k, v in inp4.items() if k != "pixel_values_videos"}
        per_vid = inp4["pixel_values_videos"].shape[0] // 4
        for direction, (r, t, rp) in {"P<-I": (0, 1, 2), "I<-P": (1, 0, 3)}.items():
            row_inp = dict(one_inp)
            row_inp["pixel_values_videos"] = inp4["pixel_values_videos"][r * per_vid : (r + 1) * per_vid]
            row_inp["video_grid_thw"] = inp4["video_grid_thw"][r : r + 1]
            tiled = _tile(row_inp, len(SINGLE_CONDS))
            rec["single"][direction] = {}
            for li in LAYERS:
                C = clean_caps[li]
                src = torch.stack(
                    [
                        rnd_src(C[r], C[t], masks[c], seed_of(base, "single", direction, li))
                        if c == "RND_dir"
                        else (C[rp] if c == "RND_pair" else C[t])
                        for c in SINGLE_CONDS
                    ]
                )
                mask = torch.stack([masks[c] for c in SINGLE_CONDS])
                lp = forward(tiled, patch={li: (mask, src)}, probe=True)
                pr = probe_readout(vpos)
                rec["single"][direction][str(li + 1)] = {c: single_rec(lp, pr, j) for j, c in enumerate(SINGLE_CONDS)}
                stats["batches"] += 1
                stats["rows"] += len(SINGLE_CONDS)
                del src
        del clean_caps

        # ---------- pair format: rows (I,P), (P,I), (I,P)_donor, (P,I)_donor ----------
        Pv, Iv, Pd, Id = vids
        inp4 = _inputs(proc, "pair", [[Iv, Pv], [Pv, Iv], [Id, Pd], [Pd, Id]]).to("cuda")
        assert bool(inp4["attention_mask"].all())
        ids = inp4["input_ids"]
        L = ids.shape[1]
        vpos = (ids[0] == vid_id).nonzero().flatten()
        assert len(vpos) == 16 * SLICE, len(vpos)
        lp = forward(inp4, capture=LAYERS)
        clean_caps = {li: cap[li] for li in LAYERS}
        rec["pair"]["clean"] = {o: pair_rec(lp, j) for j, o in enumerate(("IP", "PI", "IP_donor", "PI_donor"))}
        s1 = [vpos[SLICE * k : SLICE * (k + 1)] for k in range(8)]
        s2 = [vpos[SLICE * (8 + k) : SLICE * (9 + k)] for k in range(8)]
        is_vid = bool_mask(L, vpos)
        after = torch.arange(L, device="cuda") >= int(vpos[SLICE * T])
        masks = {
            "NONE": bool_mask(L, *s1[:T]),  # slot-1 pre-violation slices: identical across the two orders, a no-op
            "SWAP_V": bool_mask(L, *s1[T:], *s2[T:]),
            "V_first": bool_mask(L, s1[T], s2[T]),
            "V_late": bool_mask(L, *s1[T + 1 :], *s2[T + 1 :]),
            "NONV": bool_mask(L, *s2[:T]),  # slot-2 pre-violation slices: differ only through attention to video 1
            "TXT": after & ~is_vid,
            "RND_dir": bool_mask(L, *s1[T:], *s2[T:]),
            "RND_pair": bool_mask(L, *s1[T:], *s2[T:]),
            "ALL": after,
        }
        one_inp = {k: v[:1] for k, v in inp4.items() if k != "pixel_values_videos"}
        per_row = inp4["pixel_values_videos"].shape[0] // 4
        for order, (r, t, rp) in {"IP": (0, 1, 2), "PI": (1, 0, 3)}.items():
            row_inp = dict(one_inp)
            row_inp["pixel_values_videos"] = inp4["pixel_values_videos"][r * per_row : (r + 1) * per_row]
            row_inp["video_grid_thw"] = inp4["video_grid_thw"][2 * r : 2 * r + 2]
            tiled = _tile(row_inp, len(PAIR_CONDS))
            if checks and n_it == 0 and order == "IP":  # tiled inputs must equal the processor's own
                ref = _inputs(proc, "pair", [[Iv, Pv], [Iv, Pv]])
                two_rows = _tile(row_inp, 2)
                check_out["tile_equal"] = all(
                    torch.equal(ref[k].cuda(), two_rows[k])
                    for k in ("input_ids", "pixel_values_videos", "video_grid_thw")
                )
            rec["pair"][order] = {}
            for li in LAYERS:
                C = clean_caps[li]
                src = torch.stack(
                    [
                        rnd_src(C[r], C[t], masks[c], seed_of(base, "pair", order, li))
                        if c == "RND_dir"
                        else (C[rp] if c == "RND_pair" else C[t])
                        for c in PAIR_CONDS
                    ]
                )
                mask = torch.stack([masks[c] for c in PAIR_CONDS])
                lp = forward(tiled, patch={li: (mask, src)})
                rec["pair"][order][str(li + 1)] = {c: pair_rec(lp, j) for j, c in enumerate(PAIR_CONDS)}
                stats["batches"] += 1
                stats["rows"] += len(PAIR_CONDS)
                del src
        del clean_caps
        torch.cuda.empty_cache()

        rec["seconds"] = round(time.time() - t_pair, 1)
        with res_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        stats["pairs"] += 1
        if stats["pairs"] % 5 == 0 or n_it == len(todo) - 1:
            np.savez(feats_path, **feats)
            vol.commit()
        print(base, f"{rec['seconds']}s", f"total {time.time() - t0:.0f}s", flush=True)

    if checks and todo:  # greedy replies: is the first word the first-token argmax? repetition_penalty=1.0
        it = todo[0]
        gens = {}
        for fmt, rows, names in (
            ("single", [[_video(it["base"], "possible")], [_video(it["base"], "impossible")]], ["P", "I"]),
            (
                "pair",
                [
                    [_video(it["base"], "impossible"), _video(it["base"], "possible")],
                    [_video(it["base"], "possible"), _video(it["base"], "impossible")],
                ],
                ["IP", "PI"],
            ),
        ):
            inp = _inputs(proc, fmt, rows).to("cuda")
            with torch.inference_mode():
                g = model.generate(
                    **inp,
                    max_new_tokens=40,
                    do_sample=False,
                    repetition_penalty=1.0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
            texts = proc.batch_decode(g[:, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            gens.update({f"{fmt}_{n}": t for n, t in zip(names, texts)})
        check_out["greedy"] = gens
        check_out["yes_ids"], check_out["no_ids"], check_out["digit_ids"] = yes_ids, no_ids, [one, two]
        check_out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        (out / f"checks_{shard}.json").write_text(json.dumps(check_out, indent=1))

    r = {
        "tag": tag,
        "shard": shard,
        "pairs_total": len(items),
        "load_s": round(load_s),
        "seconds": round(time.time() - t0),
    }
    r.update(stats)
    with (out / "ledger.jsonl").open("a") as f:
        f.write(json.dumps(r) + "\n")
    vol.commit()
    return r


# ---------------------------------------------------------------------------------------------------------------------
# Follow-up (PREREG.md, amendment A3): swap only one direction's component of the violation-slice video tokens.
# Two-clip format only, layers 12 and 20. `patch` above is the main run's step and is left unchanged.
# ---------------------------------------------------------------------------------------------------------------------
DIR_CONDS = {
    11: ("NONE", "SWAP_V", "PDIR", "PORTH", "DMDIR", "RSWAP", "RMATCH0", "RMATCH1", "RMATCH2", "P20AT12"),
    19: ("NONE", "SWAP_V", "PDIR", "PORTH", "DMDIR", "RSWAP", "RMATCH0", "RMATCH1", "RMATCH2"),
}


def component_src(h_r, h_t, kind: str, u, v=None):
    """New states for the recipient tokens h_r (n x d), given the twin's h_t at the same positions (float32 math).

    PDIR    h_r + ((h_t - h_r) . u) u          swap only the component along unit u
    PORTH   h_t - ((h_t - h_r) . u) u          swap everything except that component
    RMATCH  h_r + ((h_t - h_r) . u) v          the same signed size, along another unit vector v
    """
    d = h_t.float() - h_r.float()
    a = (d @ u)[:, None]
    if kind == "PDIR":
        return h_r.float() + a * u
    if kind == "PORTH":
        return h_t.float() - a * u
    if kind == "RMATCH":
        return h_r.float() + a * v
    raise ValueError(kind)


def _patch_dir(tag: str, limit: int, checks: bool) -> dict:
    import numpy as np
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    t0 = time.time()
    _reload()
    items = [json.loads(x) for x in Path("/data/items.jsonl").read_text().splitlines()]
    if limit:
        items = items[:limit]
    out = Path(f"/data/out/{tag}")
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "dir_0.jsonl"
    done = {json.loads(x)["base"] for x in res_path.read_text().splitlines()} if res_path.exists() else set()
    todo = [it for it in items if it["base"] not in done]

    proc = AutoProcessor.from_pretrained(VLM)
    tok = proc.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        VLM, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    load_s = time.time() - t0
    vid_id = model.config.video_token_id
    one, two = (tok.encode(w, add_special_tokens=False) for w in ("1", "2"))
    assert len(one) == 1 and len(two) == 1
    one, two = one[0], two[0]

    dz = np.load("/data/directions.npz")
    Dv = {k: torch.tensor(dz[k], device="cuda", dtype=torch.float32) for k in dz.files}
    pz = np.load("/data/probes.npz")
    w20 = torch.tensor(pz["mean__coef"] / pz["mean__scale"], device="cuda", dtype=torch.float32)  # raw-space, unscaled
    U = {11: Dv["probe12"], 19: Dv["probe20"]}
    M = {11: Dv["diffmean12"], 19: Dv["diffmean20"]}
    Q = {11: Dv["rswap12"], 19: Dv["rswap20"]}
    RM = {11: Dv["rmatch12"], 19: Dv["rmatch20"]}

    state: dict = {"patch": {}, "capture": set()}
    cap: dict = {}

    def make(li):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] <= 1:
                return None
            p = state["patch"].get(li)
            if p is not None:
                mask, src = p
                h = torch.where(mask[..., None], src, h)
            if li in state["capture"]:
                cap[li] = h.detach().clone()
            if p is None:
                return None
            return (h, *output[1:]) if isinstance(output, tuple) else h

        return hook

    layers = model.model.language_model.layers
    for li in (11, 19):
        layers[li].register_forward_hook(make(li))

    def forward(inp, patch=None, capture=()):
        state["patch"], state["capture"] = patch or {}, set(capture)
        with torch.inference_mode():
            o = model(**inp, logits_to_keep=1, use_cache=False)
        state["patch"], state["capture"] = {}, set()
        return torch.log_softmax(o.logits[:, -1, :].float(), -1)

    def bool_mask(L, *groups):
        m = torch.zeros(L, dtype=torch.bool, device="cuda")
        for g_ in groups:
            m[g_] = True
        return m

    def probe20(h20, viol1, viol2):
        """Ep 6's layer-20 probe projection (raw w = coef / scale) of each slot's violation-slice tokens, per row."""
        return [
            [round(float(x), 4) for x in (h20[:, viol1, :].float() @ w20).mean(1)],
            [round(float(x), 4) for x in (h20[:, viol2, :].float() @ w20).mean(1)],
        ]

    stats = {"pairs": 0, "batches": 0, "rows": 0}
    check_out: dict = {"projection_error": [], "size_vs_swap": {}}
    for n_it, it in enumerate(todo):
        base, T = it["base"], int(it["tubelet"])
        t_pair = time.time()
        rec: dict = {"base": base, "tubelet": T, "pair": {}, "size": {}, "probe20": {}}
        Pv, Iv = _video(base, "possible"), _video(base, "impossible")
        inp2 = _inputs(proc, "pair", [[Iv, Pv], [Pv, Iv]]).to("cuda")
        assert bool(inp2["attention_mask"].all())
        ids = inp2["input_ids"]
        L = ids.shape[1]
        vpos = (ids[0] == vid_id).nonzero().flatten()
        assert len(vpos) == 16 * SLICE, len(vpos)
        s1 = [vpos[SLICE * k : SLICE * (k + 1)] for k in range(8)]
        s2 = [vpos[SLICE * (8 + k) : SLICE * (9 + k)] for k in range(8)]
        viol1, viol2 = torch.cat(s1[T:]), torch.cat(s2[T:])
        lp = forward(inp2, capture=(11, 19))
        clean = {li: cap[li] for li in (11, 19)}
        rec["pair"]["clean"] = {
            o: {"l1": float(lp[j, one]), "l2": float(lp[j, two]), "top": tok.decode([int(lp[j].argmax())])}
            for j, o in enumerate(("IP", "PI"))
        }
        rec["probe20"]["clean"] = probe20(clean[19], viol1, viol2)
        m_none = bool_mask(L, *s1[:T])
        m_viol = bool_mask(L, *s1[T:], *s2[T:])
        idx = m_viol.nonzero().flatten()
        one_inp = {k: v[:1] for k, v in inp2.items() if k != "pixel_values_videos"}
        per_row = inp2["pixel_values_videos"].shape[0] // 2
        for order, (r, t) in {"IP": (0, 1), "PI": (1, 0)}.items():
            row_inp = dict(one_inp)
            row_inp["pixel_values_videos"] = inp2["pixel_values_videos"][r * per_row : (r + 1) * per_row]
            row_inp["video_grid_thw"] = inp2["video_grid_thw"][2 * r : 2 * r + 2]
            rec["pair"][order], rec["size"][order], rec["probe20"][order] = {}, {}, {}
            for li, conds in DIR_CONDS.items():
                C = clean[li]
                hr, ht = C[r][idx], C[t][idx]
                u = U[li]
                news = {
                    "PDIR": component_src(hr, ht, "PDIR", u),
                    "PORTH": component_src(hr, ht, "PORTH", u),
                    "DMDIR": component_src(hr, ht, "PDIR", M[li]),
                    "RSWAP": component_src(hr, ht, "PDIR", Q[li]),
                    **{f"RMATCH{k}": component_src(hr, ht, "RMATCH", u, RM[li][k]) for k in range(3)},
                }
                if li == 11:
                    news["P20AT12"] = component_src(hr, ht, "PDIR", U[19])
                srcs, masks, size = [], [], {}
                dn = (ht.float() - hr.float()).norm(dim=-1)
                for c in conds:
                    if c == "NONE":
                        srcs.append(C[t])
                        masks.append(m_none)
                        continue
                    s = C[r].clone()
                    s[idx] = ht if c == "SWAP_V" else news[c].to(C.dtype)
                    srcs.append(s)
                    masks.append(m_viol)
                    size[c] = round(float(((s[idx].float() - hr.float()).norm(dim=-1) / dn).mean()), 5)
                    if c == "PDIR":  # after bf16 rounding, is the component along u the donor's?
                        a_new = (s[idx].float() - ht.float()) @ u
                        a_old = (hr.float() - ht.float()) @ u
                        check_out["projection_error"].append(float(a_new.abs().mean() / a_old.abs().mean()))
                tiled = _tile(row_inp, len(conds))
                lp = forward(tiled, patch={li: (torch.stack(masks), torch.stack(srcs))}, capture=(19,))
                rec["pair"][order][str(li + 1)] = {
                    c: {"l1": float(lp[j, one]), "l2": float(lp[j, two]), "top": tok.decode([int(lp[j].argmax())])}
                    for j, c in enumerate(conds)
                }
                rec["size"][order][str(li + 1)] = size
                pr = probe20(cap[19], viol1, viol2)
                rec["probe20"][order][str(li + 1)] = {c: [pr[0][j], pr[1][j]] for j, c in enumerate(conds)}
                stats["batches"] += 1
                stats["rows"] += len(conds)
                del srcs
        del clean
        torch.cuda.empty_cache()
        rec["seconds"] = round(time.time() - t_pair, 1)
        with res_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        stats["pairs"] += 1
        if stats["pairs"] % 10 == 0 or n_it == len(todo) - 1:
            vol.commit()
        print(base, f"{rec['seconds']}s", f"total {time.time() - t0:.0f}s", flush=True)

    if checks:
        pe = check_out["projection_error"]
        check_out["projection_error"] = {"mean": float(np.mean(pe)), "max": float(np.max(pe)), "n": len(pe)}
        check_out["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        (out / "dir_checks.json").write_text(json.dumps(check_out, indent=1))
    r_ = {
        "tag": tag,
        "step": "dir",
        "pairs_total": len(items),
        "load_s": round(load_s),
        "seconds": round(time.time() - t0),
    }
    r_.update(stats)
    with (out / "dir_ledger.jsonl").open("a") as f:
        f.write(json.dumps(r_) + "\n")
    vol.commit()
    return r_


_DIR_KW = {
    "image": hf_image,
    "gpu": "H100",
    "memory": 65536,
    "volumes": {"/data": vol},
    "secrets": SECRETS,
    "retries": 0,
    "single_use_containers": True,
}


@app.function(timeout=12 * 60, **_DIR_KW)
def dir_smoke(limit: int = 10) -> dict:
    return _patch_dir("dir_smoke", limit, checks=True)


@app.function(timeout=45 * 60, **_DIR_KW)
def dir_main() -> dict:
    return _patch_dir("dir_main", 0, checks=True)
