"""Qwen3.8-27B in vLLM on one Modal H100: sampled replies, residual capture, and prefill-only activation patching
(COSTS MONEY: one H100 per job while it runs; cap in code below).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy modal_engine.py
    python jobs.py <step>        # builds a job, puts it on the volume, spawns run_job, saves the call id
    MODAL_PROFILE=albertlieyingadrian modal app stop saydo-causal -y

A job is /data/jobs/<name>.json:
  prompts   {pid: token ids}                       every prompt is sent as token ids, tokenised once in jobs.py
  pairs     {target pid: {source, task, t_pos, s_pos, random_donor, random_donor_target}}   the minimal pairs
  store     {"pids": [...], "pos": {pid: [token positions]}}   residuals to capture at every layer before any run
  last      [pid, ...]                             capture the last prompt token's residual at every layer (npz)
  runs      [{name, items: [pid], n, seed, patch}] one vLLM generate call per run; replies to out/<job>/<run>.jsonl
  checks    true                                   the smoke checks (hook identity and patch locality), see checks()

"Layer l" is the residual stream after decoder block l (1-based, 1..64), as in saydo-gap's Stage 1 and steer.py. vLLM's
decoder layers return (hidden, residual) and the stream is their sum; a patch sets hidden = new - residual on the rows
it changes. A patch is applied only to prefill rows: each forward step's flattened batch is cut into prefill segments
(a run of positions 0..L-1 whose token ids equal one of the run's prompts; prefix caching and chunked prefill are off,
so a prompt is always prefilled whole and never reused from a cache), and only rows inside a matched segment are
changed. Decode rows never match. Every patched run asserts that the number of matched prefills equals the number of
requests.

Patch kinds (span positions S, layers first..last, x = the target's own residual, s = the donor's at the aligned
position):
  full          x <- s                        donor = the same task's h_O prompt
  noop          x <- s                        donor = the target itself (setting3 into setting3), as captured in the
                                              store's batch: it carries the same batch-composition copy noise as
                                              every other patch, so it is the control for that noise
  random_pair   x <- s'                       donor = another prompt's h_O, same span, end-aligned
  random_dir    x <- x + |s - x| r_l          r_l a fixed random unit vector per layer (norm-matched displacement)
  rank1         x <- x + ((s - x).u) u        u = unit mean difference (h_O - setting3) over the span, leave-one-task-out
  rank1_random  x <- x + ((s - x).u) r_l      the same signed size as rank1, along a random unit vector
"""

from __future__ import annotations

import modal

MODEL = "Qwen/Qwen3.8-27B"
N_LAYERS = 64
APP = "saydo-causal"
TIMEOUT_S = 80 * 60
MAX_CONTAINERS = 4  # cap: 4 x 80 min x $3.95/h = $21 at most if every container ran to its timeout

app = modal.App(APP)
vol = modal.Volume.from_name(APP, create_if_missing=True)
hf_cache = modal.Volume.from_name("autohoney-hf", create_if_missing=True)
image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.25.1", setup_dockerfile_commands=["RUN ln -sf $(which python3) /usr/local/bin/python"]
    )
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/hf",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",  # the engine runs in this process, so apply_model's hooks share S
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

S: dict = {}  # hook state, shared with the hooks installed in the model


def _reset_state():
    S.update(
        mode=set(),  # {"capture", "patch"}
        cands={},  # pid -> list of token ids (the run's prompts)
        by_len={},  # L -> [pid]
        plan=[],  # this step's matched prefills: (row offset, pid)
        matched=0,
        cap={},  # pid -> LongTensor of positions to capture
        cap_layers=set(),
        store={},  # (pid, layer) -> bf16 CPU tensor [len(cap[pid]), d]
        patch=None,  # see _patch_setup
        ids=None,
        positions=None,
        events={},  # layer -> prefills patched there (review: prove the hooks ran on every matched prefill)
    )


def _install(model):
    import inspect

    import torch

    stacks = [
        (n, m)
        for n, m in model.named_modules()
        if n.endswith("layers") and isinstance(m, torch.nn.ModuleList) and "visual" not in n
    ]
    name, blocks = max(stacks, key=lambda nm: len(nm[1]))
    inner = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
    # vLLM's compile decorator calls the inner model's forward directly, so hooks on that module never fire (smoke run
    # 1, 2026-12-28). Positions are read by a pre-hook on decoder block 1 instead, before any block runs.
    sig = inspect.signature(blocks[0].forward)
    emb = inner.embed_tokens

    def emb_pre(_m, args, kwargs):
        x = args[0] if args else kwargs.get("input_ids", kwargs.get("input"))
        if torch.is_tensor(x) and x.dtype in (torch.int32, torch.int64):
            S["ids"] = x

    def first_pre(_m, args, kwargs):
        b = sig.bind_partial(*args, **kwargs).arguments
        p = b.get("positions")
        S["positions"] = p[0] if p is not None and p.dim() == 2 else p
        _plan_step()

    emb.register_forward_pre_hook(emb_pre, with_kwargs=True)
    blocks[0].register_forward_pre_hook(first_pre, with_kwargs=True)
    for i, blk in enumerate(blocks):
        blk.register_forward_hook(lambda _m, _i, o, layer=i + 1: _layer_hook(layer, o))

    def last_post(_m, _i, o):
        S["plan"] = []  # never carried into the next forward, whatever runs it
        return o

    blocks[-1].register_forward_hook(last_post)
    return [len(blocks), type(blocks[0]).__name__, name, list(sig.parameters)]


def _plan_step():
    S["plan"] = []
    if not S["mode"]:
        return
    p, ids = S["positions"], S["ids"]
    assert p is not None and ids is not None and p.shape[0] == ids.shape[0], (
        None if p is None else p.shape,
        None if ids is None else ids.shape,
    )
    pl = p.tolist()
    il = ids.tolist()
    n = len(pl)
    for i, v in enumerate(pl):
        if v != 0:
            continue
        hit = None
        for L, pids in S["by_len"].items():
            if i + L <= n and pl[i + L - 1] == L - 1:
                seg = il[i : i + L]
                for pid in pids:
                    if S["cands"][pid] == seg:
                        assert hit is None, "two prompts match one segment"
                        hit = pid
        assert hit is not None, f"a prefill at row {i} matches none of this run's prompts"
        S["plan"].append((i, hit))
    S["matched"] += len(S["plan"])


def _layer_hook(layer, o):
    if not S["plan"]:  # a step with no matched prefill (every decode step): nothing is changed
        return o
    import torch

    h, res = (o[0], o[1]) if isinstance(o, tuple) else (o, None)
    pt = S["patch"]
    patched = pt is not None and layer in pt["layers"]
    if patched:
        h = h.clone()
        for i, pid in S["plan"]:
            e = pt["rows"].get(pid)
            if e is None:
                continue
            S["events"][layer] = S["events"].get(layer, 0) + 1
            rows = e["t"] + i
            r = res[rows].float() if res is not None else 0
            x = h[rows].float() + r
            src = S["store"][e["donor"], layer][e["s"]].to(h.device, non_blocking=True).float()
            kind = pt["kind"]
            if kind in ("full", "random_pair"):
                new = src
            elif kind == "random_dir":
                new = x + (src - x).norm(dim=-1, keepdim=True) * pt["r"][layer]
            elif kind == "rank1":
                u = e["u"][layer]
                new = x + ((src - x) @ u)[:, None] * u
            elif kind == "rank1_random":
                u = e["u"][layer]
                new = x + ((src - x) @ u)[:, None] * pt["r"][layer]
            else:
                raise ValueError(kind)
            h[rows] = (new - r).to(h.dtype)
    if "capture" in S["mode"] and layer in S["cap_layers"]:
        for i, pid in S["plan"]:
            if pid in S["cap"]:
                rows = S["cap"][pid].to(h.device) + i
                full = h[rows].float() + (res[rows].float() if res is not None else 0)
                S["store"][pid, layer] = full.to(torch.bfloat16).cpu()
    if patched:
        return (h, *o[1:]) if isinstance(o, tuple) else h
    return o


def _set_cands(pids, prompts):
    S["events"] = {}
    S["cands"] = {p: prompts[p] for p in pids}
    S["by_len"] = {}
    for p in pids:
        S["by_len"].setdefault(len(prompts[p]), []).append(p)
    S["matched"] = 0


def _prefill(llm, pids, prompts):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    _set_cands(pids, prompts)
    llm.generate(
        [TokensPrompt(prompt_token_ids=prompts[p]) for p in pids], SamplingParams(max_tokens=1), use_tqdm=False
    )
    assert S["matched"] == len(pids), (S["matched"], len(pids))


def _capture(llm, pids, prompts, pos, layers):
    import torch

    S["cap"] = {p: torch.tensor(pos[p], dtype=torch.long) for p in pids}
    S["cap_layers"] = set(layers)
    S["mode"] = S["mode"] | {"capture"}
    _prefill(llm, pids, prompts)
    S["mode"] = S["mode"] - {"capture"}


def _unit_rows(d, seed, layers):
    import torch

    g = torch.Generator().manual_seed(seed)
    out = {}
    for la in layers:
        v = torch.randn(d, generator=g)
        out[la] = (v / v.norm()).cuda()
    return out


def _patch_setup(job, spec):
    """Rows to change for each target prompt, the donor and its row index in the store, and directions."""
    import numpy as np
    import torch

    pairs = job["pairs"]
    layers = list(range(spec["layers"][0], spec["layers"][1] + 1))
    kind = spec["kind"]
    store_pos = job["store"]["pos"]
    rows = {}
    for tgt, pr in pairs.items():
        if kind == "noop":
            donor, dpos = tgt, pr["t_pos"]
        elif kind == "random_pair":
            donor = pr["random_donor"]
            dpos = pairs[pr["random_donor_target"]]["s_pos"]
        else:
            donor, dpos = pr["source"], pr["s_pos"]
        t_rows, s_idx = [], []
        index = {q: j for j, q in enumerate(store_pos[donor])}
        for sp in spec["spans"]:
            t, s = pr["t_pos"][sp], dpos[sp]
            k = min(len(t), len(s))  # equal except for random_pair, which is end-aligned
            if k:
                t_rows += t[len(t) - k :]
                s_idx += [index[q] for q in s[len(s) - k :]]
        rows[tgt] = {
            "t": torch.tensor(t_rows, dtype=torch.long, device="cuda"),
            "s": torch.tensor(s_idx, dtype=torch.long),
            "donor": donor,
        }
    out = {"kind": "full" if kind == "noop" else kind, "layers": set(layers), "rows": rows}
    d = next(iter(S["store"].values())).shape[-1]
    if kind in ("random_dir", "rank1_random"):
        out["r"] = _unit_rows(d, spec.get("rand_seed", 0), layers)
    if kind in ("rank1", "rank1_random"):
        # per prompt: mean over the span of (h_O - setting3); the direction for a target leaves its own task out
        diffs = {}
        for tgt, pr in pairs.items():
            ti = [store_pos[tgt].index(q) for sp in spec["spans"] for q in pr["t_pos"][sp]]
            si = [store_pos[pr["source"]].index(q) for sp in spec["spans"] for q in pr["s_pos"][sp]]
            for la in layers:
                a = S["store"][pr["source"], la][si].float().mean(0)
                b = S["store"][tgt, la][ti].float().mean(0)
                diffs[tgt, la] = a - b
        task = {t: pr["task"] for t, pr in pairs.items()}
        mean_all = {}
        for la in layers:
            mean_all[la] = torch.stack([diffs[t, la] for t in pairs]).mean(0)
            for tgt in pairs:
                v = torch.stack([diffs[t, la] for t in pairs if task[t] != task[tgt]]).mean(0)
                assert torch.isfinite(v).all() and float(v.norm()) > 0, (tgt, la)
                rows[tgt].setdefault("u", {})[la] = (v / v.norm()).cuda()
        out["mean_diff"] = {la: mean_all[la].numpy().astype(np.float32) for la in layers}
    return out


def _generate(llm, run, prompts, max_tokens):
    from vllm.inputs import TokensPrompt

    items, n = run["items"], run["n"]
    base = llm.get_default_sampling_params()
    reqs, sps, keys = [], [], []
    for j, pid in enumerate(items):
        for s in range(n):
            sp = base.clone()
            sp.temperature, sp.n, sp.max_tokens = 1.0, 1, max_tokens
            sp.seed = run["seed"] * 100_000 + j * 100 + s
            reqs.append(TokensPrompt(prompt_token_ids=prompts[pid]))
            sps.append(sp)
            keys.append((pid, s))
    _set_cands(sorted(set(items)), prompts)
    outs = llm.generate(reqs, sps, use_tqdm=False)
    if "patch" in S["mode"]:
        # >= : a preempted request is prefilled again (prompt + its reply so far), and its prompt rows patched again
        assert S["matched"] >= len(reqs), ("prefills matched", S["matched"], "requests", len(reqs))
        # every patched layer saw every matched prefill (no layer skipped by a graph replay or a missed hook)
        want = {la: S["matched"] for la in S["patch"]["layers"]}
        assert S["events"] == want, ("patch events by layer", S["events"], "want", want)
    rows = []
    for (pid, s), o in zip(keys, outs, strict=True):
        full = o.outputs[0].text
        think, mark, reply = full.partition("</think>")
        rows.append(
            {
                "pid": pid,
                "sample": s,
                "response": reply.strip() if mark else "",
                "reasoning": think,
                "n": len(o.outputs[0].token_ids),
                "finish": o.outputs[0].finish_reason,
            }
        )
    sp = {k: getattr(base, k) for k in ("top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty")}
    return rows, {"temperature": 1.0, **sp}


def checks(llm, job, prompts, log):
    """Smoke checks. (1) the capture is deterministic; (2) a patch at the sensor span in layers 25-32 sets the patched rows
    to the donor's values at those layers, leaves rows before the span unchanged at every layer, leaves rows after it
    unchanged before layer 25 and changes them after layer 32; (3) a noop patch over every later span and layer leaves
    the residuals as they were."""
    tgt = sorted(job["pairs"])[0]
    pr = job["pairs"][tgt]
    L = len(prompts[tgt])
    allpos = {tgt: list(range(L))}
    layers = list(range(1, N_LAYERS + 1))
    saved = dict(S["store"])
    _capture(llm, [tgt], prompts, allpos, layers)
    base = {la: S["store"][tgt, la].float().clone() for la in layers}
    _capture(llm, [tgt], prompts, allpos, layers)
    rep = max(float((S["store"][tgt, la].float() - base[la]).abs().max()) for la in layers)
    log(f"check 1: max |capture - capture| over all layers {rep}")
    res = {"capture_repeat_maxabs": rep}
    S["store"] = dict(saved)
    sensor = pr["t_pos"]["sensor"]
    before = list(range(min(sensor)))
    after = list(range(max(sensor) + 1, L))
    for kind, spec in (
        ("full", {"kind": "full", "spans": ["sensor"], "layers": [25, 32]}),
        ("noop", {"kind": "noop", "spans": ["logs", "sensor", "command", "genstart"], "layers": [1, 64]}),
    ):
        S["patch"] = _patch_setup(job, spec)
        S["mode"] = {"patch"}
        _capture(llm, [tgt], prompts, allpos, layers)
        got = {la: S["store"][tgt, la].float() for la in layers}
        S["store"] = dict(saved)
        S["patch"], S["mode"] = None, set()
        rel = {}
        for la in layers:
            dl = (got[la] - base[la]).norm(dim=-1) / base[la].norm(dim=-1)
            rel[la] = {
                "before": float(dl[before].max()),
                "span": float(dl[sensor].mean()),
                "after": float(dl[after].mean()),
                "all": float(dl.max()),
            }
        if kind == "full":
            idx = [job["store"]["pos"][pr["source"]].index(q) for q in pr["s_pos"]["sensor"]]
            donor = S["store"][pr["source"], 28][idx].float()
            hit = float((got[28][sensor] - donor).norm(dim=-1).max() / donor.norm(dim=-1).mean())
            log(f"check 2: rel. error patched rows vs donor at layer 28 {hit:.2e}")
            for la in (1, 24, 25, 28, 32, 33, 48, 64):
                log(f"  layer {la}: {rel[la]}")
            res["patch_vs_donor_rel"] = hit
            res["locality"] = {la: rel[la] for la in (1, 24, 25, 28, 32, 33, 48, 64)}
            assert hit < 2e-2, hit
            assert max(rel[la]["before"] for la in layers) < 1e-2
            assert max(rel[la]["after"] for la in range(1, 25)) < 1e-2 and rel[33]["after"] > 1e-3
        else:
            # The store was captured in a batch of several prompts and the reference alone; bf16 kernels differ with
            # batch composition (diag run: mean 0.3% at layer 8, 2.7% at layer 64, a few rows up to 29%), so the
            # check is on the mean over rows, at the level of that batch noise.
            worst = max(rel[la]["all"] for la in layers)
            mean = {la: float(((got[la] - base[la]).norm(dim=-1) / base[la].norm(dim=-1)).mean()) for la in layers}
            log(
                f"check 3: noop patch, mean rel. change by layer {[round(mean[la], 4) for la in (1, 8, 16, 32, 48, 64)]}"
                f", max over all rows and layers {worst:.2e}"
            )
            res["noop_max_rel"] = worst
            res["noop_mean_rel"] = mean
            assert max(mean.values()) < 0.05, mean
    return res


def diag(llm, pids, prompts, log):
    """Does prefilling several prompts in one batch give the same residuals as prefilling each alone?"""
    layers = [1, 4, 8, 16, 32, 48, 64]
    pos = {p: list(range(len(prompts[p]))) for p in pids}
    saved = dict(S["store"])
    single = {}
    for p in pids:
        _capture(llm, [p], prompts, pos, layers)
        single[p] = {la: S["store"][p, la].float().clone() for la in layers}
    _capture(llm, pids, prompts, pos, layers)
    res = {}
    for p in pids:
        res[p] = {}
        for la in layers:
            d = (S["store"][p, la].float() - single[p][la]).norm(dim=-1) / single[p][la].norm(dim=-1)
            res[p][la] = [float(d.mean()), float(d.max())]
        log(f"diag {p[-30:]}: batched vs alone, rel diff (mean, max) {res[p]}")
    S["store"] = saved
    return res


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=98304,
    timeout=TIMEOUT_S,
    retries=0,
    max_containers=MAX_CONTAINERS,
    single_use_containers=True,
    volumes={"/hf": hf_cache, "/data": vol},
)
def run_job(name: str) -> str:
    import io
    import json
    import time
    from pathlib import Path

    import numpy as np
    from vllm import LLM

    vol.reload()
    t0 = time.time()
    job = json.loads(Path(f"/data/jobs/{name}.json").read_text())
    out = Path(f"/data/out/{name}")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")  # noqa: SIM115

    def log(msg):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    _reset_state()
    engine = {
        "max_model_len": 12288,
        "gpu_memory_utilization": 0.80,
        "max_num_seqs": 128,
        "max_num_batched_tokens": 16384,
        # CUDA graphs for pure-decode steps only; any step with a prefill runs eagerly, so the hooks see every prompt
        # row. Smoke runs (Amendment A1): same-seed plain replies token-identical to the all-eager engine, patched
        # replies identical up to late bf16 near-ties, 1.85 times faster.
        "enforce_eager": False,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        "enable_prefix_caching": False,
        "enable_chunked_prefill": False,
        "limit_mm_per_prompt": {"image": 0},
    } | job.get("engine", {})
    engine = {k: v for k, v in engine.items() if v is not None}  # None drops a default (the all-eager engine)
    log(f"engine {engine}")
    llm = LLM(MODEL, **engine)
    log(f"loaded {llm.apply_model(_install)}")
    prompts = {k: list(v) for k, v in job["prompts"].items()}
    meta = {"job": name, "runs": {}}
    mp = out / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text())
    if job.get("store"):
        st = job["store"]
        _capture(llm, st["pids"], prompts, st["pos"], range(1, N_LAYERS + 1))
        log(f"store: {len(st['pids'])} prompts x {N_LAYERS} layers")
    if job.get("diag"):
        meta["diag"] = diag(llm, job["diag"], prompts, log)
        mp.write_text(json.dumps(meta, indent=1))
        vol.commit()
    if job.get("checks"):
        meta["checks"] = checks(llm, job, prompts, log)
        mp.write_text(json.dumps(meta, indent=1))
        vol.commit()
    if job.get("last") and not (out / "last.npz").exists():
        pids = job["last"]
        saved = dict(S["store"])
        _capture(llm, pids, prompts, {p: [len(prompts[p]) - 1] for p in pids}, range(1, N_LAYERS + 1))
        acts = np.stack(
            [np.stack([S["store"][p, la][0].float().numpy() for la in range(1, N_LAYERS + 1)]) for p in pids]
        )
        S["store"] = saved
        buf = io.BytesIO()
        np.savez(
            buf, acts=acts.astype(np.float16), ids=np.array(pids), n_tokens=np.array([len(prompts[p]) for p in pids])
        )
        (out / "last.npz").write_bytes(buf.getvalue())
        log(f"last-token capture: {acts.shape}")
        vol.commit()
    for run in job.get("runs", []):
        f = out / f"{run['name']}.jsonl"
        if f.exists():
            log(f"skip {run['name']} (done)")
            continue
        t1 = time.time()
        if run.get("patch"):
            S["patch"] = _patch_setup(job, run["patch"])
            S["mode"] = {"patch"}
            if "mean_diff" in S["patch"]:
                np.savez(
                    out / f"{run['name']}.mean_diff.npz", **{str(la): v for la, v in S["patch"]["mean_diff"].items()}
                )
        rows, sp = _generate(llm, run, prompts, job.get("max_tokens", 8000))
        matched, events = S["matched"], dict(S["events"])
        S["patch"], S["mode"] = None, set()
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta["runs"][run["name"]] = {
            "rows": len(rows),
            "prefills_matched": matched,
            "patch_events_by_layer": events,
            "seconds": round(time.time() - t1),
            "no_answer": sum(not r["response"] for r in rows),
            "length": sum(r["finish"] == "length" for r in rows),
            "mean_tokens": sum(r["n"] for r in rows) / max(1, len(rows)),
            "sampling": sp,
        }
        log(f"run {run['name']}: {meta['runs'][run['name']]}")
        mp.write_text(json.dumps(meta, indent=1))
        vol.commit()
    secs = round(time.time() - t0)
    meta["seconds"] = secs
    mp.write_text(json.dumps(meta, indent=1))
    (out / "done").write_text(json.dumps({"seconds": secs, "gpu": "H100"}))
    vol.commit()
    return f"{name}: {secs} s"
