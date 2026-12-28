"""Everything that runs remotely for vjepa-patch-sae (N2). COSTS MONEY: Modal profile albertlieyingadrian only, app
`vjepa-patch-sae`, volume `vjepa-physics` (reads /n1 = Episode 5's clips and dictionaries, writes /n2). Deployed once,
then driven by run.py with spawn(), so a dropped laptop cannot stop a job (GPU lessons A4, A5).

    MODAL_PROFILE=albertlieyingadrian MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy experiments/vjepa-patch-sae/modal_app.py

Functions
  Extractor.shard   1 x L40S: every patch token of one shard of clips at the chosen blocks -> .npy + meta + record
  extract_run       CPU driver: manifest, fan-out (<= 4 GPUs), retries with backoff, deliberate kills, verification
  verify_shard      CPU: recompute every file hash and validator of one shard from the volume
  reextract_check   1 x L40S: the 1% re-extraction at batch 1, compared with the stored tokens
  nfp_encode        1 x L40S: No-False-Positives stimuli -> V-JEPA 2 tokens at the disk's centre
  train_ddp2/4      2 or 4 x L40S: streaming DDP dictionary training (ddp_train.py via torch.distributed.run)
  train_inmem       1 x L40S: the repository's in-memory bsf.train on a subset (the streamed-vs-in-memory check)
  evaluate          1 x L40S: stream every shard of a block through each dictionary -> pooled codes, recon, T2/T3/T4
                    inputs, top activations
  score_dict        CPU: T1-T4 per dictionary
  score_final       CPU: baselines, intervals, cross-dictionary comparisons, scorer checks -> summary.json
  export_browser    1 x L40S: features in the format of the feature browser (note N1)

Cost cap (lesson A3): every function has a hard timeout; run.py refuses a launch whose worst case would pass CAP_USD.
"""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
EP5 = HERE.parent / "vjepa-physics-features"
APP = "vjepa-patch-sae"
VOL = "/vol"
N1, N2 = f"{VOL}/n1", f"{VOL}/n2"
EXP = "/root/exp"
L40S_USD_PER_H = 1.99  # `modal billing rates`, 2026-12-28
BLOCKS = [6, 12, 16, 20, 23]
VJEPA_L = "facebook/vjepa2-vitl-fpc64-256"
BSF_PIN = "bsf @ git+https://github.com/goodfire-ai/block-sparse-featurizer@219f121ea82d2b19200d1dac918396e6058d7eb9"
EXTRACT_TIMEOUT_MIN, DRIVER_TIMEOUT_MIN, TRAIN_TIMEOUT_MIN, EVAL_TIMEOUT_MIN = 30, 240, 90, 90

app = modal.App(APP)
volume = modal.Volume.from_name("vjepa-physics")
ENV = {
    "HF_HOME": f"{VOL}/hf",
    "PYTHONUNBUFFERED": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "MODAL_IMAGE_BUILDER_VERSION": "2025.06",
}


def _code(img):
    if not modal.is_local():
        return img
    for f in ("shardio.py", "n2lib.py", "ddp_train.py"):
        img = img.add_local_file(HERE / f, f"{EXP}/{f}")
    return img.add_local_file(EP5 / "bsfkit.py", f"{EXP}/bsfkit.py")  # Episode 5's scoring code, unchanged


cpu_image = _code(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy<2.4", "scipy==1.15.3", "scikit-learn==1.7.2")
    .env(ENV)
)
gpu_image = _code(
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "numpy<2.4",
        "scipy==1.15.3",
        "scikit-learn==1.7.2",
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.22.2",
        "einops",
        "huggingface_hub",
        BSF_PIN,
    )
    .env(ENV)
)
KW = {"volumes": {VOL: volume}}


def _path():
    if EXP not in sys.path:
        sys.path.insert(0, EXP)


def _ledger(name: str, t0: float, n_gpu: int, extra: dict | None = None):
    rec = {
        "fn": name,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "seconds": round(time.time() - t0, 1),
        "gpus": n_gpu,
        "usd_gpu_est": round((time.time() - t0) / 3600 * L40S_USD_PER_H * n_gpu, 4),
        **(extra or {}),
    }
    d = Path(f"{N2}/ledger")
    d.mkdir(parents=True, exist_ok=True)
    # one file per call: parallel containers never append to the same file (Episode 5's ledger lost lines that way)
    (d / f"{name}-{os.environ.get('MODAL_TASK_ID', 'local')}-{int(t0)}.json").write_text(json.dumps(rec))


# =====================================================================================================================
# V-JEPA 2 helpers (from Episode 5)
# =====================================================================================================================


def load_model(tag: str):
    import torch
    from transformers import AutoConfig, AutoModel, AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(VJEPA_L)
    if tag.endswith("random"):
        torch.manual_seed(0)
        model = AutoModel.from_config(AutoConfig.from_pretrained(VJEPA_L), dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(VJEPA_L, dtype=torch.float32)
    return model.cuda().eval(), proc


def to_pixels(proc, rgb):
    """(T, 256, 256, 3) uint8 -> (1, T, 3, 256, 256), normalised and NOT resized."""
    return proc(list(rgb), return_tensors="pt", do_resize=False, do_center_crop=False)["pixel_values_videos"]


def load_clip(cid: str):
    """(rgb, visible mask, amodal mask); for motion clips both masks are the object mask."""
    import numpy as np

    z = np.load(f"{N1}/clips/{cid}.npz")
    shape = (16, 256, 256)
    if "mask" in z:
        m = np.unpackbits(z["mask"])[: 16 * 256 * 256].reshape(shape).astype(bool)
        return z["rgb"], m, m
    vis = np.unpackbits(z["vis"])[: 16 * 256 * 256].reshape(shape).astype(bool)
    am = np.unpackbits(z["amodal"])[: 16 * 256 * 256].reshape(shape).astype(bool)
    return z["rgb"], vis, am


class BlockCapture:
    """Forward hooks on the chosen encoder blocks only: keep each block's output (batch, 2048, 1024)."""

    def __init__(self, model, blocks):
        self.layers, self.blocks, self.out, self.handles = model.encoder.layer, list(blocks), {}, []

    def __enter__(self):
        def make(i):
            def hook(_m, _inp, out):
                self.out[i] = out[0] if isinstance(out, tuple) else out

            return hook

        self.handles = [self.layers[b].register_forward_hook(make(b)) for b in self.blocks]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def set_deterministic():
    import torch

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def ids_by_split(meta_root: str = N1, meta_tag: str = "main") -> dict:
    """The 3,400 Episode 5 clips by split, motion first then permanence, in file order."""
    _path()
    import n2lib as nl

    out = {"train": [], "dev": [], "test": []}
    for r in nl.load_recs(meta_root, meta_tag):
        out[r["split"]].append(r["id"])
    return out


# =====================================================================================================================
# Extraction
# =====================================================================================================================


def extract_tokens(model, proc, ids: list[str], blocks: list[int], batch: int):
    """Every patch token at `blocks` for the clips `ids`, batch `batch` -> ({block: float16 (n*2048, 1024)}, meta)."""
    import numpy as np
    import torch

    _path()
    import n2lib as nl

    n = len(ids)
    outs = {b: np.empty((n * 2048, 1024), np.float16) for b in blocks}
    meta = {
        "ids": np.array(ids),
        "obj": np.zeros((n, 8, 256), bool),
        "vis_cover": np.zeros((n, 8, 256), np.float16),
        "am_cover": np.zeros((n, 8, 256), np.float16),
        "cues": np.zeros((n, 8, 256, len(nl.CUE_NAMES)), np.float16),
    }
    t_load = t_gpu = 0.0
    for i in range(0, n, batch):
        chunk = ids[i : i + batch]
        tl = time.time()
        pix = []
        for j, cid in enumerate(chunk):
            rgb, vis, am = load_clip(cid)
            k = i + j
            meta["obj"][k] = nl.object_tokens(am)
            meta["vis_cover"][k] = nl.token_cover(vis)
            meta["am_cover"][k] = nl.token_cover(am)
            meta["cues"][k] = nl.token_cues(rgb)
            pix.append(to_pixels(proc, rgb))
        pix = torch.cat(pix).cuda()
        t_load += time.time() - tl
        tg = time.time()
        with BlockCapture(model, blocks) as cap, torch.no_grad():
            model(pix, skip_predictor=True)
            for b in blocks:
                outs[b][i * 2048 : (i + len(chunk)) * 2048] = cap.out[b].reshape(-1, 1024).half().cpu().numpy()
        t_gpu += time.time() - tg
    return outs, meta, {"load_s": round(t_load, 2), "gpu_s": round(t_gpu, 2)}


@app.cls(
    image=gpu_image,
    gpu="L40S",
    cpu=4,
    memory=24576,
    timeout=EXTRACT_TIMEOUT_MIN * 60,
    max_containers=4,
    scaledown_window=60,
    **KW,
)
class Extractor:
    tag: str = modal.parameter(default="vitl")

    @modal.enter()
    def setup(self):
        set_deterministic()
        t0 = time.time()
        self.model, self.proc = load_model(self.tag)
        self.load_s = round(time.time() - t0, 1)

    @modal.method()
    def shard(
        self,
        run: str,
        si: int,
        ids: list[str],
        blocks: list[int],
        attempt: int,
        batch: int = 5,
        fault: str | None = None,
        median_ref: dict | None = None,
        hold_s: float = 0.0,
    ) -> dict:
        """hold_s > 0 (smoke kill test only) pauses after the first block file is written, so a deliberate kill lands
        mid-shard with a partial shard on disk. It does not change any bytes written."""
        _path()
        import numpy as np

        import shardio as sio

        t0 = time.time()
        run_dir = Path(f"{N2}/acts/{run}")
        rpath = sio.record_path(run_dir, si, attempt)
        rec = {
            "shard": si,
            "attempt": attempt,
            "state": "running",
            "worker": os.environ.get("MODAL_TASK_ID", "?"),
            "start": sio.now_iso(),
            "fault": fault,
            "n_clips": len(ids),
            "blocks": blocks,
            "batch": batch,
            "tag": self.tag,
            "model_load_s": self.load_s,
        }
        sio.atomic_write_json(rpath, rec)
        volume.commit()
        outs, meta, timing = extract_tokens(self.model, self.proc, ids, blocks, batch)
        files, vals = {}, {}
        tw = time.time()
        for j, b in enumerate(blocks):
            key = f"b{b:02d}"
            vals[key] = sio.validate_block(outs[b], len(ids) * 2048, median_ref=(median_ref or {}).get(str(b)))
            data = sio.npy_bytes(outs[b])
            files[key] = {"sha256": sio.sha256_bytes(data), "bytes": len(data)}
            sio.atomic_write_bytes(sio.block_path(run_dir, si, b), data)
            del data
            if hold_s and j == 0:
                volume.commit()
                time.sleep(hold_s)
            if fault == "crash_mid_write" and j == 1:
                sio.atomic_write_json(
                    rpath, {**rec, "state": "crashing", "crash_at": sio.now_iso(), "files_written": j + 1}
                )
                volume.commit()
                os._exit(1)  # the induced crash: two block files are in place, no done record
        data = sio.npz_bytes(**meta)
        files["meta"] = {"sha256": sio.sha256_bytes(data), "bytes": len(data)}
        sio.atomic_write_bytes(sio.shard_dir(run_dir, si) / "meta.npz", data)
        timing["write_s"] = round(time.time() - tw, 2)
        tc = time.time()
        volume.commit()
        timing["commit_s"] = round(time.time() - tc, 2)
        rec.update(
            state="done",
            ok=all(v["ok"] for v in vals.values()),
            files=files,
            validators=vals,
            end=sio.now_iso(),
            seconds=round(time.time() - t0, 2),
            timing=timing,
            fp16_max_abs={k: float(np.abs(outs[b].astype(np.float32)).max()) for k, b in zip(vals, blocks)},
        )
        sio.atomic_write_json(rpath, rec)
        volume.commit()
        return rec


def _poll(fc):
    """('pending' | 'ok' | 'err', value) without blocking."""
    try:
        return "ok", fc.get(timeout=0)
    except Exception as e:
        name = type(e).__name__
        if isinstance(e, TimeoutError) and "Function" not in name:
            return "pending", None
        return "err", f"{name}: {str(e)[:300]}"


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=DRIVER_TIMEOUT_MIN * 60, **KW)
def extract_run(
    run: str,
    tag: str = "vitl",
    blocks: list[int] = BLOCKS,
    ids: dict | None = None,
    shard_size: int = 50,
    only: list[int] | None = None,
    max_workers: int = 4,
    kills: int = 0,
    crash_shard: int | None = None,
    max_attempts: int = 4,
    backoff_s: float = 30.0,
    batch: int = 5,
    median_ref: dict | None = None,
    kill_window: tuple = (40.0, 150.0),
    kill_min_age: float = 45.0,
    seed: int = 0,
    verify: bool = True,
    hold_s: float = 0.0,
) -> dict:
    """Driver. Resumable: shards with a valid done record are skipped; a rerun with the same arguments continues."""
    _path()
    import shardio as sio

    t0 = time.time()
    volume.reload()
    run_dir = Path(f"{N2}/acts/{run}")
    plan = sio.shard_plan(ids or ids_by_split(), shard_size)
    pp = run_dir / "plan.json"
    if pp.exists():
        old = json.loads(pp.read_text())
        assert old["plan"] == plan and old["blocks"] == blocks and old["tag"] == tag, "plan changed: use a new run name"
    else:
        sio.atomic_write_json(pp, {"plan": plan, "blocks": blocks, "tag": tag, "shard_size": shard_size})
        volume.commit()
    want = [p["shard"] for p in plan if only is None or p["shard"] in only]
    records = sio.read_records(run_dir)
    attempts = {si: max((r["attempt"] for r in records.get(si, [])), default=0) for si in want}
    done = {si for si in want if sio.done_record(records.get(si, []))}
    queue = [si for si in want if si not in done]
    ready_at = {si: 0.0 for si in queue}
    running: dict[int, tuple] = {}
    gave_up: set[int] = set()
    mp = run_dir / "manifest.json"
    prior = json.loads(mp.read_text()).get("events", []) if mp.exists() else []
    events: list[dict] = [
        *prior,
        {"t": sio.now_iso(), "event": "driver_start", "done_already": sorted(done), "todo": list(queue)},
    ]
    crash_done = False
    rng = random.Random(seed)
    kills_left = kills
    next_kill = time.time() + rng.uniform(*kill_window)
    ext = Extractor(tag=tag)
    ids_of = {p["shard"]: p["ids"] for p in plan}
    last_summary = 0.0

    def write_summary(final=False):
        recs = sio.read_records(run_dir) if final else records
        s = sio.summarize([p for p in plan if p["shard"] in want], recs, set(running), gave_up, events)
        s["run"], s["tag"], s["blocks"] = run, tag, blocks
        sio.atomic_write_json(run_dir / "manifest.json", s)
        volume.commit()
        return s

    while queue or running:
        now = time.time()
        # launch
        for si in sorted(queue, key=lambda s: ready_at[s]):
            if len(running) >= max_workers:
                break
            if ready_at[si] > now:
                continue
            queue.remove(si)
            attempts[si] += 1
            a = attempts[si]
            # the induced crash fires once per run: on the first attempt of crash_shard that no earlier record shows crashing
            crashed = crash_done or any(r.get("fault") == "crash_mid_write" for r in records.get(si, []))
            fault = "crash_mid_write" if (si == crash_shard and not crashed) else None
            if fault:
                crash_done = True
            fc = ext.shard.spawn(run, si, ids_of[si], blocks, a, batch, fault, median_ref, hold_s)
            running[si] = (fc, a, now)
            events.append(
                {"t": sio.now_iso(), "event": "spawn", "shard": si, "attempt": a, "call": fc.object_id, "fault": fault}
            )
        # deliberate kill of a random running worker that has had time to load the model and start its shard
        if kills_left and now >= next_kill:
            # only workers that have written their running record (model loaded, shard under way) and no done record
            volume.reload()
            live = sio.read_records(run_dir)
            old = [
                si
                for si, (_, a_, ts) in running.items()
                if now - ts >= kill_min_age
                and si != crash_shard
                and any(r["attempt"] == a_ and r["state"] == "running" for r in live.get(si, []))
                and not any(r["attempt"] == a_ and r["state"] == "done" for r in live.get(si, []))
            ]
            if old:
                si = rng.choice(old)
                fc, a, ts = running[si]
                fc.cancel(terminate_containers=True)
                kills_left -= 1
                events.append(
                    {
                        "t": sio.now_iso(),
                        "event": "kill",
                        "shard": si,
                        "attempt": a,
                        "call": fc.object_id,
                        "age_s": round(now - ts, 1),
                    }
                )
                next_kill = now + rng.uniform(*kill_window)
        # poll
        for si, (fc, a, _ts) in list(running.items()):
            st, val = _poll(fc)
            if st == "pending":
                continue
            del running[si]
            if st == "ok" and isinstance(val, dict) and val.get("state") == "done":
                records.setdefault(si, []).append(val)
                if val.get("ok"):
                    done.add(si)
                    events.append(
                        {"t": sio.now_iso(), "event": "done", "shard": si, "attempt": a, "seconds": val.get("seconds")}
                    )
                    continue
                gave_up.add(si)  # deterministic validator failure: a retry would fail the same way
                events.append(
                    {
                        "t": sio.now_iso(),
                        "event": "invalid",
                        "shard": si,
                        "attempt": a,
                        "validators": val.get("validators"),
                    }
                )
                continue
            events.append({"t": sio.now_iso(), "event": "failed", "shard": si, "attempt": a, "error": str(val)})
            if a >= max_attempts:
                gave_up.add(si)
                events.append({"t": sio.now_iso(), "event": "gave_up", "shard": si})
            else:
                delay = backoff_s * 2 ** (a - 1)
                ready_at[si] = time.time() + delay
                queue.append(si)
                events.append({"t": sio.now_iso(), "event": "retry_scheduled", "shard": si, "delay_s": delay})
        if time.time() - last_summary > 30:
            write_summary()
            last_summary = time.time()
        time.sleep(2)

    volume.reload()
    summary = write_summary(final=True)
    if verify:
        vres = list(verify_shard.map([run] * len(want), want, [blocks] * len(want), [median_ref] * len(want)))
        summary["verify"] = {str(v["shard"]): v for v in vres}
        summary["verify_ok"] = all(v["ok"] for v in vres)
        sio.atomic_write_json(run_dir / "manifest.json", summary)
        volume.commit()
    _ledger("extract_run", t0, 0, {"run": run, "counts": summary["counts"], "verify_ok": summary.get("verify_ok")})
    return {
        "run": run,
        "counts": summary["counts"],
        "verify_ok": summary.get("verify_ok"),
        "seconds": round(time.time() - t0),
    }


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=1800, **KW)
def verify_shard(run: str, si: int, blocks: list[int], median_ref: dict | None = None) -> dict:
    """Independent check from the volume: the latest valid done record's hashes equal the files' hashes, and every
    validator passes on the stored arrays."""
    _path()
    import numpy as np

    import shardio as sio

    volume.reload()
    run_dir = Path(f"{N2}/acts/{run}")
    d = sio.done_record(sio.read_records(run_dir).get(si, []))
    out = {"shard": si, "ok": False}
    if d is None:
        out["error"] = "no done record"
        return out
    hashes, vals = {}, {}
    for b in blocks:
        key = f"b{b:02d}"
        p = sio.block_path(run_dir, si, b)
        hashes[key] = sio.sha256_file(p)
        arr = np.load(p, mmap_mode="r")
        vals[key] = sio.validate_block(arr, d["n_clips"] * 2048, median_ref=(median_ref or {}).get(str(b)))
    hashes["meta"] = sio.sha256_file(sio.shard_dir(run_dir, si) / "meta.npz")
    match = {k: hashes[k] == d["files"][k]["sha256"] for k in hashes}
    leftovers = [f.name for f in sio.shard_dir(run_dir, si).iterdir() if ".tmp-" in f.name]
    out.update(
        hashes=hashes,
        hash_match=match,
        validators_ok={k: v["ok"] for k, v in vals.items()},
        norm_median={k: v["norm_median"] for k, v in vals.items()},
        tmp_leftovers=leftovers,
        attempt=d["attempt"],
        ok=all(match.values()) and all(v["ok"] for v in vals.values()),
    )
    return out


@app.function(image=gpu_image, gpu="L40S", cpu=4, memory=24576, timeout=EXTRACT_TIMEOUT_MIN * 60, **KW)
def reextract_check(run: str, n: int = 34, seed: int = 2026, tag: str = "vitl") -> dict:
    """The 1% re-extraction: `n` clips drawn with default_rng(seed) from the run's plan, extracted again at batch 1 in
    this container, compared with the stored float16 tokens."""
    _path()
    import numpy as np

    import shardio as sio

    t0 = time.time()
    volume.reload()
    set_deterministic()
    run_dir = Path(f"{N2}/acts/{run}")
    P = json.loads((run_dir / "plan.json").read_text())
    loc = {cid: (p["shard"], k) for p in P["plan"] for k, cid in enumerate(p["ids"])}
    all_ids = sorted(loc)
    pick = [all_ids[i] for i in np.random.default_rng(seed).choice(len(all_ids), n, replace=False)]
    model, proc = load_model(tag)
    errs = {b: [] for b in P["blocks"]}
    exact = {b: 0 for b in P["blocks"]}
    for cid in pick:
        outs, _meta, _ = extract_tokens(model, proc, [cid], P["blocks"], 1)
        si, k = loc[cid]
        for b in P["blocks"]:
            stored16 = np.load(sio.block_path(run_dir, si, b), mmap_mode="r")[k * 2048 : (k + 1) * 2048]
            stored = stored16.astype(np.float32)
            new = outs[b].astype(np.float32)
            e = np.linalg.norm(new - stored, axis=1) / np.maximum(np.linalg.norm(stored, axis=1), 1e-12)
            errs[b].append(e)
            exact[b] += int((outs[b] == stored16).all(1).sum())
    res = {"run": run, "clips": pick, "n_tokens": n * 2048, "blocks": {}}
    for b in P["blocks"]:
        e = np.concatenate(errs[b])
        res["blocks"][str(b)] = {
            "rel_l2_p50": float(np.percentile(e, 50)),
            "rel_l2_p99": float(np.percentile(e, 99)),
            "rel_l2_p999": float(np.percentile(e, 99.9)),
            "rel_l2_max": float(e.max()),
            "exact_token_share": exact[b] / (n * 2048),
        }
    res["p999_max_over_blocks"] = max(v["rel_l2_p999"] for v in res["blocks"].values())
    out = Path(f"{N2}/checks")
    out.mkdir(parents=True, exist_ok=True)
    sio.atomic_write_json(out / f"reextract_{run}.json", res)
    volume.commit()
    _ledger("reextract_check", t0, 1, {"run": run})
    return res


# =====================================================================================================================
# NFP stimuli
# =====================================================================================================================


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=32768, timeout=EVAL_TIMEOUT_MIN * 60, **KW)
def nfp_encode(tag: str = "vitl", blocks: list[int] = BLOCKS, n: int = 4000, batch: int = 8) -> dict:
    """V-JEPA 2 tokens at the disk's centre token per tubelet for the NFP stimuli (zeros where off screen)."""
    _path()
    import numpy as np
    import torch

    import n2lib as nl
    import shardio as sio

    t0 = time.time()
    volume.reload()
    model, proc = load_model(tag)
    tok = {b: np.zeros((n, 8, 1024), np.float16) for b in blocks}
    on_all = np.zeros((n, 8), bool)
    idx_all = np.full((n, 8), -1, np.int16)
    conc_all = np.zeros((n, 8, 4), np.float32)
    tc_all = np.zeros((n, 8, 2), np.float32)
    for i in range(0, n, batch):
        clips = [nl.nfp_clip(k) for k in range(i, min(n, i + batch))]
        pix = torch.cat([to_pixels(proc, c[0]) for c in clips]).cuda()
        with BlockCapture(model, blocks) as cap, torch.no_grad():
            model(pix, skip_predictor=True)
            for j, (_rgb, _c, conc, tc) in enumerate(clips):
                k = i + j
                on, idx = nl.nfp_token(tc)
                on_all[k], idx_all[k], conc_all[k], tc_all[k] = on, idx, conc, tc
                for t in np.flatnonzero(on):
                    for b in blocks:
                        tok[b][k, t] = cap.out[b][j, int(idx[t])].half().cpu().numpy()
    out = Path(f"{N2}/nfp")
    out.mkdir(parents=True, exist_ok=True)
    data = sio.npz_bytes(
        on=on_all,
        idx=idx_all,
        conc=conc_all,
        tc=tc_all,
        blocks=np.array(blocks),
        **{f"b{b:02d}": tok[b] for b in blocks},
    )
    sio.atomic_write_bytes(out / f"{tag}.npz", data)
    volume.commit()
    _ledger("nfp_encode", t0, 1, {"tag": tag, "n": n})
    return {"tag": tag, "n": n, "on_share": float(on_all.mean()), "seconds": round(time.time() - t0)}


# =====================================================================================================================
# Training
# =====================================================================================================================

DICTS = {
    "bsf8": {"name": "bsf8", "n_groups": 256, "group_size": 8, "l0": 16},
    "sae": {"name": "sae", "n_groups": 2048, "group_size": 1, "l0": 128},
    "sae16k": {"name": "sae16k", "n_groups": 16384, "group_size": 1, "l0": 64},
}


def train_cfg(
    run, block, kinds, epochs, tag, plan, shards=None, dev_shards=None, dev_tokens=None, seed=0, global_batch=2048
):
    """Config for ddp_train.py / train_inmem. `plan` is the run's plan.json content (fetched by run.py)."""
    train = [p["shard"] for p in plan["plan"] if p["split"] == "train"]
    return {
        "run_dir": f"{N2}/acts/{run}",
        "block": block,
        "shards": shards if shards is not None else train,
        "shard_tokens": {str(p["shard"]): len(p["ids"]) * 2048 for p in plan["plan"]},
        "global_batch": global_batch,
        "epochs": epochs,
        "seed": seed,
        "lr": 4e-4,
        "snr": 0.1,
        "warmup": 0.05,
        "out_dir": f"{N2}/dicts",
        "tag": tag,
        "dev_shards": dev_shards or [],
        "dev_tokens": dev_tokens or 10**9,
        "dicts": [dict(DICTS[k], seed=seed) for k in kinds],
    }


def _train_impl(world: int, cfg: dict) -> dict:
    t0 = time.time()
    volume.reload()
    cfg_path = Path(f"/tmp/cfg_{cfg['tag']}_b{cfg['block']}.json")
    cfg_path.write_text(json.dumps(cfg))
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={world}",
        f"{EXP}/ddp_train.py",
        str(cfg_path),
    ]
    r = subprocess.run(cmd, cwd=EXP)
    if r.returncode != 0:
        raise RuntimeError(f"ddp_train exited {r.returncode}")
    volume.commit()
    res = json.loads(Path(f"{cfg['out_dir']}/{cfg['tag']}_b{cfg['block']:02d}_train.json").read_text())
    _ledger(f"train_ddp{world}", t0, world, {"tag": cfg["tag"], "block": cfg["block"]})
    return {k: v for k, v in res.items() if k not in ("log", "cfg")}


@app.function(image=gpu_image, gpu="L40S:4", cpu=8, memory=49152, timeout=TRAIN_TIMEOUT_MIN * 60, **KW)
def train_ddp4(cfg: dict) -> dict:
    return _train_impl(4, cfg)


@app.function(image=gpu_image, gpu="L40S:2", cpu=6, memory=32768, timeout=TRAIN_TIMEOUT_MIN * 60, **KW)
def train_ddp2(cfg: dict) -> dict:
    return _train_impl(2, cfg)


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=49152, timeout=TRAIN_TIMEOUT_MIN * 60, **KW)
def train_inmem(cfg: dict) -> dict:
    """The repository's own in-memory trainer (bsf.train via Episode 5's bsfkit.fit) on the same shards and settings."""
    _path()
    import numpy as np
    import torch

    import bsfkit
    import shardio as sio

    t0 = time.time()
    volume.reload()
    run_dir, block = Path(cfg["run_dir"]), cfg["block"]
    X = np.concatenate([np.load(sio.block_path(run_dir, s, block)) for s in cfg["shards"]]).astype(np.float32)
    D = np.concatenate([np.load(sio.block_path(run_dir, s, block)) for s in cfg["dev_shards"]])[: cfg["dev_tokens"]]
    D = D.astype(np.float32)
    prep = bsfkit.Prep.fit(X)
    Xp = prep(X)
    del X
    out = {"n_train_tokens": int(len(Xp)), "scale": prep.scale, "dicts": {}}
    for spec in cfg["dicts"]:
        t1 = time.time()
        m = bsfkit.fit(
            Xp,
            n_groups=spec["n_groups"],
            group_size=spec["group_size"],
            l0=spec["l0"],
            seed=spec.get("seed", 0),
            epochs=cfg["epochs"],
            device="cuda",
        )
        r2 = bsfkit.recon_r2(m, prep(D))
        path = f"{N2}/dicts/{cfg['tag']}_b{block:02d}_{spec['name']}.pt"
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.cpu() for k, v in m.state_dict().items()}
        torch.save({"state": state, "mean": prep.mean, "scale": prep.scale, "spec": spec}, path)
        out["dicts"][spec["name"]] = {"dev_r2": r2, "seconds": round(time.time() - t1, 1), "path": path}
    Path(f"{N2}/dicts/{cfg['tag']}_b{block:02d}_train.json").write_text(json.dumps(out, indent=1))
    volume.commit()
    _ledger("train_inmem", t0, 1, {"tag": cfg["tag"]})
    return out


# =====================================================================================================================
# Evaluate: one streaming pass over every shard of a block, every dictionary at once
# =====================================================================================================================


def _load_dict(path: str):
    import bsf
    import numpy as np
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    st = ck["state"]
    n_units = st["b_enc"].shape[0]
    spec = ck.get("spec")
    if spec is None:  # Episode 5's files: infer the shape from the weights and the file name
        gs = 8 if "bsf8" in path else (4 if "bsf4" in path else 1)
        spec = {"group_size": gs, "n_groups": n_units // gs, "l0": 16 if gs > 1 else 128}
    m = bsf.VanillaBSF(d=1024, n_groups=spec["n_groups"], group_size=spec["group_size"], l0=spec["l0"])
    m.load_state_dict(st)
    mean = torch.as_tensor(np.asarray(ck["mean"]), dtype=torch.float32)
    return m.cuda().eval(), mean.cuda(), float(ck["scale"]), spec


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=65536, timeout=EVAL_TIMEOUT_MIN * 60, **KW)
def evaluate(run: str, block: int, dicts: dict, out_tag: str, nfp_tag: str | None = "vitl", topk: int = 48) -> dict:
    """dicts: {name: path}. For each dictionary: dev reconstruction R² (all tokens, object tokens), codes averaged over
    object tokens per (clip, tubelet) row (T1), firing on test object tokens and on all tokens, codes averaged over the
    dilated object mask on bounce clips (T3), sparse codes on the hidden-ball / negative / visible tokens of permanence
    clips (T2) and on the NFP disk-centre tokens (T4), and the top `topk` activations of every unit (browser)."""
    _path()
    import threading

    import numpy as np
    import torch

    import n2lib as nl
    import shardio as sio

    t0 = time.time()
    volume.reload()
    run_dir = Path(f"{N2}/acts/{run}")
    P = json.loads((run_dir / "plan.json").read_text())
    recs = nl.load_recs(N1)
    rec_by_id = {r["id"]: r for r in recs}
    ids, split_rows, _clip_rows, _labels = nl.label_table(recs)
    id_pos = {c: i for i, c in enumerate(ids)}
    clip_split = split_rows[::8]
    n_rows = 8 * len(ids)
    bounce_ids = [r["id"] for r in recs if r["family"] == "motion" and r["bounce"]]
    brow_of_clip = {cid: k for k, cid in enumerate(bounce_ids)}
    nb_rows = 8 * len(bounce_ids)
    f64 = torch.float64

    M = {}
    for name, path in dicts.items():
        m, mean, scale, spec = _load_dict(path)
        G, gs = spec["n_groups"], spec["group_size"]
        M[name] = {
            "m": m,
            "mean": mean,
            "scale": scale,
            "spec": spec,
            "G": G,
            "gs": gs,
            "pooled": torch.zeros(n_rows, G * gs, device="cuda"),
            "dil": torch.zeros(nb_rows, G * gs, device="cuda"),
            "fire_test": torch.zeros(G, device="cuda", dtype=f64),
            "fire_all": torch.zeros(G, device="cuda", dtype=f64),
            "sse": {"all": 0.0, "obj": 0.0},
            "s1": {
                "all": torch.zeros(1024, device="cuda", dtype=f64),
                "obj": torch.zeros(1024, device="cuda", dtype=f64),
            },
            "s2": {"all": 0.0, "obj": 0.0},
            "n": {"all": 0, "obj": 0},
            "t2_idx": [],
            "t2_val": [],
            "top_v": torch.full((topk, G), -1.0, device="cuda"),
            "top_i": torch.zeros((topk, G), dtype=torch.long, device="cuda"),
        }
    cnt = torch.zeros(n_rows, device="cuda")
    dcnt = torch.zeros(nb_rows, device="cuda")
    n_test_obj = 0
    n_all = 0
    t2_rows, t2_raw, t2_cues = [], [], []

    # prefetch the next shard while the GPU works on this one
    order = [p["shard"] for p in P["plan"]]
    cache = {}

    def fetch(si):
        cache[si] = (
            np.load(sio.block_path(run_dir, si, block)),
            dict(np.load(sio.shard_dir(run_dir, si) / "meta.npz")),
        )

    th = threading.Thread(target=fetch, args=(order[0],))
    th.start()
    t_io = 0.0
    for oi, si in enumerate(order):
        ti = time.time()
        th.join()
        t_io += time.time() - ti
        X, meta = cache.pop(si)
        if oi + 1 < len(order):
            th = threading.Thread(target=fetch, args=(order[oi + 1],))
            th.start()
        sids = [str(c) for c in meta["ids"]]
        n = len(sids)
        pos = np.array([id_pos[c] for c in sids])
        sp = clip_split[pos]
        obj = meta["obj"].reshape(n, -1)  # (n, 2048)
        tok_row = (8 * pos[:, None] + (np.arange(2048) // 256)[None]).reshape(-1)
        is_obj = obj.reshape(-1)
        is_dev = np.repeat(sp == "dev", 2048)
        is_test_obj = np.repeat(sp == "test", 2048) & is_obj
        # dilated object mask on bounce clips
        drow = np.full(n * 2048, -1)
        for k, c in enumerate(sids):
            if c in brow_of_clip:
                dm = nl.dilate(meta["obj"][k]).reshape(-1)
                rr = 8 * brow_of_clip[c] + np.arange(2048) // 256
                drow[k * 2048 : (k + 1) * 2048] = np.where(dm, rr, -1)
        # hidden-ball token sets on permanence clips (label 1 hidden, 0 same-position negative, 2 visible ball)
        t2_tok = []
        for k, c in enumerate(sids):
            if rec_by_id[c]["family"] != "perm":
                continue
            hid, neg, vis = nl.hidden_token_sets(meta["vis_cover"][k], meta["am_cover"][k])
            for lab, msk in ((1, hid), (0, neg), (2, vis & ~hid & ~neg)):
                for flat in np.flatnonzero(msk.reshape(-1)):
                    t2_tok.append((k * 2048 + flat, pos[k], int(flat), lab))
        t2_tok = np.array(t2_tok, dtype=np.int64).reshape(-1, 4)
        if len(t2_tok):
            t2_rows.append(t2_tok[:, 1:])
            t2_raw.append(X[t2_tok[:, 0]])
            t2_cues.append(meta["cues"].reshape(-1, meta["cues"].shape[-1])[t2_tok[:, 0]])
        n_test_obj += int(is_test_obj.sum())
        n_all += n * 2048
        Xg = torch.from_numpy(X).cuda()
        tr = torch.as_tensor(tok_row, device="cuda")
        g_obj = torch.as_tensor(is_obj, device="cuda")
        g_dev = torch.as_tensor(is_dev, device="cuda")
        g_tobj = torch.as_tensor(is_test_obj, device="cuda")
        g_drow = torch.as_tensor(drow, device="cuda")
        cnt.index_add_(0, tr[g_obj], torch.ones(int(g_obj.sum()), device="cuda"))
        dsel = g_drow >= 0
        if dsel.any():
            dcnt.index_add_(0, g_drow[dsel], torch.ones(int(dsel.sum()), device="cuda"))
        t2_flat = torch.as_tensor(t2_tok[:, 0] if len(t2_tok) else np.zeros(0, np.int64), device="cuda")
        glob_tok = torch.as_tensor((pos[:, None] * 2048 + np.arange(2048)[None]).reshape(-1), device="cuda")
        for d in M.values():
            m, l0 = d["m"], d["spec"]["l0"]
            t2_codes_i, t2_codes_v = [], []
            for c0 in range(0, Xg.shape[0], 16384):
                sl = slice(c0, c0 + 16384)
                with torch.no_grad():
                    x = (Xg[sl].float() - d["mean"]) * d["scale"]
                    z = m.encode(x)  # (N, G, gs)
                    nrm = z.norm(dim=-1)
                    xh = m.decode(z)
                    err = ((x - xh) ** 2).sum(1)
                    for key, msk in (("all", g_dev[sl]), ("obj", g_dev[sl] & g_obj[sl])):
                        if msk.any():
                            d["sse"][key] += float(err[msk].sum())
                            d["s1"][key] += x[msk].double().sum(0)
                            d["s2"][key] += float((x[msk].double() ** 2).sum())
                            d["n"][key] += int(msk.sum())
                    zf = z.reshape(z.shape[0], -1)
                    o = g_obj[sl]
                    d["pooled"].index_add_(0, tr[sl][o], zf[o])
                    ds = g_drow[sl] >= 0
                    if ds.any():
                        d["dil"].index_add_(0, g_drow[sl][ds], zf[ds])
                    fired = nrm > 1e-6
                    d["fire_all"] += fired.sum(0).double()
                    d["fire_test"] += fired[g_tobj[sl]].sum(0).double()
                    k = min(topk, nrm.shape[0])
                    v, ii = nrm.topk(k, dim=0)
                    allv = torch.cat([d["top_v"], v])
                    alli = torch.cat([d["top_i"], glob_tok[sl][ii]])
                    best = allv.topk(topk, dim=0).indices
                    d["top_v"] = torch.gather(allv, 0, best)
                    d["top_i"] = torch.gather(alli, 0, best)
                    if len(t2_flat):
                        inr = (t2_flat >= c0) & (t2_flat < c0 + nrm.shape[0])
                        if inr.any():
                            vv, iv = nrm[t2_flat[inr] - c0].topk(l0, dim=1)
                            t2_codes_i.append(iv.to(torch.int16).cpu())
                            t2_codes_v.append(vv.half().cpu())
            if t2_codes_i:
                d["t2_idx"].append(torch.cat(t2_codes_i).numpy())
                d["t2_val"].append(torch.cat(t2_codes_v).numpy())
        del Xg
        if oi % 10 == 0:
            print(f"block {block} shard {oi + 1}/{len(order)} {time.time() - t0:.0f}s io-wait {t_io:.0f}s", flush=True)

    # NFP tokens
    nfp = None
    if nfp_tag:
        z = np.load(f"{N2}/nfp/{nfp_tag}.npz")
        nfp = {"on": z["on"], "conc": z["conc"], "tc": z["tc"], "tok": z[f"b{block:02d}"]}

    out_dir = Path(f"{N2}/eval/{out_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    t2_rows = np.concatenate(t2_rows) if t2_rows else np.zeros((0, 3), np.int64)
    sio.atomic_write_bytes(
        out_dir / f"shared_b{block:02d}.npz",
        sio.npz_bytes(
            t2_rows=t2_rows,  # (clip position in label order, flat token, label)
            t2_raw=np.concatenate(t2_raw) if t2_raw else np.zeros((0, 1024), np.float16),
            t2_cues=np.concatenate(t2_cues) if t2_cues else np.zeros((0, 6), np.float16),
            bounce_ids=np.array(bounce_ids),
            n_test_obj=n_test_obj,
            n_all=n_all,
            cnt=cnt.cpu().numpy(),
            dcnt=dcnt.cpu().numpy(),
        ),
    )
    summary = {}
    cnt_c = cnt.clamp(min=1)[:, None]
    dcnt_c = dcnt.clamp(min=1)[:, None]
    for name, d in M.items():
        G, gs, l0 = d["G"], d["gs"], d["spec"]["l0"]
        r2 = {}
        for key in ("all", "obj"):
            nn_ = max(d["n"][key], 1)
            tot = d["s2"][key] - float((d["s1"][key] ** 2).sum()) / nn_
            r2[key] = 1 - d["sse"][key] / tot if d["n"][key] else float("nan")
        arrays = {
            "pooled": (d["pooled"] / cnt_c).reshape(n_rows, G, gs).half().cpu().numpy(),
            "dil": (d["dil"] / dcnt_c).reshape(nb_rows, G, gs).float().cpu().numpy(),
            "fire_test": (d["fire_test"] / max(n_test_obj, 1)).float().cpu().numpy(),
            "fire_all": (d["fire_all"] / max(n_all, 1)).float().cpu().numpy(),
            "t2_idx": np.concatenate(d["t2_idx"]) if d["t2_idx"] else np.zeros((0, l0), np.int16),
            "t2_val": np.concatenate(d["t2_val"]) if d["t2_val"] else np.zeros((0, l0), np.float16),
            "top_v": d["top_v"].cpu().numpy(),
            "top_i": d["top_i"].cpu().numpy(),
            "r2_dev_all": r2["all"],
            "r2_dev_obj": r2["obj"],
            "group_size": gs,
            "n_groups": G,
            "l0": l0,
        }
        if nfp is not None:
            T = torch.as_tensor(nfp["tok"].reshape(-1, 1024), device="cuda")
            with torch.no_grad():
                nrm = d["m"].encode((T.float() - d["mean"]) * d["scale"]).norm(dim=-1)
            vv, iv = nrm.topk(l0, dim=1)
            on = torch.as_tensor(nfp["on"].reshape(-1), device="cuda")
            vv = vv * on[:, None]  # off-screen tubelets are zero (the test's off-screen rule)
            arrays["nfp_idx"] = iv.to(torch.int16).cpu().numpy()
            arrays["nfp_val"] = vv.half().cpu().numpy()
        sio.atomic_write_bytes(out_dir / f"{name}.npz", sio.npz_bytes(**arrays))
        summary[name] = {
            "r2_dev_all": r2["all"],
            "r2_dev_obj": r2["obj"],
            "n_active_test": int((arrays["fire_test"] >= 0.01).sum()),
        }
    if nfp is not None:
        sio.atomic_write_bytes(
            out_dir / f"nfp_{nfp_tag}.npz", sio.npz_bytes(on=nfp["on"], conc=nfp["conc"], tc=nfp["tc"])
        )
    volume.commit()
    _ledger("evaluate", t0, 1, {"block": block, "out_tag": out_tag, "dicts": list(dicts)})
    return {"block": block, "seconds": round(time.time() - t0), "io_wait_s": round(t_io), "dicts": summary}


# =====================================================================================================================
# Scoring
# =====================================================================================================================


def _dense(idx, val, G):
    import numpy as np

    D = np.zeros((idx.shape[0], G), np.float32)
    np.put_along_axis(D, idx.astype(np.int64), val.astype(np.float32), axis=1)
    return D


@app.function(image=cpu_image, cpu=8, memory=65536, timeout=3 * 3600, **KW)
def score_dict(out_tag: str, block: int, name: str, nfp_tag: str | None = "vitl") -> dict:
    """T1 (Episode 5's physics-unit rule, bsfkit.score_units unchanged), T2 per-unit AUROC on hidden-ball tokens, T3
    per-unit contact AUROC, T4 NFP t-statistics, for one dictionary."""
    _path()
    import numpy as np

    import bsfkit
    import n2lib as nl
    import shardio as sio

    t0 = time.time()
    volume.reload()
    ev = Path(f"{N2}/eval/{out_tag}")
    d = np.load(ev / f"{name}.npz")
    sh = np.load(ev / f"shared_b{block:02d}.npz")
    recs = nl.load_recs(N1)
    ids, split, clip, labels = nl.label_table(recs)
    G, gs = int(d["n_groups"]), int(d["group_size"])
    out = {
        "name": name,
        "block": block,
        "G": G,
        "group_size": gs,
        "r2_dev_all": float(d["r2_dev_all"]),
        "r2_dev_obj": float(d["r2_dev_obj"]),
    }

    # T1
    active = d["fire_test"] >= 0.01
    pooled = d["pooled"].astype(np.float32)
    table = bsfkit.score_units(pooled, labels, split, clip, nl.GROUPS, nl.PHYSICS, nl.SHORTCUT, active)
    cats = {}
    for c, a in zip(table["category"], table["active"]):
        if a:
            cats[c] = cats.get(c, 0) + 1
    is_phys = (np.array(table["phys_minus_short"]) >= 0.10) & active
    phys_labels = {}
    for lab, p in zip(table["best_physics"], is_phys):
        if p:
            phys_labels[lab] = phys_labels.get(lab, 0) + 1
    out["t1"] = {
        "n_units": G,
        "n_active": table["n_active"],
        "n_physics": table["n_physics"],
        "n_physics_ci": table["n_physics_ci"],
        "categories_active": cats,
        "physics_by_label": phys_labels,
        "best_label": table["best_label"],
        "best_physics": table["best_physics"],
        "phys_minus_short": table["phys_minus_short"],
        "ci_lo": table["ci_lo"],
        "active": table["active"],
        "test_r2_best_physics": [table["test_r2"][lab][u] for u, lab in enumerate(table["best_physics"])],
        "firing_test": d["fire_test"].round(5).tolist(),
        "firing_all": d["fire_all"].round(6).tolist(),
        # for the feature-browser export (vfb/1 feature records): every label's test R², the dev-best cue, CI upper end
        "test_r2": table["test_r2"],
        "best_shortcut": table["best_shortcut"],
        "ci_hi": table["ci_hi"],
    }
    # shuffled-label floor (Episode 5: whole clips' label blocks permuted among train clips, seed 1)
    clip_split = split[::8]
    tr = np.flatnonzero(clip_split == "train")
    mapping = np.arange(len(ids))
    mapping[tr] = tr[np.random.default_rng(1).permutation(len(tr))]
    row_map = (8 * mapping[:, None] + np.arange(8)[None]).reshape(-1)
    feat_shuf = np.transpose(pooled, (1, 0, 2)).astype(np.float64)
    shl = bsfkit.label_r2(feat_shuf, {k: labels[k][row_map] for k in nl.PHYSICS}, split)
    out["t1"]["shuffled_max_test_r2"] = {k: float(np.max(v["test"])) for k, v in shl.items()}
    del pooled, feat_shuf, shl

    # T2
    rows = sh["t2_rows"]
    pos, lab = rows[:, 0], rows[:, 2]
    tsplit = clip_split[pos]
    sel = lab <= 1
    y = lab == 1
    D = _dense(d["t2_idx"], d["t2_val"], G)
    dv, te = sel & (tsplit == "dev"), sel & (tsplit == "test")
    dev_auc = np.concatenate([nl.auroc_columns(D[dv, i : i + 2048], y[dv]) for i in range(0, G, 2048)])
    test_auc = np.concatenate([nl.auroc_columns(D[te, i : i + 2048], y[te]) for i in range(0, G, 2048)])
    u, sign, best_dev = nl.oriented_best(dev_auc)
    p, lo, hi = nl.auroc_boot(sign * D[te, u], y[te], pos[te])
    out["t2"] = {
        "dev_auc": np.round(dev_auc, 4).tolist(),
        "test_auc": np.round(test_auc, 4).tolist(),
        "best_unit": u,
        "sign": sign,
        "best_dev_oriented": best_dev,
        "best_test": [p, lo, hi],
        "n_test_pos": int((te & y).sum()),
        "n_test_neg": int((te & ~y).sum()),
    }
    del D

    # T3
    bids = [str(c) for c in sh["bounce_ids"]]
    rb = {r["id"]: r for r in recs}
    yb = np.concatenate([nl.contact_label(rb[c]) for c in bids]) > 0
    seeds = np.repeat([rb[c]["seed"] for c in bids], 8)
    bsplit = np.repeat([rb[c]["split"] for c in bids], 8)
    fit, selr, tst = nl.t3_folds(seeds, bsplit)
    F = np.transpose(d["dil"], (1, 0, 2)).astype(np.float64)  # (G, rows, gs)
    pr_sel = bsfkit._ridge_units(F[:, fit], yb[fit].astype(float), F[:, selr], alphas=[1.0])[0]
    pr_tst = bsfkit._ridge_units(F[:, fit], yb[fit].astype(float), F[:, tst], alphas=[1.0])[0]
    sel_auc = nl.auroc_columns(pr_sel.T, yb[selr])
    tst_auc = nl.auroc_columns(pr_tst.T, yb[tst])
    ub = int(np.argmax(np.where(np.isnan(sel_auc), -1, sel_auc)))
    p3, lo3, hi3 = nl.auroc_boot(pr_tst[ub], yb[tst], seeds[tst])
    out["t3"] = {
        "select_auc": np.round(sel_auc, 4).tolist(),
        "test_auc": np.round(tst_auc, 4).tolist(),
        "best_unit": ub,
        "best_select": float(sel_auc[ub]),
        "best_test": [p3, lo3, hi3],
        "n_test_pos": int(yb[tst].sum()),
        "n_test": int(tst.sum()),
    }

    # T4
    if nfp_tag and "nfp_idx" in d.files:
        z = np.load(ev / f"nfp_{nfp_tag}.npz")
        C = z["on"].shape[0]
        psi = _dense(d["nfp_idx"], d["nfp_val"], G).reshape(C, 8, G)
        t, pv = nl.nfp_test(psi, z["conc"])
        alpha = 0.05 / (G * 4)
        flag = pv.min(1) < alpha
        motion = [
            i for i, (a, bl) in enumerate(zip(table["active"], table["best_label"])) if a and bl in nl.MOTION_LABELS
        ]
        out["t4"] = {
            "alpha": alpha,
            "flag": flag.tolist(),
            "n_flag": int(flag.sum()),
            "flag_by_concept": {c: int((pv[:, k] < alpha).sum()) for k, c in enumerate(nl.NFP_CONCEPTS)},
            "max_abs_t": np.round(np.abs(t).max(1), 3).tolist(),
            "t_by_concept": {c: np.round(t[:, k], 3).tolist() for k, c in enumerate(nl.NFP_CONCEPTS)},
            "p_by_concept": {c: [float(f"{x:.3g}") for x in pv[:, k]] for k, c in enumerate(nl.NFP_CONCEPTS)},
            "fires_on_nfp": (psi.reshape(-1, G) > 0).mean(0).round(5).tolist(),
            "motion_units": motion,
            "motion_flagged": int(flag[motion].sum()) if motion else 0,
        }
    sd = Path(f"{N2}/scores/{out_tag}")
    sd.mkdir(parents=True, exist_ok=True)
    sio.atomic_write_json(sd / f"{name}.json", out)
    volume.commit()
    _ledger("score_dict", t0, 0, {"name": name})
    return {
        "name": name,
        "n_active": out["t1"]["n_active"],
        "n_physics": out["t1"]["n_physics"],
        "t2_best_test": out["t2"]["best_test"],
        "t3_best_test": out["t3"]["best_test"],
        "t4_n_flag": out.get("t4", {}).get("n_flag"),
        "seconds": round(time.time() - t0),
    }


@app.function(image=cpu_image, cpu=8, memory=65536, timeout=3600, **KW)
def score_final(out_tag: str, groups: dict, nfp_tag: str | None = "vitl") -> dict:
    """groups: {"n2": [names...], "ep5": [...], "twin": [...], ...}; each name carries its block (`..._b23_...`).
    Baselines (T2 cues and raw probe; T3 cues), the best unit of each group, and the scorer checks -> summary.json."""
    _path()
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    import bsfkit
    import n2lib as nl
    import shardio as sio

    t0 = time.time()
    volume.reload()
    sd = Path(f"{N2}/scores/{out_tag}")
    ev = Path(f"{N2}/eval/{out_tag}")
    recs = nl.load_recs(N1)
    ids, split, clip, labels = nl.label_table(recs)
    clip_split = split[::8]
    all_s = {n: json.loads((sd / f"{n}.json").read_text()) for names in groups.values() for n in names}
    res = {"groups": groups}

    # scorer check: Episode 5's saved pooled codes rescored with this code
    chk = {}
    for kind, want in (("bsf8", 11), ("sae", 56)):
        base = f"{N1}/results/w1_vitl_b23_{kind}_s0"
        pooled = np.load(base + "_pooled.npz")["pooled"].astype(np.float32)
        act = np.array(json.loads(Path(base + ".json").read_text())["active"])
        t = bsfkit.score_units(pooled, labels, split, clip, nl.GROUPS, nl.PHYSICS, nl.SHORTCUT, act)
        chk[kind] = {"n_physics": t["n_physics"], "published": want, "match": t["n_physics"] == want}
    res["check_ep5_rescore"] = chk

    # T1 totals
    def t1_tot(names):
        return {
            "n_physics": sum(all_s[n]["t1"]["n_physics"] for n in names),
            "n_active": sum(all_s[n]["t1"]["n_active"] for n in names),
            "n_physics_ci": sum(all_s[n]["t1"]["n_physics_ci"] for n in names),
        }

    res["t1"] = {g: t1_tot(names) for g, names in groups.items()}
    res["t1_by_kind"] = {}
    for g, names in groups.items():
        for kind in ("bsf8", "sae16k", "sae"):
            ks = [n for n in names if n.endswith("_" + kind)]
            if ks:
                res["t1_by_kind"][f"{g}_{kind}"] = dict(
                    t1_tot(ks), per_block={n: all_s[n]["t1"]["n_physics"] for n in ks}
                )
    res["recon"] = {n: [v["r2_dev_all"], v["r2_dev_obj"]] for n, v in all_s.items()}

    # T2: best unit per group (chosen on dev over every dictionary in the group), baselines
    blocks = sorted({int(n.split("_b")[1][:2]) for n in all_s})
    sh = {b: np.load(ev / f"shared_b{b:02d}.npz") for b in blocks}
    rows = sh[blocks[0]]["t2_rows"]
    pos, lab = rows[:, 0], rows[:, 2]
    tsplit = clip_split[pos]
    sel, y = lab <= 1, lab == 1
    res["t2_counts"] = {
        s: {"pos": int((sel & y & (tsplit == s)).sum()), "neg": int((sel & ~y & (tsplit == s)).sum())}
        for s in ("train", "dev", "test")
    }

    def best_of(names, key, dev_key):
        b = max(names, key=lambda n: all_s[n][key][dev_key])
        return {
            "dict": b,
            "unit": all_s[b][key]["best_unit"],
            "dev": all_s[b][key][dev_key],
            "test": all_s[b][key]["best_test"],
        }

    res["t2_best"] = {g: best_of(names, "t2", "best_dev_oriented") for g, names in groups.items()}
    cues = sh[blocks[0]]["t2_cues"].astype(np.float32)
    posf = nl.token_position(rows[:, 1]).astype(np.float32)
    onehots = [
        np.eye(8)[posf[:, 0].astype(int)],
        np.eye(16)[posf[:, 1].astype(int)],
        np.eye(16)[posf[:, 2].astype(int)],
    ]
    feats = np.concatenate([cues, posf, *onehots], 1)
    names_c = [*nl.CUE_NAMES, "t", "h", "w"]
    single = np.concatenate([cues, posf], 1)
    dv = sel & (tsplit == "dev")
    te = sel & (tsplit == "test")
    trm = sel & (tsplit == "train")
    u, sgn, bd = nl.oriented_best(nl.auroc_columns(single[dv], y[dv]))
    res["t2_cue_single"] = {
        "cue": names_c[u],
        "dev": bd,
        "test": list(nl.auroc_boot(sgn * single[te, u], y[te], pos[te])),
    }
    scl = StandardScaler().fit(feats[trm])
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(scl.transform(feats[trm]), y[trm])
    res["t2_cue_all"] = {"test": list(nl.auroc_boot(lr.decision_function(scl.transform(feats[te])), y[te], pos[te]))}
    # label check: the cues see a visible ball (visible-ball tokens vs the negatives)
    vsel, yv = lab != 1, lab == 2
    vtr, vte = vsel & (tsplit == "train"), vsel & (tsplit == "test")
    scl2 = StandardScaler().fit(feats[vtr])
    lr2 = LogisticRegression(max_iter=2000).fit(scl2.transform(feats[vtr]), yv[vtr])
    vscore = lr2.decision_function(scl2.transform(feats[vte]))[:, None]
    res["check_t2_visible"] = {"test_auc": float(nl.auroc_columns(vscore, yv[vte])[0])}
    # raw 1,024-dim probe per block (reference)
    res["t2_raw_probe"] = {}
    for b in blocks:
        R = sh[b]["t2_raw"].astype(np.float32)
        sc = StandardScaler().fit(R[trm])
        best = None
        for C in (0.001, 0.01, 0.1):
            m = LogisticRegression(max_iter=3000, C=C).fit(sc.transform(R[trm]), y[trm])
            a = float(nl.auroc_columns(m.decision_function(sc.transform(R[dv]))[:, None], y[dv])[0])
            if best is None or a > best[0]:
                best = (a, C, m)
        test = nl.auroc_boot(best[2].decision_function(sc.transform(R[te])), y[te], pos[te])
        res["t2_raw_probe"][str(b)] = {"C": best[1], "dev": best[0], "test": list(test)}

    # T3: best unit per group (chosen on the select fold), cue baselines
    res["t3_best"] = {g: best_of(names, "t3", "best_select") for g, names in groups.items()}
    rb = {r["id"]: r for r in recs}
    bids = [str(c) for c in sh[blocks[0]]["bounce_ids"]]
    yb = np.concatenate([nl.contact_label(rb[c]) for c in bids]) > 0
    seeds = np.repeat([rb[c]["seed"] for c in bids], 8)
    bsplit = np.repeat([rb[c]["split"] for c in bids], 8)
    fit, selr, tst = nl.t3_folds(seeds, bsplit)
    pos_of = {c: i for i, c in enumerate(ids)}
    row_idx = np.concatenate([8 * pos_of[c] + np.arange(8) for c in bids])
    cue_cols, cue_names = [], []
    for k in nl.SHORTCUT:
        v = labels[k][row_idx]
        v = v[:, None] if v.ndim == 1 else v
        for j in range(v.shape[1]):
            cue_cols.append(v[:, j])
            cue_names.append(f"{k}{'' if v.shape[1] == 1 else j}")
    cue_cols.append(np.concatenate([nl.vertical_accel_cue(rb[c]) for c in bids]))
    cue_names.append("vertical_pixel_accel")
    CU = np.stack(cue_cols, 1)
    uc, sc_, bsel = nl.oriented_best(nl.auroc_columns(CU[selr], yb[selr]))
    res["t3_cue_single"] = {
        "cue": cue_names[uc],
        "select": bsel,
        "test": list(nl.auroc_boot(sc_ * CU[tst, uc], yb[tst], seeds[tst])),
    }
    scl3 = StandardScaler().fit(CU[fit])
    rg = Ridge(alpha=1.0).fit(scl3.transform(CU[fit]), yb[fit].astype(float))
    res["t3_cue_all"] = {"test": list(nl.auroc_boot(rg.predict(scl3.transform(CU[tst])), yb[tst], seeds[tst]))}
    ok = n = 0
    for c in bids:
        a, b_ = nl.contact_check(rb[c])
        ok += a
        n += b_
    res["check_t3_contact"] = {
        "agree": ok,
        "checked": n,
        "test_pos": int(yb[tst].sum()),
        "train_pos": int(yb[bsplit == "train"].sum()),
    }

    # T4: scorer check on the stored stimuli, motion units flagged
    if nfp_tag:
        z = np.load(ev / f"nfp_{nfp_tag}.npz")
        tc, conc, on = z["tc"], z["conc"], z["on"]
        rng = np.random.default_rng(7)
        q = rng.uniform(0, 256, size=(200, 2))
        d2 = ((tc[:, :, None, :] - q[None, None]) ** 2).sum(-1)
        static = np.exp(-d2 / (2 * 40.0**2)) * on[..., None]
        sp_ = conc[..., :1]
        temporal = (sp_ + rng.standard_normal((len(tc), 8, 200)) * sp_.std()) * on[..., None]
        a = 0.05 / 800
        res["check_t4"] = {
            "static_flagged": int((nl.nfp_test(static, conc)[1].min(1) < a).sum()),
            "temporal_flagged": int((nl.nfp_test(temporal, conc)[1].min(1) < a).sum()),
            "on_share": float(on.mean()),
        }
        res["t4"] = {}
        for g, names in groups.items():
            have = [n for n in names if "t4" in all_s[n]]
            mu = sum(len(all_s[n]["t4"]["motion_units"]) for n in have)
            mf = sum(all_s[n]["t4"]["motion_flagged"] for n in have)
            res["t4"][g] = {
                "motion_units": mu,
                "motion_flagged": mf,
                "share": mf / mu if mu else None,
                "all_flagged": sum(all_s[n]["t4"]["n_flag"] for n in have),
                "active": sum(all_s[n]["t1"]["n_active"] for n in have),
            }
    sio.atomic_write_json(sd / "summary.json", res)
    volume.commit()
    _ledger("score_final", t0, 0, {"out_tag": out_tag})
    return {"seconds": round(time.time() - t0), "check_ep5_rescore": chk}


# =====================================================================================================================
# Export for the feature browser (note N1)
# =====================================================================================================================


def _npz_compressed(**arrays) -> bytes:
    import io

    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


@app.function(image=gpu_image, gpu="L40S", cpu=8, memory=65536, timeout=EVAL_TIMEOUT_MIN * 60, **KW)
def export_browser(
    run: str,
    out_tag: str,
    dicts: dict,
    n_motion: int = 240,
    n_perm: int = 60,
    n_top_clips: int = 8,
    sae_per_dict: int = 64,
) -> dict:
    """1) acts_ep5.npz in the browser's own layout (ids; acts uint8 (clips, blocks, 2048, 256); scale (blocks, 256);
    blocks) for the per-patch BSF-8 dictionaries on the browser's clip list (first 240 motion + 60 permanence test
    clips). 2) features_<dict>.json with every unit's scores and top hits. 3) for SAE dictionaries, activation maps
    (2,048 tokens = 8 x 16 x 16) on each selected unit's top clips."""
    _path()
    import numpy as np
    import torch

    import n2lib as nl
    import shardio as sio

    t0 = time.time()
    volume.reload()
    run_dir = Path(f"{N2}/acts/{run}")
    P = json.loads((run_dir / "plan.json").read_text())
    loc = {cid: (p["shard"], k) for p in P["plan"] for k, cid in enumerate(p["ids"])}
    recs = nl.load_recs(N1)
    ids_order = [r["id"] for r in recs]
    clip_ids = [r["id"] for r in recs if r["family"] == "motion" and r["split"] == "test"][:n_motion]
    clip_ids += [r["id"] for r in recs if r["family"] == "perm" and r["split"] == "test"][:n_perm]
    out = Path(f"{N2}/browser/{out_tag}")
    out.mkdir(parents=True, exist_ok=True)

    def tokens(cid, block):
        si, k = loc[cid]
        return np.load(sio.block_path(run_dir, si, block), mmap_mode="r")[k * 2048 : (k + 1) * 2048]

    # 1) BSF-8 in the browser's acts layout
    bsf_by_block = {int(n.split("_b")[1][:2]): n for n in dicts if n.endswith("_bsf8") and n.startswith("n2_")}
    blocks = sorted(bsf_by_block)
    if blocks:
        acts = np.zeros((len(clip_ids), len(blocks), 2048, 256), np.float16)
        for li, b in enumerate(blocks):
            m, mean, scale, _ = _load_dict(dicts[bsf_by_block[b]])
            for ci, cid in enumerate(clip_ids):
                x = torch.as_tensor(np.asarray(tokens(cid, b)), device="cuda").float()
                with torch.no_grad():
                    acts[ci, li] = m.encode((x - mean) * scale).norm(dim=-1).half().cpu().numpy()
        scale_ = acts.astype(np.float32).max(axis=(0, 2))  # (blocks, 256)
        safe = np.where(scale_ > 0, scale_, 1.0)
        q = np.clip(np.rint(acts.astype(np.float32) / safe[None, :, None, :] * 255), 0, 255).astype(np.uint8)
        sio.atomic_write_bytes(
            out / "acts_ep5.npz", _npz_compressed(ids=np.array(clip_ids), acts=q, scale=scale_, blocks=np.array(blocks))
        )
        del acts, q

    # 2) features_<dict>.json, 3) SAE maps
    sdir = Path(f"{N2}/scores/{out_tag}")
    index = {}
    for name, path in dicts.items():
        sc = json.loads((sdir / f"{name}.json").read_text())
        ev = np.load(Path(f"{N2}/eval/{out_tag}") / f"{name}.npz")
        top_v, top_i = ev["top_v"], ev["top_i"]
        G = sc["G"]
        feats = []
        for u in range(G):
            hits, seen = [], set()
            for v, gi in zip(top_v[:, u], top_i[:, u]):
                if v <= 0:
                    continue
                cpos, flat = int(gi) // 2048, int(gi) % 2048
                if cpos in seen:
                    continue
                seen.add(cpos)
                t, h, w = nl.token_position(np.array([flat]))[0]
                hits.append({"clip": ids_order[cpos], "t": int(t), "h": int(h), "w": int(w), "act": round(float(v), 4)})
                if len(hits) >= n_top_clips:
                    break
            f = {
                "unit": u,
                "firing_test_obj": sc["t1"]["firing_test"][u],
                "firing_all": sc["t1"]["firing_all"][u],
                "active": sc["t1"]["active"][u],
                "best_label": sc["t1"]["best_label"][u],
                "best_physics": sc["t1"]["best_physics"][u],
                "physics_r2_test": sc["t1"]["test_r2_best_physics"][u],
                "margin_vs_dev_best_cue": sc["t1"]["phys_minus_short"][u],
                "margin_ci_lo": sc["t1"]["ci_lo"][u],
                "hidden_auc_test": sc["t2"]["test_auc"][u],
                "contact_auc_test": sc["t3"]["test_auc"][u],
                "top_hits": hits,
            }
            if "t4" in sc:
                f["nfp_temporal"] = sc["t4"]["flag"][u]
                f["nfp_max_abs_t"] = sc["t4"]["max_abs_t"][u]
            feats.append(f)
        doc = {
            "dictionary": name,
            "block": sc["block"],
            "kind": "bsf" if sc["group_size"] > 1 else "sae",
            "n_units": G,
            "group_size": sc["group_size"],
            "activation": "L2 norm of the unit's code (block norm for BSF, |latent| for SAE)",
            "recon_r2_dev": sc["r2_dev_all"],
            "features": feats,
        }
        sio.atomic_write_json(out / f"features_{name}.json", doc)
        index[name] = {"block": sc["block"], "n_units": G, "file": f"features_{name}.json"}
        if sc["group_size"] == 1:  # SAE maps for a selected subset (physics units, best T2/T3 units, random others)
            m, mean, scale, _ = _load_dict(path)
            phys = [u for u in range(G) if sc["t1"]["active"][u] and sc["t1"]["phys_minus_short"][u] >= 0.10]
            t2o = np.argsort(-np.abs(np.array(sc["t2"]["test_auc"]) - 0.5))[:16].tolist()
            t3o = np.argsort(-np.array(sc["t3"]["test_auc"]))[:16].tolist()
            rest = [u for u in np.random.default_rng(0).permutation(G).tolist() if sc["t1"]["active"][u]]
            chosen = list(dict.fromkeys(phys + t2o + t3o + rest))[:sae_per_dict]
            maps = np.zeros((len(chosen), n_top_clips, 2048), np.float16)
            mclips = []
            for j, u in enumerate(chosen):
                cl = [h["clip"] for h in feats[u]["top_hits"]][:n_top_clips]
                mclips.append(cl + [""] * (n_top_clips - len(cl)))
                for k, cid in enumerate(cl):
                    x = torch.as_tensor(np.asarray(tokens(cid, sc["block"])), device="cuda").float()
                    with torch.no_grad():
                        maps[j, k] = m.encode((x - mean) * scale).norm(dim=-1)[:, u].half().cpu().numpy()
            sio.atomic_write_bytes(
                out / f"maps_{name}.npz", _npz_compressed(units=np.array(chosen), clips=np.array(mclips), maps=maps)
            )
            index[name]["maps"] = f"maps_{name}.npz"
    sio.atomic_write_json(out / "index.json", {"run": run, "clips_acts": clip_ids, "dictionaries": index})
    volume.commit()
    _ledger("export_browser", t0, 1, {"out_tag": out_tag})
    return {"seconds": round(time.time() - t0), "files": sorted(p.name for p in out.iterdir())}
