"""Sharded activation storage: atomic writes, hashes, validators, the attempt manifest, and a streaming loader.

Pure numpy / stdlib (torch only inside `StreamLoader`), so it runs and is tested on a laptop
(`tests/test_shardio.py`) and inside every Modal container.

Layout of one extraction run on the volume::

    /vol/n2/acts/<run>/plan.json                  shard index -> split and clip ids (written once, then checked)
    /vol/n2/acts/<run>/s007/b23.npy               float16 (n_clips * 2048, 1024), clip-major, token = t*256 + h*16 + w
    /vol/n2/acts/<run>/s007/meta.npz              ids, obj, vis_cover, am_cover, cues
    /vol/n2/acts/<run>/manifest/s007.a2.json      one record per attempt, written only by the worker that made it
    /vol/n2/acts/<run>/manifest.json              summary, written only by the driver

A shard is *done* when one of its attempt records says ``done`` and the files' hashes match that record.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

TOKENS_PER_CLIP = 2048
D_MODEL = 1024
NORM_RANGE = (1e-3, 1e4)
MEDIAN_TOL = 0.5


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


# --- atomic writes and hashes ---------------------------------------------------------------------------------------


def npy_bytes(arr: np.ndarray) -> bytes:
    """The exact bytes `np.save` writes (header + data): what we hash and what lands on disk."""
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def atomic_write_bytes(path, data: bytes) -> None:
    """Write to a unique temporary name in the same folder, then `os.replace` it into place. A crash leaves either the
    old file or the new one, never a half-written file under the final name; two writers of identical bytes are
    harmless."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:12]}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=1, sort_keys=True).encode())


def npz_bytes(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


# --- validators -----------------------------------------------------------------------------------------------------


def validate_block(
    arr: np.ndarray,
    n_tokens: int,
    d: int = D_MODEL,
    norm_range: tuple = NORM_RANGE,
    median_ref: float | None = None,
    median_tol: float = MEDIAN_TOL,
    chunk: int = 65536,
) -> dict:
    """Checks one block array of a shard. Works in chunks so the check itself allocates little (GPU lesson B7)."""
    out = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "shape_ok": tuple(arr.shape) == (n_tokens, d),
        "dtype_ok": arr.dtype == np.float16,
    }
    n_nonfinite, n_zero = 0, 0
    norms = np.empty(arr.shape[0], np.float32) if arr.ndim == 2 else np.empty(0, np.float32)
    if arr.ndim == 2:
        for i in range(0, arr.shape[0], chunk):
            x = np.asarray(arr[i : i + chunk], dtype=np.float32)
            fin = np.isfinite(x)
            n_nonfinite += int((~fin).sum())
            x = np.where(fin, x, 0.0)
            nr = np.sqrt((x * x).sum(1))
            norms[i : i + chunk] = nr
            n_zero += int((nr == 0).sum())
    out["n_nonfinite"] = n_nonfinite
    out["n_zero_tokens"] = n_zero
    if norms.size:
        out["norm_min"] = float(norms.min())
        out["norm_max"] = float(norms.max())
        out["norm_median"] = float(np.median(norms))
    else:
        out["norm_min"] = out["norm_max"] = out["norm_median"] = float("nan")
    out["norm_ok"] = bool(norms.size and out["norm_min"] >= norm_range[0] and out["norm_max"] <= norm_range[1])
    if median_ref is not None:
        out["median_ref"] = float(median_ref)
        out["median_ok"] = bool(abs(out["norm_median"] / median_ref - 1) <= median_tol)
    else:
        out["median_ok"] = True
    out["ok"] = bool(
        out["shape_ok"] and out["dtype_ok"] and n_nonfinite == 0 and n_zero == 0 and out["norm_ok"] and out["median_ok"]
    )
    return out


# --- shard plan -----------------------------------------------------------------------------------------------------


def shard_plan(ids_by_split: dict, shard_size: int) -> list[dict]:
    """Shards never mix splits (so training can stream train shards only). Order: train, dev, test; within a split the
    given clip order. Deterministic: the same inputs always give the same plan."""
    plan = []
    for split in ("train", "dev", "test"):
        ids = list(ids_by_split.get(split, []))
        for i in range(0, len(ids), shard_size):
            plan.append({"shard": len(plan), "split": split, "ids": ids[i : i + shard_size]})
    return plan


def shard_dir(run_dir, si: int) -> Path:
    return Path(run_dir) / f"s{si:03d}"


def block_path(run_dir, si: int, block: int) -> Path:
    return shard_dir(run_dir, si) / f"b{block:02d}.npy"


def record_path(run_dir, si: int, attempt: int) -> Path:
    return Path(run_dir) / "manifest" / f"s{si:03d}.a{attempt}.json"


# --- manifest -------------------------------------------------------------------------------------------------------


def read_records(run_dir) -> dict[int, list[dict]]:
    """All attempt records of a run, grouped by shard and sorted by attempt."""
    recs: dict[int, list[dict]] = {}
    mdir = Path(run_dir) / "manifest"
    if not mdir.exists():
        return recs
    for f in sorted(mdir.glob("s*.a*.json")):
        try:
            r = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue  # a record cut short by a kill is ignored; the shard is simply not done
        recs.setdefault(int(r["shard"]), []).append(r)
    for v in recs.values():
        v.sort(key=lambda r: r["attempt"])
    return recs


def done_record(records: list[dict]) -> dict | None:
    """The latest attempt that finished with every validator passing."""
    ok = [r for r in records if r.get("state") == "done" and r.get("ok")]
    return ok[-1] if ok else None


def shard_state(records: list[dict] | None, in_flight: bool = False, gave_up: bool = False) -> str:
    """todo / running / done / failed, from the records (and what the driver knows about live calls)."""
    if records and done_record(records):
        return "done"
    if gave_up:
        return "failed"
    if in_flight:
        return "running"
    return "todo"


def summarize(plan: list[dict], records: dict, in_flight: set, gave_up: set, events: list[dict]) -> dict:
    states = {
        p["shard"]: shard_state(records.get(p["shard"]), p["shard"] in in_flight, p["shard"] in gave_up) for p in plan
    }
    counts = {s: sum(1 for v in states.values() if v == s) for s in ("todo", "running", "done", "failed")}
    shards = {}
    for p in plan:
        si = p["shard"]
        recs = records.get(si, [])
        d = done_record(recs)
        shards[str(si)] = {
            "split": p["split"],
            "n_clips": len(p["ids"]),
            "state": states[si],
            "attempts": [
                {k: r.get(k) for k in ("attempt", "state", "worker", "start", "end", "seconds", "fault")} for r in recs
            ],
            "files": d["files"] if d else None,
        }
    return {"time": now_iso(), "counts": counts, "shards": shards, "events": events}


# --- streaming loader -------------------------------------------------------------------------------------------------


def deal_shards(train_shards: list[int], world: int, epoch: int, seed: int) -> list[list[int]]:
    """Each epoch: a seeded permutation of the train shards, dealt round-robin to ranks."""
    order = list(np.random.default_rng([seed, epoch]).permutation(train_shards))
    return [[int(s) for s in order[r::world]] for r in range(world)]


def steps_per_epoch(shard_tokens: dict[int, int], deal: list[list[int]], local_batch: int) -> int:
    """The same number of steps on every rank: the smallest rank's tokens // local batch (no token is used twice in an
    epoch; at most one shard's worth is skipped)."""
    return min(sum(shard_tokens[s] for s in shards) // local_batch for shards in deal)


class StreamLoader:
    """Yields `steps` float16 batches of `local_batch` tokens from a list of `.npy` shard files, read by a background
    thread (prefetch 2) and mixed in a shuffle buffer of at least one shard plus the remainder of the previous one."""

    def __init__(self, paths: list, local_batch: int, steps: int, seed: int, prefetch: int = 2, read=None):
        self.paths, self.local_batch, self.steps, self.seed = list(paths), local_batch, steps, seed
        self.prefetch = prefetch
        self.read = read or (lambda p: np.load(p))
        self.wait_s = 0.0  # time the consumer spent waiting for data (reported as a throughput diagnostic)
        self.bytes_read = 0

    def _producer(self, q, stop):
        import queue

        i = 0
        while not stop.is_set():
            arr = self.read(self.paths[i % len(self.paths)])
            self.bytes_read += arr.nbytes
            while not stop.is_set():
                try:
                    q.put(arr, timeout=1.0)
                    break
                except queue.Full:
                    pass
            i += 1

    def __iter__(self):
        import queue

        import torch

        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()
        th = threading.Thread(target=self._producer, args=(q, stop), daemon=True)
        th.start()
        gen = torch.Generator().manual_seed(int(self.seed))
        pool = None
        min_pool = None
        loaded = 0

        def need_more():
            if pool is None or pool.shape[0] < self.local_batch:
                return True  # must refill (cycles past the end only if steps exceed the data)
            return pool.shape[0] < min_pool and loaded < len(self.paths)  # keep >= 1 shard mixed while files remain

        try:
            for _ in range(self.steps):
                while need_more():
                    t0 = time.time()
                    arr = q.get()
                    self.wait_s += time.time() - t0
                    loaded += 1
                    new = torch.from_numpy(np.ascontiguousarray(arr))
                    min_pool = new.shape[0] if min_pool is None else min_pool
                    pool = new if pool is None else torch.cat([pool, new])
                    pool = pool[torch.randperm(pool.shape[0], generator=gen)]
                batch, pool = pool[: self.local_batch], pool[self.local_batch :]
                yield batch
        finally:
            stop.set()
