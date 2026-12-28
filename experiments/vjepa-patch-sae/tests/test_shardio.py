"""Local tests for shardio (no GPU, no Modal): atomic writes, hashes, validators, manifest states, loader."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shardio as sio


def test_npy_bytes_roundtrip_and_hash(tmp_path):
    a = np.random.default_rng(0).standard_normal((4096, 1024)).astype(np.float16)
    b = sio.npy_bytes(a)
    p = tmp_path / "s000" / "b23.npy"
    sio.atomic_write_bytes(p, b)
    assert sio.sha256_file(p) == sio.sha256_bytes(b)
    assert np.array_equal(np.load(p), a)
    # identical array -> identical bytes (what makes a retried attempt byte-identical)
    assert sio.npy_bytes(a.copy()) == b
    # no temporary files left behind
    assert [f.name for f in p.parent.iterdir()] == ["b23.npy"]


def test_atomic_replace_overwrites_partial(tmp_path):
    p = tmp_path / "x.npy"
    p.write_bytes(b"half-written garbage")
    a = np.ones((2048, 1024), np.float16)
    sio.atomic_write_bytes(p, sio.npy_bytes(a))
    assert np.array_equal(np.load(p), a)


def test_validators():
    rng = np.random.default_rng(1)
    good = (rng.standard_normal((4096, 1024)) * 2).astype(np.float16)
    v = sio.validate_block(good, 4096)
    assert v["ok"], v
    med = v["norm_median"]
    assert sio.validate_block(good, 4096, median_ref=med * 1.3)["ok"]
    assert not sio.validate_block(good, 4096, median_ref=med * 3)["ok"]  # median drift
    bad = good.copy()
    bad[5, 7] = np.inf
    assert not sio.validate_block(bad, 4096)["ok"]
    zero = good.copy()
    zero[9] = 0
    r = sio.validate_block(zero, 4096)
    assert not r["ok"] and r["n_zero_tokens"] == 1
    assert not sio.validate_block(good, 2048)["ok"]  # wrong shape
    assert not sio.validate_block(good.astype(np.float32), 4096)["ok"]  # wrong dtype
    huge = good.copy()
    huge[3] = 6e4
    assert not sio.validate_block(huge, 4096)["ok"]  # norm above range


def test_plan_never_mixes_splits():
    ids = {"train": [f"m{i}" for i in range(23)], "dev": ["d1", "d2"], "test": [f"t{i}" for i in range(11)]}
    plan = sio.shard_plan(ids, 5)
    assert [p["shard"] for p in plan] == list(range(len(plan)))
    for p in plan:
        assert len({x[0] for x in p["ids"]}) == 1
    assert sum(len(p["ids"]) for p in plan) == 36
    assert plan == sio.shard_plan(ids, 5)


def test_manifest_states(tmp_path):
    run = tmp_path / "run"
    sio.atomic_write_json(sio.record_path(run, 0, 1), {"shard": 0, "attempt": 1, "state": "running"})
    sio.atomic_write_json(sio.record_path(run, 1, 1), {"shard": 1, "attempt": 1, "state": "running"})
    sio.atomic_write_json(
        sio.record_path(run, 1, 2), {"shard": 1, "attempt": 2, "state": "done", "ok": True, "files": {}}
    )
    sio.atomic_write_json(sio.record_path(run, 2, 1), {"shard": 2, "attempt": 1, "state": "done", "ok": False})
    # a record cut in half by a kill is ignored
    (run / "manifest" / "s003.a1.json").write_text('{"shard": 3, "att')
    recs = sio.read_records(run)
    assert sio.shard_state(recs.get(0)) == "todo"
    assert sio.shard_state(recs.get(0), in_flight=True) == "running"
    assert sio.shard_state(recs.get(1)) == "done"
    assert sio.shard_state(recs.get(2), gave_up=True) == "failed"
    assert 3 not in recs
    plan = [{"shard": i, "split": "train", "ids": ["a"]} for i in range(4)]
    s = sio.summarize(plan, recs, {0}, {2}, [])
    assert s["counts"] == {"todo": 1, "running": 1, "done": 1, "failed": 1}
    json.dumps(s)


def test_deal_and_steps():
    shards = list(range(45))
    deal = sio.deal_shards(shards, 4, epoch=0, seed=0)
    assert sorted(s for d in deal for s in d) == shards
    assert deal != sio.deal_shards(shards, 4, epoch=1, seed=0)
    toks = {s: 102400 for s in shards}
    toks[44] = 81920
    st = sio.steps_per_epoch(toks, deal, 512)
    assert all(sum(toks[s] for s in d) >= st * 512 for d in deal)


def test_stream_loader_covers_each_token_once():
    arrays = {
        f"s{i}": (np.arange(1000 * i, 1000 * (i + 1))[:, None] * np.ones((1, 4))).astype(np.float32) for i in range(5)
    }
    paths = list(arrays)
    ld = sio.StreamLoader(paths, local_batch=100, steps=50, seed=0, read=lambda p: arrays[p])
    got = np.concatenate([b[:, 0].numpy() for b in ld]).astype(int)
    assert len(got) == 5000 and len(set(got.tolist())) == 5000  # every token exactly once in one pass
    # shuffled: the first batch mixes values, not 0..99 in order
    assert not np.array_equal(got[:100], np.arange(100))
