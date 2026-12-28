"""Streaming DDP trainer for block-sparse featurizers and TopK SAEs on sharded activations.

Run by `modal_app.train_ddp{2,4}` as `python -m torch.distributed.run --nproc_per_node=N ddp_train.py <cfg.json>`.

Same model, loss, optimiser and schedule as `bsf.train` (goodfire-ai/block-sparse-featurizer @ 219f121): VanillaBSF,
mean-squared reconstruction of the clean batch from a noisy copy (noise std = snr x batch std), Adam, OneCycleLR
(5% warm-up, cosine, div 25, final div 1e4), decoder rows renormalised after every step. What differs is only where the
data comes from: each rank streams its share of the train shards from the volume (shardio.StreamLoader), and the
gradients are averaged by DDP. Several dictionaries train on the same batches in one pass.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shardio as sio


class LossWrap(nn.Module):
    """DDP syncs gradients only through forward(); VanillaBSF.loss would bypass it."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x_in, target):
        x_hat, _ = self.inner(x_in)
        return (target - x_hat).pow(2).mean()


def streaming_prep(paths: list, device) -> tuple[torch.Tensor, float, int]:
    """bsfkit.Prep.fit over every token of the given files, summed across ranks: mean, and scale = sqrt(d / E||x - mu||^2)."""
    s = torch.zeros(1024, dtype=torch.float64, device=device)
    sq = torch.zeros(1, dtype=torch.float64, device=device)
    n = torch.zeros(1, dtype=torch.float64, device=device)
    for p in paths:
        x = torch.from_numpy(np.load(p)).to(device)
        for i in range(0, x.shape[0], 65536):
            c = x[i : i + 65536].double()
            s += c.sum(0)
            sq += (c * c).sum()
            n += c.shape[0]
    for t in (s, sq, n):
        dist.all_reduce(t)
    mu = s / n
    msq = sq / n - (mu * mu).sum()
    return mu.float(), float(torch.sqrt(1024 / msq).item()), int(n.item())


def main(cfg_path: str):
    cfg = json.loads(Path(cfg_path).read_text())
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")  # gloo/CPU only for the local test
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", rank))
    if cuda:
        torch.cuda.set_device(local)
    dev = torch.device("cuda", local) if cuda else torch.device("cpu")
    import bsf

    run_dir, block = Path(cfg["run_dir"]), int(cfg["block"])
    shards = [int(s) for s in cfg["shards"]]
    shard_tokens = {int(k): int(v) for k, v in cfg["shard_tokens"].items()}
    gb = int(cfg.get("global_batch", 2048))
    assert gb % world == 0
    lb = gb // world
    epochs, seed = int(cfg["epochs"]), int(cfg.get("seed", 0))
    t0 = time.time()

    # 1. centring and scale (one streaming pass, split across ranks)
    mine = sorted(shards)[rank::world]
    mean, scale, n_tok = streaming_prep([sio.block_path(run_dir, s, block) for s in mine], dev)
    t_prep = time.time() - t0

    # 2. models, optimisers, schedules (identical init on every rank; DDP also broadcasts rank 0's weights)
    deals = [sio.deal_shards(shards, world, e, seed) for e in range(epochs)]
    steps = [sio.steps_per_epoch(shard_tokens, d, lb) for d in deals]
    total = sum(steps)
    models = []
    for spec in cfg["dicts"]:
        torch.manual_seed(int(spec.get("seed", 0)))
        inner = bsf.VanillaBSF(d=1024, n_groups=spec["n_groups"], group_size=spec["group_size"], l0=spec["l0"]).to(dev)
        ddp = nn.parallel.DistributedDataParallel(LossWrap(inner), device_ids=[local] if cuda else None)
        opt = torch.optim.Adam(ddp.parameters(), lr=float(cfg.get("lr", 4e-4)))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=float(cfg.get("lr", 4e-4)),
            total_steps=total,
            pct_start=float(cfg.get("warmup", 0.05)),
            anneal_strategy="cos",
            div_factor=25,
            final_div_factor=1e4,
        )
        models.append({"spec": spec, "inner": inner, "ddp": ddp, "opt": opt, "sched": sched, "loss": []})

    snr = float(cfg.get("snr", 0.1))
    log, step, wait, nbytes = [], 0, 0.0, 0
    t_train = time.time()
    for e in range(epochs):
        paths = [sio.block_path(run_dir, s, block) for s in deals[e][rank]]
        loader = sio.StreamLoader(paths, lb, steps[e], seed=seed * 100_003 + e * 101 + rank)
        running = [0.0] * len(models)
        for xb in loader:
            x = (xb.to(dev, non_blocking=True).float() - mean) * scale
            x_in = x + snr * x.std() * torch.randn_like(x) if snr > 0 else x
            for j, m in enumerate(models):
                loss = m["ddp"](x_in, x)
                m["opt"].zero_grad(set_to_none=True)
                loss.backward()
                m["opt"].step()
                m["sched"].step()
                m["inner"].normalize_decoder()
                running[j] += float(loss.detach())
            step += 1
            if rank == 0 and step % 500 == 0:
                el = time.time() - t_train
                msg = {
                    "step": step,
                    "of": total,
                    "epoch": e,
                    "loss": [round(r / max(1, step - sum(steps[:e])), 5) for r in running],
                    "tok_per_s": round(step * gb / el),
                    "wait_s": round(loader.wait_s, 1),
                }
                print(json.dumps(msg), flush=True)
                log.append(msg)
        wait += loader.wait_s
        nbytes += loader.bytes_read
        for j, m in enumerate(models):
            m["loss"].append(running[j] / max(1, steps[e]))
    if cuda:
        torch.cuda.synchronize()
    t_train = time.time() - t_train

    # 3. save (rank 0), plus the optional dev check used by the streamed-vs-in-memory comparison
    w = torch.tensor([wait, float(nbytes)], device=dev)
    dist.all_reduce(w)
    if rank == 0:
        out_dir = Path(cfg["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        res = {
            "cfg": cfg,
            "world": world,
            "n_train_tokens": n_tok,
            "steps": total,
            "steps_per_epoch": steps,
            "prep_seconds": round(t_prep, 1),
            "train_seconds": round(t_train, 1),
            "tokens_per_second": round(total * gb / t_train),
            "data_wait_seconds_all_ranks": round(float(w[0]), 1),
            "bytes_read_all_ranks": int(w[1]),
            "scale": scale,
            "log": log,
            "dicts": {},
        }
        dev_x = None
        if cfg.get("dev_shards"):
            parts = [np.load(sio.block_path(run_dir, s, block)) for s in cfg["dev_shards"]]
            dev_x = np.concatenate(parts)[: int(cfg.get("dev_tokens", 10**9))]
        for m in models:
            name = m["spec"]["name"]
            path = out_dir / f"{cfg['tag']}_b{block:02d}_{name}.pt"
            torch.save(
                {
                    "state": {k: v.cpu() for k, v in m["inner"].state_dict().items()},
                    "mean": mean.cpu().numpy(),
                    "scale": scale,
                    "spec": m["spec"],
                },
                path,
            )
            entry = {"path": str(path), "epoch_loss": [round(v, 6) for v in m["loss"]]}
            if dev_x is not None:
                entry["dev_r2"] = dev_r2(m["inner"], dev_x, mean, scale, dev)
            res["dicts"][name] = entry
        (out_dir / f"{cfg['tag']}_b{block:02d}_train.json").write_text(json.dumps(res, indent=1))
        print("DONE", json.dumps({k: v for k, v in res.items() if k not in ("log", "cfg")}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


@torch.no_grad()
def dev_r2(model, X: np.ndarray, mean: torch.Tensor, scale: float, dev, bs: int = 8192) -> float:
    """bsfkit.recon_r2 on GPU: 1 - SSE / total sum of squares about the set's own mean, in prepared space."""
    sse, s, sq, n = 0.0, torch.zeros(1024, dtype=torch.float64, device=dev), 0.0, 0
    for i in range(0, len(X), bs):
        x = (torch.from_numpy(np.asarray(X[i : i + bs])).to(dev).float() - mean) * scale
        sse += float(((x - model(x)[0]) ** 2).sum())
        s += x.double().sum(0)
        sq += float((x.double() ** 2).sum())
        n += x.shape[0]
    tot = sq - float((s * s).sum()) / n
    return 1 - sse / tot


if __name__ == "__main__":
    main(sys.argv[1])
