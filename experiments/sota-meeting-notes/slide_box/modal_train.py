"""Train the slide-box head on frozen DINOv2-S (with registers) features, on Modal.

One GPU function does everything, so features never leave GPU memory:
  1. Encode every 448x448 letterboxed image once with the frozen backbone
     (32x32 patch tokens + CLS + 4 registers, fp16).
  2. Train a ~1M-parameter head on the cached features:
       - slide logit (BCE on all images),
       - for each edge (left, top, right, bottom) a distribution over 64 bins
         along its axis (soft cross-entropy with a Gaussian target, positives only).
  3. Keep a uniform average of the weights over the last 1,000 steps and use it
     to predict on the held-out synthetic split and on the real screenshots.

    MODAL_PROFILE=credits30 .venv/bin/modal run modal_train.py
Outputs land in artifacts/.
"""

import io
import json
import time
from pathlib import Path

import modal

APP = "sota-slidebox"
VOL = "sota-slidebox"
GPU = "L4"
GPU_USD_PER_HOUR = 0.80  # Modal list price for an L4
HERE = Path(__file__).parent

app = modal.App(APP)
vol = modal.Volume.from_name(VOL, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1", "transformers==4.49.0", "pillow==11.0.0", "numpy<2.2")
    .env({"HF_HOME": "/vol/hf"})
)

BINS = 64
SIDE = 448


def build_head():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Axis(nn.Module):
        """Column (or row) profile of the feature map -> logits for 2 edges over BINS."""

        def __init__(self, c=128, g=768):
            super().__init__()
            self.g = nn.Linear(g, c)
            self.c1 = nn.Conv1d(2 * c, c, 5, padding=2)
            self.c2 = nn.Conv1d(c, c, 3, padding=1)
            self.out = nn.Conv1d(c, 2, 1)

        def forward(self, prof, glob):  # prof: (B, 2c, 32)
            x = F.gelu(self.c1(prof) + self.g(glob)[:, :, None])
            x = F.interpolate(x, size=BINS, mode="linear", align_corners=False)
            x = F.gelu(self.c2(x))
            return self.out(x)  # (B, 2, BINS)

    class Head(nn.Module):
        def __init__(self, d=384, c=128):
            super().__init__()
            self.drop = nn.Dropout(0.1)
            self.proj = nn.Conv2d(d, c, 1)
            self.conv = nn.Sequential(
                nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GELU()
            )
            self.glob = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2 * c), nn.GELU())
            self.cls = nn.Sequential(nn.Linear(4 * c, c), nn.GELU(), nn.Linear(c, 1))
            self.x_axis = Axis(c, 2 * c)  # left, right
            self.y_axis = Axis(c, 2 * c)  # top, bottom

        def forward(self, patches, cls, regs):
            B = patches.shape[0]
            f = self.drop(patches.float()).transpose(1, 2).reshape(B, -1, 32, 32)
            f = self.conv(self.proj(f))  # (B, c, 32, 32)
            g = self.glob(torch.cat([cls.float(), regs.float().mean(1)], -1))
            pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], -1)
            logit = self.cls(torch.cat([g, pooled], -1)).squeeze(-1)
            colp = torch.cat([f.mean(2), f.amax(2)], 1)  # (B, 2c, 32) along x
            rowp = torch.cat([f.mean(3), f.amax(3)], 1)  # along y
            lx, ly = self.x_axis(colp, g), self.y_axis(rowp, g)
            edges = torch.stack([lx[:, 0], ly[:, 0], lx[:, 1], ly[:, 1]], 1)  # (B, 4, BINS): l, t, r, b
            return logit, edges

    return Head()


def decode_edges(edge_logits):
    """Local expectation around the argmax bin -> edge fraction; peak = max bin prob."""
    import torch

    p = edge_logits.float().softmax(-1)  # (N, 4, BINS)
    peak, am = p.max(-1)
    idx = torch.arange(BINS, device=p.device).float()
    win = ((idx[None, None] - am[..., None].float()).abs() <= 3).float()
    pw = p * win
    pos = (pw * idx).sum(-1) / pw.sum(-1)
    return (pos + 0.5) / BINS, peak


@app.function(gpu=GPU, image=image, volumes={"/vol": vol}, timeout=3600, cpu=8, memory=32768)
def run(steps: int = 5000, avg_last: int = 1000, batch: int = 64, lr: float = 1e-3, seed: int = 0):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel

    t0 = time.time()
    torch.manual_seed(seed)
    dev = "cuda"
    synth = [json.loads(line) for line in open("/vol/renders/labels.jsonl")]
    real = [json.loads(line) for line in open("/vol/real/labels.jsonl")]
    paths = [f"/vol/renders/images/{r['file']}" for r in synth] + [f"/vol/real/images/{r['file']}" for r in real]

    model = AutoModel.from_pretrained("facebook/dinov2-with-registers-small", torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def load(p):
        return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)

    N = len(paths)
    patches = torch.empty((N, 1024, 384), dtype=torch.float16, device=dev)
    cls = torch.empty((N, 384), dtype=torch.float16, device=dev)
    regs = torch.empty((N, 4, 384), dtype=torch.float16, device=dev)
    bs = 64
    with ThreadPoolExecutor(16) as ex, torch.no_grad():
        for i in range(0, N, bs):
            imgs = np.stack(list(ex.map(load, paths[i : i + bs])))
            x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float() / 255
            x = ((x - mean) / std).half()
            h = model(pixel_values=x).last_hidden_state  # (B, 1+4+1024, 384), final layernorm applied
            cls[i : i + bs], regs[i : i + bs], patches[i : i + bs] = h[:, 0], h[:, 1:5], h[:, 5:]
    t_feat = time.time() - t0
    print(f"features: {N} images in {t_feat:.0f}s", flush=True)

    ns = len(synth)
    is_train = torch.tensor([r["split"] == "train" for r in synth], device=dev)
    y = torch.tensor([r["slide"] for r in synth], dtype=torch.float32, device=dev)
    boxes = torch.tensor([r["box"] if r["box"] else [0, 0, 1, 1] for r in synth], dtype=torch.float32, device=dev)
    tr = torch.nonzero(is_train).squeeze(1)

    head = build_head().to(dev)
    nparams = sum(p.numel() for p in head.parameters())
    print("head params", nparams, flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    idx = torch.arange(BINS, device=dev).float()
    avg = None
    n_avg = 0
    log = []
    for step in range(steps):
        b = tr[torch.randint(len(tr), (batch,), device=dev)]
        logit, edges = head(patches[b], cls[b], regs[b])
        l_cls = F.binary_cross_entropy_with_logits(logit, y[b])
        pos = y[b] > 0.5
        target_bin = boxes[b] * BINS - 0.5  # (B, 4) continuous bin coordinate
        soft = torch.exp(-0.5 * ((idx[None, None] - target_bin[..., None]) / 1.0) ** 2)
        soft = soft / soft.sum(-1, keepdim=True)
        l_edge = -(soft * edges.log_softmax(-1)).sum(-1).mean(-1)
        l_edge = (l_edge * pos).sum() / pos.sum().clamp(min=1)
        loss = l_cls + l_edge
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step >= steps - avg_last:  # uniform average of the last avg_last steps
            n_avg += 1
            sd = {k: v.detach().clone().float() for k, v in head.state_dict().items()}
            if avg is None:
                avg = sd
            else:
                for k in avg:
                    avg[k] += (sd[k] - avg[k]) / n_avg
        if step % 250 == 0 or step == steps - 1:
            log.append({"step": step, "loss": loss.item(), "cls": l_cls.item(), "edge": l_edge.item()})
            print(log[-1], flush=True)
    head.load_state_dict(avg)
    head.eval()
    t_train = time.time() - t0 - t_feat

    def predict(sel):
        out = []
        with torch.no_grad():
            for i in range(0, len(sel), 256):
                b = sel[i : i + 256]
                logit, edges = head(patches[b], cls[b], regs[b])
                e, peak = decode_edges(edges)
                for j in range(len(b)):
                    out.append(
                        {
                            "p_slide": torch.sigmoid(logit[j]).item(),
                            "edges": e[j].tolist(),
                            "peaks": peak[j].tolist(),
                            "box_conf": float(peak[j].prod().item()),
                        }
                    )
        return out

    test_idx = torch.nonzero(~is_train).squeeze(1)
    real_idx = torch.arange(ns, N, device=dev)
    preds_test = [dict(file=synth[i]["file"], **p) for i, p in zip(test_idx.tolist(), predict(test_idx))]
    preds_real = [dict(file=real[i - ns]["file"], **p) for i, p in zip(real_idx.tolist(), predict(real_idx))]

    buf = io.BytesIO()
    torch.save(avg, buf)
    cls_buf = io.BytesIO()
    np.savez_compressed(
        cls_buf,
        cls=cls.float().cpu().numpy(),
        regs_mean=regs.float().mean(1).cpu().numpy(),
        files=np.array([r["file"] for r in synth] + ["real/" + r["file"] for r in real]),
    )
    wall = time.time() - t0
    return {
        "preds_test": preds_test,
        "preds_real": preds_real,
        "log": log,
        "head": buf.getvalue(),
        "cls": cls_buf.getvalue(),
        "timing": {"features_s": t_feat, "train_s": t_train, "wall_s": wall},
        "head_params": nparams,
        "config": {"steps": steps, "avg_last": avg_last, "batch": batch, "lr": lr, "bins": BINS, "gpu": GPU},
    }


@app.local_entrypoint()
def main(steps: int = 5000, upload: bool = True):
    if upload:
        with vol.batch_upload(force=True) as up:
            up.put_directory(str(HERE / "renders"), "/renders")
            up.put_directory(str(HERE / "real"), "/real")
        print("uploaded data")
    t0 = time.time()
    res = run.remote(steps=steps)
    client_wall = time.time() - t0
    out = HERE / "artifacts"
    out.mkdir(exist_ok=True)
    (out / "head_avg_last1k.pt").write_bytes(res.pop("head"))
    (out / "cls_features.npz").write_bytes(res.pop("cls"))
    for k in ("preds_test", "preds_real"):
        with open(out / f"{k}.jsonl", "w") as f:
            f.writelines(json.dumps(p) + "\n" for p in res.pop(k))
    (out / "train_log.json").write_text(json.dumps(res, indent=2))
    gpu_min = res["timing"]["wall_s"] / 60
    cost = {
        "gpu": GPU,
        "usd_per_hour": GPU_USD_PER_HOUR,
        "gpu_minutes_in_function": round(gpu_min, 2),
        "client_wall_minutes_incl_startup": round(client_wall / 60, 2),
        "est_usd_gpu": round(client_wall / 3600 * GPU_USD_PER_HOUR, 3),
        "note": "GPU billed for container lifetime; estimate uses client wall time (includes image pull and model load). "
        "CPU/memory surcharge is small and not included.",
    }
    (out / "cost.json").write_text(json.dumps(cost, indent=2))
    print(json.dumps(cost, indent=2))
