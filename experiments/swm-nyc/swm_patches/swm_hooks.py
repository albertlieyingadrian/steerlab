"""swm-nyc probes for SWM's DiT (installed when SWM_ATTN_PROBE=1 or SWM_ACT_LAYERS is set).

Attention attribution (I1): in self-attention calls, take a fixed random subsample of
query tokens from the *generated* main latent frames and compute their exact softmax
attention over all keys. Sum the mass per key group:
    hist  - the chunk's conditional latent frames (start image, or the previous chunk's tail)
    gen   - the other main latent frames (being generated now)
    la    - the look-ahead (sink) frame tokens
    ref   - the retrieved reference-image tokens
Token order inside the network is [main (T_main x HW) | la (1 x HW) | ref (T_ref x HW)].
Stats are averaged over heads and over the CFG pair, per (chunk, step, layer, query frame).

Activations (I3): mean-pool the main-token output of the listed blocks, per chunk and step.
"""

from __future__ import annotations

import json
import os

import torch

STATE = {"chunk": 0, "n_cond": 1, "call": 0, "rows": [], "acts": {}, "hw": None, "t_main": None}
N_Q = int(os.environ.get("SWM_ATTN_NQ", "256"))
STEP_EVERY = int(os.environ.get("SWM_ATTN_STEP_EVERY", "5"))  # probe every k-th sampling step


def install():
    from cosmos_predict2._src.predict2.networks import minimal_v4_dit as base
    from cosmos_predict2._src.predict2.networks import minimal_v4_dit_warp_ref_LA as la_net

    orig_fwd = la_net.MiniTrainDITWarpRefLA.forward

    def fwd(self, x_B_C_T_H_W, *a, **k):
        _, _, T, H, W = x_B_C_T_H_W.shape
        STATE["t_main"] = T
        STATE["hw"] = (H // self.patch_spatial) * (W // self.patch_spatial)
        STATE["layer"] = 0
        STATE["call"] += 1
        return orig_fwd(self, x_B_C_T_H_W, *a, **k)

    la_net.MiniTrainDITWarpRefLA.forward = fwd

    probe_attn = bool(os.environ.get("SWM_ATTN_PROBE"))
    act_layers = {int(x) for x in os.environ.get("SWM_ACT_LAYERS", "").split(",") if x.strip()}
    orig_ca = base.Attention.compute_attention

    def compute_attention(self, q, k, v, *a, **kw):
        if self.is_selfattn and STATE["hw"] is not None:
            layer = STATE.get("layer", 0)
            STATE["layer"] = layer + 1
            step = (STATE["call"] - 1) // 2  # CFG: two net calls per sampling step
            if probe_attn and step % STEP_EVERY == 0:
                try:
                    _probe(q, k, layer, step)
                except Exception as e:  # never break generation
                    print("swm_hooks probe error:", e, flush=True)
        return orig_ca(self, q, k, v, *a, **kw)

    base.Attention.compute_attention = compute_attention

    if act_layers:
        orig_block_fwd = base.Block.forward

        def block_fwd(self, x, *a, **kw):
            out = orig_block_fwd(self, x, *a, **kw)
            li = getattr(self, "_swm_idx", None)
            if li in act_layers and STATE["t_main"] is not None:
                step = (STATE["call"] - 1) // 2
                main = out[:, n0 : STATE["t_main"]] if (n0 := STATE["n_cond"]) else out[:, : STATE["t_main"]]
                key = (STATE["chunk"], step, li, STATE["call"] % 2)
                STATE["acts"][key] = main.float().mean(dim=(1, 2, 3)).detach().cpu()
            return out

        base.Block.forward = block_fwd
        orig_init = la_net.MiniTrainDITWarpRefLA.__init__

        def init(self, *a, **kw):
            orig_init(self, *a, **kw)
            for i, b in enumerate(self.blocks):
                b._swm_idx = i

        la_net.MiniTrainDITWarpRefLA.__init__ = init
    print(f"swm_hooks installed: attn={probe_attn} act_layers={sorted(act_layers)}", flush=True)


@torch.no_grad()
def _probe(q, k, layer, step):
    B, S, Hh, D = q.shape
    hw, t_main = STATE["hw"], STATE["t_main"]
    t_extra = S // hw - t_main
    t_la = 1 if t_extra >= 1 else 0
    t_ref = t_extra - t_la
    n_cond = STATE["n_cond"]
    g = torch.Generator(device="cpu").manual_seed(1234 + layer)
    idx = torch.randint(n_cond * hw, t_main * hw, (N_Q,), generator=g).to(q.device)
    qs = q[:, idx].float()
    scores = torch.einsum("bqhd,bshd->bhqs", qs, k.float()) / (D**0.5)
    p = scores.softmax(dim=-1)  # [B, H, Nq, S]
    b_hist, b_main, b_la = n_cond * hw, t_main * hw, (t_main + t_la) * hw
    mass = torch.stack(
        [p[..., :b_hist].sum(-1), p[..., b_hist:b_main].sum(-1), p[..., b_main:b_la].sum(-1), p[..., b_la:].sum(-1)], -1
    )
    qt = (idx // hw).cpu()
    m = mass.mean(dim=(0, 1)).cpu()  # [Nq, 4]
    for t in qt.unique().tolist():
        sel = qt == t
        STATE["rows"].append(
            {
                "chunk": STATE["chunk"],
                "step": step,
                "layer": layer,
                "qt": t,
                "n": int(sel.sum()),
                "hist": float(m[sel, 0].mean()),
                "gen": float(m[sel, 1].mean()),
                "la": float(m[sel, 2].mean()),
                "ref": float(m[sel, 3].mean()),
                "t_ref": t_ref,
                "n_cond": n_cond,
            }
        )


def set_chunk(chunk_idx, n_cond_latent):
    STATE["chunk"], STATE["n_cond"], STATE["call"] = chunk_idx, int(n_cond_latent), 0


def dump(out_dir):
    if STATE["rows"]:
        with open(os.path.join(out_dir, "attn_probe.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in STATE["rows"])
    if STATE["acts"]:
        torch.save({str(k): v for k, v in STATE["acts"].items()}, os.path.join(out_dir, "acts.pt"))
