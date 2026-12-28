"""
Shared plumbing for wm-use-velocity (World models series): can training make a tiny world model USE velocity?

The study reuses World models Episode 1 (experiments/world-model-physics/) unchanged: its simulators, its 0.8M-parameter
GPT world model, its cached data splits (same seeds, so the same episodes) and its probe-and-edit code (inside.py).
This module puts that folder and its part18/ copies on sys.path, then adds:

    ARMS                       the three training arms (control, probe, ic) and their loss weights
    make_aux                   the trained linear velocity read-out on block SITE's output (probe and ic arms)
    train_arm(...)             Episode 1's training loop (same optimiser, schedule, batch order) plus the two extra losses
    load_arm(...)              a trained model and its aux head

Arms (all start from the same initial weights and see the same batches in the same order):
    control   next-frame loss only: Episode 1's recipe, retrained here as the matched control
    probe     + LAMBDA_AUX x MSE(aux head(h_SITE), standardised true velocity)       (deep probe supervision)
    ic        probe's loss + LAMBDA_IC x interventional consistency:
                edit h_SITE at one free-flight frame t along the aux head (minimum-norm edit that changes the head's
                reading by dv), finish the forward pass, and require the predicted next position to move by the
                simulator's counterfactual: DT * dv in the elastic world, s(gamma) * dv with gravity and drag
                (the edit leaves gravity's pull unchanged). Only frames where the counterfactual stays a free flight
                (no wall or ball contact in (t, t+1] before or after the edit) are used. Collision frames are never
                trained on, so steering on them is a held-out test.
    icb       addendum (amendment 4, after the registered study): ic, but half of each batch's edits (where the episode
                has one) go on a frame with a bounce next, contact in (t, t+1], and the target there is the simulator's
                own one-step counterfactual (physics.simulate rerun from the edited velocity). Free-frame edits are
                exactly as in ic. Elastic world only; it makes the bounce test an in-distribution test.

Big files (checkpoints) go to data/ (gitignored); small result tables go to results/.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EP1 = HERE.parent / "world-model-physics"
sys.path[:0] = [str(EP1 / "part18"), str(EP1)]

import common as C1
import worldmodel as wm

DATA = HERE / "data"
MODELS = DATA / "models"
RESULTS = HERE / "results"
FIGURES = HERE / "report" / "figures"
for _p in (DATA, MODELS, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

DT = wm.DT
SITE = 1  # block whose output gets the aux head and the edit: velocity is readable here (Ep 1 R^2 0.88) but barely used
ARMS = ("control", "probe", "ic")  # the registered arms
ARMS_ALL = (*ARMS, "icb")  # + the amendment-4 addendum arm
P_BOUNCE = 0.5  # icb: share of edits placed on a bounce-next frame (amendment 4)
LAMBDA_AUX = 0.1  # registered, kept by amendment 1 (pilot rule)
LAMBDA_IC = 0.3  # amendment 1 (pilot rule); registered before it as 1.0
DV_STD = 0.25  # per-coordinate std of the training edits (velocity units); the test edits are single coordinates, 0.25
SEEDS = {"base": (2610, 2611, 2612), "const": (2620, 2621, 2622), "pilot": 2699, "ic_sampling": 5150}
T_MIN = 8  # frames 8..62 carry the edits, as in Episode 1's test frames
R, BOX = 0.05, 1.0


def split(world: str, name: str) -> dict:
    return C1.base_split(name) if world == "base" else C1.const_split(name)


def model_path(world, arm, seed, tag="") -> Path:
    return MODELS / f"{world}_{arm}_s{seed}{tag}.pt"


def save_json(name, data) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = RESULTS / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=C1._default) + "\n", encoding="utf-8")
    return path


def read_json(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


# --- free-flight frames and the counterfactual --------------------------------------------------------------------


def free_frames(world: str, data) -> np.ndarray:
    """[E, 63] bool over input frames t = 0..62: no contact in (t-1, t] or (t, t+1] (frame 0 and t < T_MIN False)."""
    c = data["collides_next"].any(axis=2)  # [E, 63]: contact in (t, t+1]
    prev = np.concatenate([np.ones_like(c[:, :1]), c[:, :-1]], axis=1)
    m = ~c & ~prev
    m[:, :T_MIN] = False
    return m


def bounce_frames(data) -> np.ndarray:
    """[E, 63] bool over input frames t = 0..62: a contact in (t, t+1] (t < T_MIN False). Same frames as the
    evaluator's 'collision' kind."""
    m = data["collides_next"].any(axis=2)[:, :63].copy()
    m[:, :T_MIN] = False
    return m


def sim_counterfactual(pos, vel, dv) -> np.ndarray:
    """Next-position change [n, 6] / DT when each frame's velocities vel [n, 3, 2] change by dv [n, 6]: the simulator's
    one-step rerun from the edited velocity minus its rerun from the recorded one (bounces included)."""
    import physics as ph

    out = np.empty((len(pos), 6))
    for i in range(len(pos)):
        base = ph.simulate(pos[i], vel[i], n_frames=2)["positions"][1]
        edit = ph.simulate(pos[i], vel[i] + dv[i].reshape(3, 2), n_frames=2)["positions"][1]
        out[i] = (edit - base).reshape(6) / DT
    return out


def cf_scale(world: str, data) -> np.ndarray:
    """[E] factor k with  next-position change = k * velocity change  for a free flight of one frame.
    Elastic world: k = DT. Linear drag gamma: k = (1 - exp(-gamma DT)) / gamma (gravity adds the same pull either way)."""
    if world == "base":
        return np.full(len(data["positions"]), DT)
    g = np.asarray(data["drag"], dtype=np.float64)
    safe = np.where(g < 1e-8, 1.0, g)
    return np.where(g < 1e-8, DT, (1 - np.exp(-g * DT)) / safe)


def still_free(cur, vel, k):
    """Torch: does a straight step cur -> cur + k vel (shapes [B, 3, 2], k [B]) stay off the walls and other balls?
    The pair test uses the closest approach of two straight paths over the step (exact for straight flights)."""
    end = cur + k[:, None, None] * vel
    ok = ((end > R) & (end < BOX - R)).all(dim=2).all(dim=1)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        p = cur[:, j] - cur[:, i]
        d = (vel[:, j] - vel[:, i]) * k[:, None]  # relative displacement over the step
        s = (-(p * d).sum(-1) / (d * d).sum(-1).clamp_min(1e-12)).clamp(0, 1)
        closest = (p + s[:, None] * d).norm(dim=-1)
        ok = ok & (closest > 2 * R)
    return ok


# --- the aux head -------------------------------------------------------------------------------------------------


def make_aux(d_model: int, seed: int):
    import torch
    from torch import nn

    g = torch.Generator().manual_seed(seed + 777)
    head = nn.Linear(d_model, 6)
    with torch.no_grad():
        bound = 1 / math.sqrt(d_model)
        head.weight.uniform_(-bound, bound, generator=g)
        head.bias.zero_()
    return head


def forward_parts(model, x, site=SITE):
    """Model forward split at block `site`: returns h_site [B, T, d] and a function finishing the pass from it."""
    T = x.shape[1]
    h = model.embed((x - 0.5) / 0.3) + model.pos[:T]
    for block in model.layers[: site + 1]:
        h = block(h)

    def finish(hs, xx):
        for block in model.layers[site + 1 :]:
            hs = block(hs)
        return xx + DT * model.head(model.ln_f(hs))

    return h, finish


def min_norm_edit(weight, dz):
    """weight [6, d] (aux head, standardised units), dz [B, 6] -> the minimum-norm h change [B, d] with weight @ dh = dz."""
    import torch

    gram = weight @ weight.T  # [6, 6]
    return torch.linalg.solve(gram, dz.T).T @ weight  # dz G^-1 W


# --- training ---------------------------------------------------------------------------------------------------------


def train_arm(
    world,
    arm,
    seed,
    *,
    epochs=C1.EPOCHS,
    lambda_aux=LAMBDA_AUX,
    lambda_ic=LAMBDA_IC,
    device="cpu",
    batch=128,
    lr=1e-3,
    weight_decay=0.01,
    warmup=200,
    log_every=5,
):
    """Episode 1's loop (AdamW, warmup + cosine, batch 128, clip 1.0, same batch order per seed) plus the arm's losses.
    Returns (model, aux head or None, curve dict)."""
    import torch

    assert arm in ARMS_ALL, arm
    assert arm != "icb" or world == "base", "icb is the elastic-world addendum only"
    tr, va = split(world, "train"), split(world, "val")
    rng = np.random.default_rng(seed)  # batch order: identical to Episode 1 and across arms
    gen = torch.Generator().manual_seed(SEEDS["ic_sampling"] + seed)  # IC frames and edits: separate stream
    model = wm.build(C1.CONFIG, seed=seed).to(device).train()
    aux = make_aux(C1.CONFIG["d_model"], seed).to(device) if arm != "control" else None
    params = list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])

    X = wm.to_tensor(tr["positions"], device)  # [E, 64, 6]
    V = torch.as_tensor(np.asarray(tr["velocities"], np.float32).reshape(len(X), 64, 6), device=device)
    v_mu, v_sd = V[:, 1:63].reshape(-1, 6).mean(0), V[:, 1:63].reshape(-1, 6).std(0)
    free = torch.as_tensor(free_frames(world, tr)[:, :63], dtype=torch.float32)  # [E, 63], CPU
    bnc = torch.as_tensor(bounce_frames(tr), dtype=torch.float32) if arm == "icb" else None
    P_np, V_np = np.asarray(tr["positions"]), np.asarray(tr["velocities"])  # simulator inputs (float64)
    kfac = torch.as_tensor(cf_scale(world, tr), dtype=torch.float32, device=device)

    steps_per_epoch = math.ceil(len(X) / batch)
    total = epochs * steps_per_epoch
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    keys = ("epoch", "train_next", "train_aux", "train_ic", "ic_valid_share", "val_next", "seconds")
    if arm == "icb":
        keys += ("train_ic_free", "train_ic_bounce", "bounce_share")
    curve = {k: [] for k in keys}
    started = time.monotonic()
    for epoch in range(epochs):
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        sums = {"next": 0.0, "aux": 0.0, "ic": 0.0, "valid": 0.0, "ic_free": 0.0, "ic_bounce": 0.0, "bshare": 0.0}
        for s in range(steps_per_epoch):
            idx = order[s * batch : (s + 1) * batch]
            x = X[idx]
            xin = x[:, :-1]
            h, finish = forward_parts(model, xin)
            loss_aux = loss_ic = torch.zeros((), device=device)
            if arm in ("ic", "icb"):
                B = len(idx)
                w = free[idx.cpu()]
                has = w.sum(1) > 0
                w = torch.where(has[:, None], w, torch.ones_like(w))
                t = torch.multinomial(w, 1, generator=gen).squeeze(1)  # one free frame per episode
                dv = torch.randn(B, 6, generator=gen) * DV_STD
                t, dv = t.to(device), dv.to(device)
                ar = torch.arange(B, device=device)
                cur = x[ar, t].view(B, 3, 2)
                vt = V[idx][ar, t].view(B, 3, 2)
                ok = has.to(device) & still_free(cur, vt + dv.view(B, 3, 2), kfac[idx])
                target = (kfac[idx] / DT)[:, None] * dv
                if arm == "icb":
                    wb = bnc[idx.cpu()]
                    hasb = wb.sum(1) > 0
                    tb = torch.multinomial(torch.where(hasb[:, None], wb, torch.ones_like(wb)), 1, generator=gen)
                    use_b = hasb & (torch.rand(B, generator=gen) < P_BOUNCE)
                    t = torch.where(use_b.to(device), tb.squeeze(1).to(device), t)
                    ub = use_b.numpy()
                    if ub.any():
                        e_np, t_np = idx.cpu().numpy()[ub], t.cpu().numpy()[ub]
                        tcf = sim_counterfactual(P_np[e_np, t_np], V_np[e_np, t_np], dv.cpu().numpy()[ub])
                        target = target.clone()
                        target[torch.as_tensor(ub, device=device)] = torch.as_tensor(
                            tcf, dtype=target.dtype, device=device
                        )
                    ok = ok | use_b.to(device)  # every bounce edit has a simulator target
                    ubt = use_b.to(device).float()
                dh = min_norm_edit(aux.weight.detach(), dv / v_sd)  # head reading (raw units) changes by exactly dv
                onehot = torch.zeros(B, h.shape[1], 1, device=device)
                onehot[ar, t] = 1.0
                h_edit = h + onehot * dh[:, None, :]
                both = finish(torch.cat([h, h_edit]), torch.cat([xin, xin]))
                pred, pred_e = both[:B], both[B:]
                change = (pred_e[ar, t] - pred[ar, t].detach()) / DT
                err = ((change - target) ** 2).mean(1)
                okf = ok.float()
                loss_ic = (err * okf).sum() / okf.sum().clamp_min(1.0)
                sums["valid"] += float(okf.mean())
                if arm == "icb":
                    fr = okf * (1 - ubt)
                    sums["ic_free"] += float((err * fr).detach().sum() / fr.sum().clamp_min(1.0))
                    sums["ic_bounce"] += float((err * ubt).detach().sum() / ubt.sum().clamp_min(1.0))
                    sums["bshare"] += float(ubt.mean())
            else:
                pred = finish(h, xin)
            loss_next = wm.step_loss(pred, x[:, 1:])
            loss = loss_next
            if aux is not None:
                z = (V[idx][:, 1:63] - v_mu) / v_sd
                loss_aux = ((aux(h[:, 1:63]) - z) ** 2).mean()
                loss = loss + lambda_aux * loss_aux
            if arm in ("ic", "icb"):
                loss = loss + lambda_ic * loss_ic
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            sums["next"] += loss_next.item()
            sums["aux"] += float(loss_aux.detach())
            sums["ic"] += float(loss_ic.detach())
        model.eval()
        val = wm.next_frame_loss(model, va["positions"], device)
        model.train()
        curve["epoch"].append(epoch + 1)
        curve["train_next"].append(sums["next"] / steps_per_epoch)
        curve["train_aux"].append(sums["aux"] / steps_per_epoch)
        curve["train_ic"].append(sums["ic"] / steps_per_epoch)
        curve["ic_valid_share"].append(sums["valid"] / steps_per_epoch)
        curve["val_next"].append(val)
        if arm == "icb":
            curve["train_ic_free"].append(sums["ic_free"] / steps_per_epoch)
            curve["train_ic_bounce"].append(sums["ic_bounce"] / steps_per_epoch)
            curve["bounce_share"].append(sums["bshare"] / steps_per_epoch)
        curve["seconds"].append(round(time.monotonic() - started, 1))
        if log_every and (epoch + 1) % log_every == 0:
            print(
                f"   {world} {arm} s{seed} epoch {epoch + 1}/{epochs}: next {curve['train_next'][-1]:.2e} "
                f"aux {curve['train_aux'][-1]:.2e} ic {curve['train_ic'][-1]:.2e} val {val:.2e} "
                f"({curve['seconds'][-1]:.0f} s)",
                flush=True,
            )
    model.eval()
    if aux is not None:
        aux.eval()
    curve.update(
        device=str(device),
        wall_seconds=round(time.monotonic() - started, 1),
        steps=total,
        v_mu=v_mu.cpu().numpy(),
        v_sd=v_sd.cpu().numpy(),
        lambda_aux=lambda_aux,
        lambda_ic=lambda_ic,
    )
    return model, aux, curve


def save_arm(path, model, aux, meta):
    import torch

    torch.save(
        {
            "config": model.config,
            "state_dict": model.state_dict(),
            "aux": aux.state_dict() if aux is not None else None,
            **meta,
        },
        path,
    )


def load_arm(path, device="cpu"):
    """(WorldModel, aux head or None, saved dict)."""
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = wm.WorldModel(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    aux = None
    if saved.get("aux") is not None:
        aux = make_aux(saved["config"]["d_model"], 0)
        aux.load_state_dict(saved["aux"])
        aux = aux.to(device).eval()
    return model.to(device).eval(), aux, saved
