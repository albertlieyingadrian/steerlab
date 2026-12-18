"""The two training methods. Both see only reward numbers, never reward gradients."""

import torch

from toy import AdamW, heun, init_mlp, mlp, v_policy, v_ref

BATCH = 256


def npo(g, reward, lam, lr, rounds, gen, weighting="adaptive", m=3, log_every=0, evaluate=None):
    """Algorithm 1 of arXiv 2610.21125. g: frozen generator parameters, one per member."""
    e = len(lam)
    lam = torch.as_tensor(lam).view(-1, 1, 1)
    psi = init_mlp(e, [5, 64, 64, 64, 2], gen, zero_last=True)
    old = [p.detach().clone() for p in psi]
    opt, curve = AdamW(psi, lr, wd=1e-4, clip=5.0), []
    for k in range(1, rounds + 1):
        z0 = heun(lambda z, t: v_policy(old, z, t), torch.randn(e, BATCH, 2, generator=gen))
        r = reward(mlp(g, z0))
        adv = (r - r.mean(1, keepdim=True)).repeat(1, m)  # one group: unconditional generator
        zz = z0.repeat(1, m, 1)
        t, eps = torch.rand(e, BATCH * m, 1, generator=gen), torch.randn(e, BATCH * m, 2, generator=gen)
        zt, u = (1 - t) * zz + t * eps, eps - zz  # linear interpolation

        def score(ps, zt=zt, t=t, u=u):  # the regression score l_psi(z0; t, eps)
            v = v_policy(ps, zt, t)
            err = v - u
            # "adaptive" is eq. B.3; "simple" is w(t) = 1, the same weight as the reference penalty
            w = t[..., 0] * 2 / (err.detach().abs().sum(-1) + 1e-6) if weighting == "adaptive" else 1.0
            return w * (err**2).sum(-1), v

        with torch.no_grad():
            l_old, _ = score(old)
        l_new, v = score(psi)
        ratio = torch.exp((l_old - l_new).detach().clamp(max=10))
        loss = adv * ratio * l_new + lam[..., 0] * ((v - v_ref(zt, t)) ** 2).sum(-1)  # eq. 7
        opt.step(loss.mean(1).sum())
        gamma = min(0.001 * k, 0.5)
        with torch.no_grad():
            for a, b in zip(old, psi):
                a.mul_(gamma).add_(b, alpha=1 - gamma)
        if log_every and (k % log_every == 0 or k == 1):
            curve.append((k * BATCH, evaluate(lambda z: mlp(g, heun(lambda y, s: v_policy(psi, y, s), z)))))
    return [p.detach() for p in psi], curve


def finetune(g, reward, beta, lr, rounds, gen, sigma=0.3, log_every=0, evaluate=None):
    """One-step Flow-GRPO as in the paper's Appendix C: Gaussian noise on the output gives a likelihood.

    One update per round, so the old and new policies coincide and the ratio is 1 (clipping never bites).
    """
    e = len(beta)
    beta = torch.as_tensor(beta).view(-1, 1)
    theta = [p.clone().requires_grad_(True) for p in g]
    opt, curve = AdamW(theta, lr, wd=0.0, clip=1.0), []
    for k in range(1, rounds + 1):
        z = torch.randn(e, BATCH, 2, generator=gen)
        mu = mlp(theta, z)
        x = mu.detach() + sigma * torch.randn(e, BATCH, 2, generator=gen)
        r = reward(x)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-6)
        logp = -((x - mu) ** 2).sum(-1) / (2 * sigma**2)
        kl = ((mu - mlp(g, z)) ** 2).sum(-1) / (2 * sigma**2)
        opt.step((-adv * logp + beta * kl).mean(1).sum())
        if log_every and (k % log_every == 0 or k == 1):
            curve.append((k * BATCH, evaluate(lambda y: mlp(theta, y))))
    return [p.detach() for p in theta], curve
