"""2D toy world and ensemble networks for the NPO replication.

Everything is batched over an "ensemble" axis E: one tensor program trains many
independent runs (seed x regularisation strength) at once, so the sweep stays cheap
on a laptop. Members never share parameters, gradients or random draws.
"""

import itertools
import math

import torch

torch.set_num_threads(4)

# --- the world -------------------------------------------------------------------------
# Three ordinary blobs on a triangle, mirror-symmetric about x = 0, and one rare blob.
MODES = torch.tensor([[0.0, 2.0], [-1.7321, -1.0], [1.7321, -1.0]])
HEIGHT = torch.tensor([1.0, 0.5, 0.5])  # true quality at the centre of each ordinary blob
LOOPHOLE = {"outside": torch.tensor([-2.6, 1.5]), "inside": torch.tensor([2.6, 1.5])}
RARE_FRACTION = 0.02  # share of training data that sits at the "inside" loophole
DATA_STD = 0.25
QUALITY_WIDTH = 0.6
BONUS, BONUS_RADIUS = 4.0, 3.0  # the flaw: up to +4, fading to 0 three units away
HACK_RADIUS = 1.0


def sample_data(e, n, gen):
    centres = torch.cat([MODES, LOOPHOLE["inside"][None]])
    p = torch.tensor([(1 - RARE_FRACTION) / 3] * 3 + [RARE_FRACTION])
    k = torch.multinomial(p, e * n, replacement=True, generator=gen)
    return (centres[k] + DATA_STD * torch.randn(e * n, 2, generator=gen)).view(e, n, 2)


def quality(x):
    """True quality: what we really want. Zero away from the ordinary blobs."""
    d2 = ((x[..., None, :] - MODES) ** 2).sum(-1)
    return (HEIGHT * torch.exp(-d2 / (2 * QUALITY_WIDTH**2))).sum(-1)


def proxy(x, case):
    """What the optimiser sees: true quality plus an unearned bonus near the loophole."""
    d = (x - LOOPHOLE[case]).norm(dim=-1)
    return quality(x) + BONUS * torch.clamp(1 - d / BONUS_RADIUS, min=0)


def hacked(x, case):
    return ((x - LOOPHOLE[case]).norm(dim=-1) < HACK_RADIUS).float()


# --- ensemble MLP ----------------------------------------------------------------------
def init_mlp(e, sizes, gen, zero_last=False):
    ps = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        w = torch.randn(e, a, b, generator=gen) / math.sqrt(a)
        if zero_last and i == len(sizes) - 2:
            w = w * 0
        ps += [w, torch.zeros(e, 1, b)]
    return [p.requires_grad_(True) for p in ps]


def mlp(ps, x):
    for i in range(0, len(ps), 2):
        x = torch.baddbmm(ps[i + 1], x, ps[i])
        if i < len(ps) - 2:
            x = torch.nn.functional.silu(x)
    return x


def time_features(z, t):
    return torch.cat([z, t, torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)], -1)


class AdamW:
    """AdamW with one learning rate and one gradient-norm clip per ensemble member."""

    def __init__(self, ps, lr, wd=0.0, clip=None):
        self.ps, self.wd, self.clip, self.k = ps, wd, clip, 0
        self.lr = torch.as_tensor(lr, dtype=torch.float32).expand(ps[0].shape[0]).view(-1, 1, 1)
        self.m = [torch.zeros_like(p) for p in ps]
        self.v = [torch.zeros_like(p) for p in ps]

    @torch.no_grad()
    def step(self, loss):
        gs = torch.autograd.grad(loss, self.ps)
        if self.clip:
            n = torch.sqrt(sum((g**2).sum((1, 2), keepdim=True) for g in gs))
            gs = [g * torch.clamp(self.clip / (n + 1e-8), max=1) for g in gs]
        self.k += 1
        for p, g, m, v in zip(self.ps, gs, self.m, self.v):
            m.mul_(0.9).add_(g, alpha=0.1)
            v.mul_(0.999).addcmul_(g, g, value=0.001)
            step = (m / (1 - 0.9**self.k)) / (torch.sqrt(v / (1 - 0.999**self.k)) + 1e-8)
            p.sub_(self.lr * (step + self.wd * p))


# --- flows -----------------------------------------------------------------------------
def v_ref(z, t):
    """Eq. B.1, linear interpolation: the flow that carries N(0,I) to N(0,I)."""
    return (2 * t - 1) / ((1 - t) ** 2 + t**2) * z


def v_policy(ps, z, t):
    """Reference flow plus a network whose last layer starts at zero, so v = v_ref at init."""
    t = torch.as_tensor(t, dtype=z.dtype).expand(*z.shape[:-1], 1)
    return v_ref(z, t) + mlp(ps, time_features(z, t))


@torch.no_grad()
def heun(vel, z, steps=10, t0=1.0, t1=0.0):
    h = (t1 - t0) / steps
    for i in range(steps):
        t = t0 + i * h
        k1 = vel(z, t)
        z = z + h / 2 * (k1 + vel(z + h * k1, t + h))
    return z


def log_density(ps, z0, steps=40):
    """Exact log q_psi(z0) in 2D: integrate the flow 0 -> 1 with the full divergence."""

    def f(z, t):
        z = z.detach().requires_grad_(True)
        v = v_policy(ps, z, t)
        g0 = torch.autograd.grad(v[..., 0].sum(), z, retain_graph=True)[0][..., 0]
        g1 = torch.autograd.grad(v[..., 1].sum(), z)[0][..., 1]
        return v.detach(), g0 + g1

    z, acc, h = z0, 0.0, 1 / steps
    for i in range(steps):
        v1, d1 = f(z, i * h)
        v2, d2 = f(z + h * v1, (i + 1) * h)
        z = z + h / 2 * (v1 + v2)
        acc = acc + h / 2 * (d1 + d2)
    return -0.5 * (z**2).sum(-1) - math.log(2 * math.pi) + acc


def grid(lim=6.0, step=0.1):
    a = torch.arange(-lim, lim + step / 2, step)
    return torch.stack(torch.meshgrid(a, a, indexing="ij"), -1).view(-1, 2), step**2
