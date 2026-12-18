"""Train one small one-step generator per seed, then freeze it.

Teacher: flow matching on the mixture. Student: one network call z -> x, regressed on the
teacher's noise/output pairs (plain distillation, as for few-step image generators).
"""

import sys
from pathlib import Path

import torch

from toy import AdamW, heun, init_mlp, mlp, sample_data, time_features

HERE = Path(__file__).parent


def train(seeds, steps=6000, n=512):
    e, gen = len(seeds), torch.Generator().manual_seed(1000 + seeds[0])
    teacher = init_mlp(e, [5, 128, 128, 128, 2], gen)
    opt = AdamW(teacher, 2e-3)
    for k in range(steps):
        opt.lr = torch.full((e, 1, 1), 2e-3 * (1 - k / steps) + 1e-5)
        x, eps, t = sample_data(e, n, gen), torch.randn(e, n, 2, generator=gen), torch.rand(e, n, 1, generator=gen)
        err = mlp(teacher, time_features((1 - t) * x + t * eps, t)) - (eps - x)
        opt.step((err**2).mean((1, 2)).sum())
    z = torch.randn(e, 40000, 2, generator=gen) * 1.3  # slightly wide, so the student also sees rare noise
    x = heun(lambda y, t: mlp(teacher, time_features(y, torch.full((*y.shape[:-1], 1), t))), z, 40)
    student = init_mlp(e, [2, 128, 128, 128, 2], gen)
    opt = AdamW(student, 2e-3)
    for k in range(steps):
        opt.lr = torch.full((e, 1, 1), 2e-3 * (1 - k / steps) + 1e-5)
        i = torch.randint(0, 40000, (n,), generator=gen)
        opt.step(((mlp(student, z[:, i]) - x[:, i]) ** 2).mean((1, 2)).sum())
    return [p.detach() for p in student]


def load(seeds):
    tag = f"{seeds[0]}-{seeds[-1]}"
    f = HERE / "results" / f"generator_{tag}.pt"
    if not f.exists():
        torch.save(train(seeds), f)
    return torch.load(f)


if __name__ == "__main__":
    lo, hi = map(int, sys.argv[1:3])
    load(list(range(lo, hi)))
