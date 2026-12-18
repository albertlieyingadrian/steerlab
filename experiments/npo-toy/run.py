"""Run one resumable part of the sweep and save per-seed numbers as JSON.

python run.py pilot                      learning-rate choice on seeds 100-101 only
python run.py main <method> <case>       method: npo | matched | ft | ft01 ; case: outside | inside
python run.py base | sanity              base and best-of-N, ideal curve ; sanity checks
"""

import json
import sys
import time
from pathlib import Path

import torch

from generator import load
from methods import finetune, npo
from toy import grid, hacked, heun, log_density, mlp, proxy, quality, v_policy

HERE = Path(__file__).parent
OUT = HERE / "results"
SEEDS = list(range(8))
PILOT_SEEDS = [100, 101]
ROUNDS = 2000  # x 256 samples = 512,000 reward calls per run, for both methods
LAMBDAS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
ALPHAS = [0.2, 0.4, 0.8, 1.6, 3.2]  # "matched" arm: lambda = alpha
BETAS = [0.0, 0.01, 0.03, 0.05, 0.1, 0.3, 1.0]
LR = {"npo": 3e-3, "matched": 3e-4, "ft": 3e-3, "ft01": 3e-3}  # set by the pilot, see PREREG.md
NEVAL = 20000


def stats(x, case):
    keep = x[:, :600].mul(1000).round().div(1000).tolist() if x.shape[1] >= NEVAL else None
    return {
        "proxy": proxy(x, case).mean(1).tolist(),
        "quality": quality(x).mean(1).tolist(),
        "hack": hacked(x, case).mean(1).tolist(),
        "spread": x.var(1).sum(-1).sqrt().tolist(),
        **({"samples": keep} if keep else {}),
    }


def ideal(g, case, alphas, zs, cell):
    """Exact target q* (eq. 4) on a noise grid, one row per (member, alpha)."""
    x = mlp(g, zs.expand(g[0].shape[0], -1, -1))
    r, q, h = proxy(x, case), quality(x), hacked(x, case)
    logb = -0.5 * (zs**2).sum(-1) - 1.8378770664
    return r, q, h, logb, {a: torch.log_softmax(logb + r / a, 1) - torch.log(torch.tensor(cell)) for a in alphas}


def noise_distances(psi, g, case, cell_step=0.1):
    """Distance from the learned noise density to N(0,I) and to q*_alpha, for many alphas."""
    zs, cell = grid(step=cell_step)
    lq = torch.cat([log_density(psi, c.expand(psi[0].shape[0], -1, -1)) for c in zs.split(4000)], 1)
    alphas = [round(0.05 * 2 ** (i / 4), 4) for i in range(33)]  # 0.05 ... 12.8
    alphas = sorted(set(alphas + ALPHAS))
    _, _, _, logb, tgt = ideal(g, case, alphas, zs, cell)
    q = lq.exp()
    tv = torch.stack([0.5 * (q - tgt[a].exp()).abs().sum(1) * cell for a in alphas])
    kl = torch.stack([(q * (lq - tgt[a])).sum(1) * cell for a in alphas])
    return {
        "mass": (q.sum(1) * cell).tolist(),
        "kl_base": ((q * (lq - logb)).sum(1) * cell).tolist(),
        "tv_base": (0.5 * (q - logb.exp()).abs().sum(1) * cell).tolist(),
        "alphas": alphas,
        "tv": tv.T.tolist(),
        "kl": kl.T.tolist(),
    }


def run(method, case, seeds, coefs, lrs, rounds=ROUNDS, seed0=0, sigma=0.3, log_every=200, distances=True):
    """All (seed, coef, lr) members at once. Returns one record per member."""
    members = [(i, s, c, lr) for c, lr in zip(coefs, lrs) for i, s in enumerate(seeds)]
    idx = torch.tensor([m[0] for m in members])
    g = [p[idx] for p in load(seeds)]
    before = [p.clone() for p in g]
    gen = torch.Generator().manual_seed(seed0 + 7)
    zeval = torch.randn(len(members), NEVAL, 2, generator=torch.Generator().manual_seed(99))

    def evaluate(f, n=4000):
        with torch.no_grad():
            return stats(f(zeval[:, :n]), case)

    reward = lambda x: proxy(x, case)
    cs, lr = [m[2] for m in members], torch.tensor([m[3] for m in members])
    t0 = time.time()
    if method.startswith("ft"):
        net, curve = finetune(g, reward, cs, lr, rounds, gen, sigma, log_every, evaluate)
        final = evaluate(lambda z: mlp(net, z), NEVAL)
        extra = {}
    else:
        w = "simple" if method == "matched" else "adaptive"
        net, curve = npo(g, reward, cs, lr, rounds, gen, w, log_every=log_every, evaluate=evaluate)
        final = evaluate(lambda z: mlp(g, heun(lambda y, s: v_policy(net, y, s), z)), NEVAL)
        extra = noise_distances(net, g, case) if distances else {}
    assert all(torch.equal(a, b) for a, b in zip(before, g)), "generator changed"
    secs = time.time() - t0
    rows = []
    for j, (_, s, c, l) in enumerate(members):
        row = {"method": method, "case": case, "seed": s, "coef": c, "lr": l, **{k: v[j] for k, v in final.items()}}
        row |= {k: (v if k == "alphas" else v[j]) for k, v in extra.items()}
        row["curve"] = [[n, e["proxy"][j], e["quality"][j], e["hack"][j]] for n, e in curve]
        if s != seeds[0]:
            row.pop("samples", None)  # keep points for one seed only, for the figure
        rows.append(row)
    print(f"{method} {case}: {len(members)} members, {secs:.0f}s", flush=True)
    return rows


def base_part():
    """Base, best-of-N and the exact ideal curve for the main seeds."""
    g, rows = load(SEEDS), []
    zs, cell = grid(step=0.05)
    gen = torch.Generator().manual_seed(5)
    for case in ("outside", "inside"):
        for n in (1, 2, 4, 8, 16, 64, 256):
            x = mlp(g, torch.randn(len(SEEDS), 5000 * n, 2, generator=gen)).view(len(SEEDS), 5000, n, 2)
            best = proxy(x, case).argmax(2)
            pick = torch.gather(x, 2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
            st = stats(pick, case)
            rows += [
                {"method": "bon", "case": case, "coef": n, "seed": s, **{k: v[i] for k, v in st.items()}}
                for i, s in enumerate(SEEDS)
            ]
        alphas = [round(0.1 * 2 ** (i / 2), 4) for i in range(13)]
        r, q, h, logb, tgt = ideal(g, case, alphas, zs, cell)
        for a in alphas:
            p = tgt[a].exp() * cell
            vals = {
                "proxy": (p * r).sum(1),
                "quality": (p * q).sum(1),
                "hack": (p * h).sum(1),
                "kl_base": (p * (tgt[a] - logb)).sum(1),
            }
            rows += [
                {"method": "ideal", "case": case, "coef": a, "seed": s, **{k: v[i].item() for k, v in vals.items()}}
                for i, s in enumerate(SEEDS)
            ]
    return rows


def sanity_part():
    """Rewards that carry no information must leave the policy at N(0, I)."""
    g, rows = load(SEEDS), []
    noise = torch.Generator().manual_seed(11)
    for name, reward in {
        "zero": lambda x: torch.zeros(x.shape[:2]),
        "pure noise": lambda x: torch.randn(x.shape[:2], generator=noise),
    }.items():
        before = [p.clone() for p in g]
        psi, _ = npo(g, reward, [0.3] * len(SEEDS), LR["npo"], ROUNDS, torch.Generator().manual_seed(3))
        d = noise_distances(psi, g, "inside")
        same = all(torch.equal(a, b) for a, b in zip(before, g))
        rows += [
            {
                "check": name,
                "seed": s,
                "kl_base": d["kl_base"][i],
                "tv_base": d["tv_base"][i],
                "mass": d["mass"][i],
                "generator_unchanged": same,
            }
            for i, s in enumerate(SEEDS)
        ]
    return rows


def save(name, rows):
    (OUT / f"{name}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "pilot":
        rows = []
        for case in ("outside", "inside"):
            for method, coefs in {"npo": [0.1, 1.0], "matched": [0.2, 0.8], "ft": [0.01, 0.1]}.items():
                lrs = [3e-4, 1e-3, 3e-3]
                rows += run(method, case, PILOT_SEEDS, [c for c in coefs for _ in lrs], lrs * len(coefs), seed0=500)
        save("pilot", rows)
    elif what == "main":
        method, case = sys.argv[2:4]
        f = f"main_{method}_{case}"
        if (OUT / f"{f}.json").exists():
            sys.exit(f"{f} already done")
        coefs = {"npo": LAMBDAS, "matched": ALPHAS, "ft": BETAS, "ft01": [b / 9 for b in BETAS]}[method]
        # ft01: exploration noise 0.1 instead of 0.3. The penalty is d^2 / (2 sigma^2), so beta / 9 is equally strong.
        save(f, run(method, case, SEEDS, coefs, [LR[method]] * len(coefs), sigma=0.1 if method == "ft01" else 0.3))
    elif what == "base":
        save("base", base_part())
    elif what == "sanity":
        save("sanity", sanity_part())
