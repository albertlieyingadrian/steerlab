"""The failure-mode search, run offline against the scored pool (laptop, a minute).

    python search.py run       -> results/search_runs.jsonl, results/search_summary.json, results/rep_sets.json,
                                  results/search_summary_strict.json (amendment A1)

A *set* is a conjunction of 1-4 concept values, at most one per axis, e.g. {vtype=gravity, speed=slow}; it is stored as
a sorted tuple of (axis index, value index). Evaluating a set draws M = 6 pool pairs: each draw picks a uniformly random
cell that matches the set, then a pair of that cell not yet drawn for this set; its score is the share of those pairs
the model got wrong (pair error, order-averaged forced choice). Methods share the budget B = 60 sets (360 pairs):

    beam    REVELIO's diversity-aware beam search: all 19 singletons, then per level each of the k = 5 frontier sets
            gets 3 random one-concept extensions (the budget cannot cover every extension), frontier chosen greedily by
            Q = score - 0.5 * max Jaccard to the sets already chosen at that level; depth at most 4.
    gpts    Gaussian-process Thompson sampling, linear kernel + white noise on the 19-dim multi-hot encoding (Bayesian
            linear regression); 10 random sets, then each step one posterior draw over the unevaluated sets of a
            uniformly drawn depth 1-4, evaluating its argmax.
    random  uniformly random depth 1-4, then a uniformly random set of that depth.
    hybrid  (exploratory) REVELIO's own order: beam for 30 sets, then GP-TS warm-started from them for 30.

Each method runs R = 100 times (numpy seeds 0-99); run 0 is its primary run.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concepts as C

RES = HERE / "results"
M, B, R, K_BEAM, LAMBDA, CHILDREN, D_MAX, N_INIT = 6, 60, 100, 5, 0.5, 3, 4, 10
TAU = 4 / 6  # a set is a failure mode in search when it fails on >= 4 of its 6 draws
LEVELS = [len(v) for v in C.AXES.values()]
OFFSET = np.cumsum([0, *LEVELS[:-1]])
N_CONCEPTS = sum(LEVELS)  # 19


def all_sets(d_max: int = D_MAX) -> list[tuple]:
    out = []
    for d in range(1, d_max + 1):
        for axes in itertools.combinations(range(len(LEVELS)), d):
            for vals in itertools.product(*[range(LEVELS[a]) for a in axes]):
                out.append(tuple(zip(axes, vals, strict=True)))
    return out


def encode(s: tuple) -> np.ndarray:
    x = np.zeros(N_CONCEPTS)
    for a, v in s:
        x[OFFSET[a] + v] = 1.0
    return x


def describe(s: tuple) -> dict:
    return {C.AXIS_NAMES[a]: C.AXES[C.AXIS_NAMES[a]][v] for a, v in s}


def jaccard(s: tuple, t: tuple) -> float:
    a, b = set(s), set(t)
    return len(a & b) / len(a | b)


class Pool:
    """Pair errors of the scored pool, by cell (cells as tuples of value indices)."""

    def __init__(self, rows: list[dict], key: str = "error"):
        self.by_cell: dict = {}
        for r in rows:
            cell = tuple(C.AXES[n].index(v) for n, v in zip(C.AXIS_NAMES, r["cell"].split("|"), strict=True))
            self.by_cell.setdefault(cell, []).append(int(r[key]))
        self.cells = list(self.by_cell)
        self.cell_err = {c: float(np.mean(e)) for c, e in self.by_cell.items()}
        self._match: dict = {}

    def matching(self, s: tuple) -> list[tuple]:
        if s not in self._match:
            self._match[s] = [c for c in self.cells if all(c[a] == v for a, v in s)]
        return self._match[s]

    def draw(self, s: tuple, rng) -> float:
        cells = self.matching(s)
        taken: dict = {}
        errs = []
        while len(errs) < M:
            c = cells[int(rng.integers(len(cells)))]
            free = [i for i in range(len(self.by_cell[c])) if i not in taken.get(c, set())]
            if not free:
                continue
            i = free[int(rng.integers(len(free)))]
            taken.setdefault(c, set()).add(i)
            errs.append(self.by_cell[c][i])
        return float(np.mean(errs))

    def rate(self, s: tuple) -> float:
        """Pool rate: mean over matching cells of each cell's error rate (cells weighted equally)."""
        return float(np.mean([self.cell_err[c] for c in self.matching(s)]))


class Run:
    def __init__(self, pool: Pool, rng, budget: int = B):
        self.pool, self.rng, self.budget = pool, rng, budget
        self.evals: list[tuple[tuple, float]] = []
        self.seen: set = set()

    @property
    def left(self) -> int:
        return self.budget - len(self.evals)

    def ev(self, s: tuple) -> float | None:
        if self.left <= 0 or s in self.seen:
            return None
        f = self.pool.draw(s, self.rng)
        self.evals.append((s, f))
        self.seen.add(s)
        return f


def by_depth(sets: list[tuple]) -> dict:
    out: dict = {}
    for s in sets:
        out.setdefault(len(s), []).append(s)
    return out


SETS = all_sets()
SETS_BY_DEPTH = by_depth(SETS)


def random_search(run: Run, n: int | None = None) -> None:
    target = run.budget if n is None else len(run.evals) + n
    while len(run.evals) < target and run.left > 0:
        d = int(run.rng.integers(1, D_MAX + 1))
        cands = SETS_BY_DEPTH[d]
        run.ev(cands[int(run.rng.integers(len(cands)))])


def select_frontier(scored: list[tuple[tuple, float]], rng) -> list[tuple]:
    pool = list(scored)
    rng.shuffle(pool)  # random tie-breaking
    chosen: list[tuple] = []
    while pool and len(chosen) < K_BEAM:
        q = [f - LAMBDA * (max(jaccard(s, t) for t in chosen) if chosen else 0.0) for s, f in pool]
        k = int(np.argmax(q))
        chosen.append(pool.pop(k)[0])
    return chosen


def beam_search(run: Run, n: int | None = None) -> None:
    stop = run.budget if n is None else len(run.evals) + n
    singles = list(SETS_BY_DEPTH[1])
    run.rng.shuffle(singles)
    level = []
    for s in singles:
        if len(run.evals) >= stop:
            return
        f = run.ev(s)
        if f is not None:
            level.append((s, f))
    for _depth in range(2, D_MAX + 1):
        frontier = select_frontier(level, run.rng)
        level = []
        for parent in frontier:
            used_axes = {a for a, _ in parent}
            ext = [(a, v) for a in range(len(LEVELS)) if a not in used_axes for v in range(LEVELS[a])]
            order = run.rng.permutation(len(ext))
            added = 0
            for k in order:
                if added >= CHILDREN or len(run.evals) >= stop:
                    break
                child = tuple(sorted((*parent, ext[k])))
                f = run.ev(child)
                if f is not None:
                    level.append((child, f))
                    added += 1
        if not level:
            break
    if len(run.evals) < stop:  # beam exhausted before the budget: spend the rest at random (never hit at B = 60)
        random_search(run, stop - len(run.evals))


def gpts(run: Run, n_init: int = N_INIT) -> None:
    if len(run.evals) < n_init:
        random_search(run, n_init - len(run.evals))
    sw2 = 0.05  # prior variance of each concept's weight (error rates live in [0, 1])
    X_all = {d: np.stack([encode(s) for s in SETS_BY_DEPTH[d]]) for d in SETS_BY_DEPTH}
    while run.left > 0:
        X = np.stack([encode(s) for s, _ in run.evals])
        y = np.array([f for _, f in run.evals])
        mu0 = y.mean()
        sn2 = max(mu0 * (1 - mu0), 0.05) / M  # binomial noise of a 6-draw rate
        A = X.T @ X / sn2 + np.eye(N_CONCEPTS) / sw2
        cov = np.linalg.inv(A)
        mean = cov @ X.T @ (y - mu0) / sn2
        w = run.rng.multivariate_normal(mean, (cov + cov.T) / 2)
        d = int(run.rng.integers(1, D_MAX + 1))
        scores = X_all[d] @ w
        for k in np.argsort(-scores):
            s = SETS_BY_DEPTH[d][k]
            if s not in run.seen:
                run.ev(s)
                break


def hybrid(run: Run) -> None:
    beam_search(run, run.budget // 2)
    gpts(run, n_init=0)


METHODS = {"beam": beam_search, "gpts": gpts, "random": random_search, "hybrid": hybrid}
REGISTERED = ("beam", "gpts", "random")


def top_k(evals: list[tuple[tuple, float]], k: int = 5) -> list[tuple[tuple, float]]:
    order = sorted(range(len(evals)), key=lambda i: (-evals[i][1], i))
    return [evals[i] for i in order[:k]]


def run_all(pool: Pool, r: int = R) -> list[dict]:
    out = []
    for m, fn in METHODS.items():
        for seed in range(r):
            run = Run(pool, np.random.default_rng([seed, list(METHODS).index(m)]))
            fn(run)
            assert len(run.evals) == B, (m, len(run.evals))
            out.append({"method": m, "run": seed, "evals": [[list(map(list, s)), f] for s, f in run.evals]})
    return out


def load_pool_answers(key: str = "error") -> Pool:
    return Pool([json.loads(x) for x in (RES / "pool_answers.jsonl").read_text().splitlines()], key)


def summarise(pool: Pool, runs: list[dict]) -> dict:
    base = float(np.mean([e for errs in pool.by_cell.values() for e in errs]))
    rates = {s: pool.rate(s) for s in SETS}
    ranked = sorted(SETS, key=lambda s: -rates[s])
    summ: dict = {
        "n_sets": len(SETS),
        "base_error": base,
        "tau": TAU,
        "budget_sets": B,
        "pairs_per_set": M,
        "repeats": R,
    }
    summ["pool_rate_quantiles"] = {q: float(np.quantile(list(rates.values()), q)) for q in (0.5, 0.9, 0.99, 1.0)}
    summ["true_top"] = [{"set": describe(s), "pool_rate": rates[s]} for s in ranked[:10]]
    summ["n_sets_pool_rate_ge_tau"] = int(sum(v >= TAU for v in rates.values()))
    per = {}
    for m in METHODS:
        rs = [x for x in runs if x["method"] == m]
        top5_pool, top5_search, n_fm, n_fm_true, mfr, div = [], [], [], [], [], []
        for x in rs:
            ev = [(tuple(map(tuple, s)), f) for s, f in x["evals"]]
            top = top_k(ev)
            top5_pool.append(np.mean([rates[s] for s, _ in top]))
            top5_search.append(np.mean([f for _, f in top]))
            fm = [s for s, f in ev if f >= TAU]
            n_fm.append(len(fm))
            n_fm_true.append(sum(rates[s] >= TAU for s in fm))
            mfr.append(np.mean([f for _, f in ev]))
            div.append(
                np.mean([1 - jaccard(a, b) for a, b in itertools.combinations(fm, 2)]) if len(fm) > 1 else np.nan
            )
        per[m] = {
            "top5_pool_rate_mean": float(np.mean(top5_pool)),
            "top5_pool_rate_runs": [float(v) for v in top5_pool],
            "top5_search_score_mean": float(np.mean(top5_search)),
            "failure_modes_found_mean": float(np.mean(n_fm)),
            "failure_modes_confirmed_by_pool_mean": float(np.mean(n_fm_true)),
            "mean_failure_rate_of_evaluated": float(np.mean(mfr)),
            "diversity_mean": float(np.nanmean(div)) if not np.all(np.isnan(div)) else None,
        }
    for m in METHODS:
        if m == "random":
            continue
        d = np.array(per[m]["top5_pool_rate_runs"]) - np.array(per["random"]["top5_pool_rate_runs"])
        rng = np.random.default_rng(0)
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        per[m]["vs_random_top5_pool_rate_diff"] = float(d.mean())
        per[m]["vs_random_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        a, b = np.array(per[m]["top5_pool_rate_runs"]), np.array(per["random"]["top5_pool_rate_runs"])
        per[m]["vs_random_prob_superiority"] = float(
            (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        )
    summ["methods"] = per
    return summ


def rep_sets(pool: Pool, runs: list[dict]) -> list[dict]:
    """Sets to re-render: top 5 of each method's primary run, top 5 by pool rate, 5 random sets (drift control)."""
    rates = {s: pool.rate(s) for s in SETS}
    chosen: dict = {}

    def add(s, source):
        key = "+".join(f"{k}={v}" for k, v in describe(s).items())
        chosen.setdefault(key, {"key": key, "concepts": describe(s), "set": list(map(list, s)), "sources": []})[
            "sources"
        ].append(source)

    for m in METHODS:
        x = next(r for r in runs if r["method"] == m and r["run"] == 0)
        ev = [(tuple(map(tuple, s)), f) for s, f in x["evals"]]
        for rank, (s, f) in enumerate(top_k(ev)):
            add(s, {"arm": m, "rank": rank, "search_score": f})
    for rank, s in enumerate(sorted(SETS, key=lambda s: -rates[s])[:5]):
        add(s, {"arm": "exhaustive", "rank": rank, "search_score": rates[s]})
    rng = np.random.default_rng(777)
    for rank in range(5):
        d = int(rng.integers(1, D_MAX + 1))
        s = SETS_BY_DEPTH[d][int(rng.integers(len(SETS_BY_DEPTH[d])))]
        add(s, {"arm": "random_control", "rank": rank, "search_score": None})
    out = list(chosen.values())
    for o in out:
        o["pool_rate"] = rates[tuple(map(tuple, o["set"]))]
    return out


def main() -> None:
    pool = load_pool_answers()
    runs = run_all(pool)
    (RES / "search_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    summ = summarise(pool, runs)
    (RES / "search_summary.json").write_text(json.dumps(summ, indent=1))
    reps = rep_sets(pool, runs)
    (RES / "rep_sets.json").write_text(json.dumps(reps, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k != "methods"}, indent=1))
    for m, d in summ["methods"].items():
        print(m, {k: v for k, v in d.items() if not k.endswith("_runs")})
    print("replication sets:", len(reps))
    # amendment A1: the same search under the strict pair error (exploratory; replication sets stay the primary ones)
    spool = load_pool_answers("strict_error")
    sruns = run_all(spool)
    ssumm = summarise(spool, sruns)
    (RES / "search_summary_strict.json").write_text(json.dumps(ssumm, indent=1))
    for m, d in ssumm["methods"].items():
        print("strict", m, round(d["top5_pool_rate_mean"], 3), d.get("vs_random_top5_pool_rate_diff"))


if __name__ == "__main__":
    main()
