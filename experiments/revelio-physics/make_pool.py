"""The fresh-seed pool: concept values of make_pair(seed, vtype) for seeds 1000 .. 1000 + N - 1 of every type, no
rendering (laptop, a few minutes on 8 cores).

    python make_pool.py [N]      -> results/pool.jsonl (one line per valid seed), results/pool_summary.json

Ep 6 used seeds 0-119 of every type; they never enter the pool, so the Ep 6 probe is scored out of sample.
"""

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concepts as C

RES = HERE / "results"


def work(job):
    seed, vt = job
    return C.layout_labels(seed, vt)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    jobs = [(s, vt) for vt in C.sn.TYPES for s in range(C.FRESH_START, C.FRESH_START + n)]
    with Pool(8) as p:
        rows = p.map(work, jobs, chunksize=200)
    failed = sum(r is None for r in rows)
    rows = [r for r in rows if r is not None]
    assert not any(r["seed"] in C.EP6_SEEDS for r in rows)
    RES.mkdir(exist_ok=True)
    (RES / "pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    thr = C.thresholds(rows)
    counts = Counter(C.cell_id(C.cell_of(r, thr)) for r in rows)
    cells = [C.cell_id(c) for c in C.all_cells()]
    per = sorted(counts.get(c, 0) for c in cells)
    summary = {
        "seeds_per_type": n,
        "layout_failed": failed,
        "valid": len(rows),
        "thresholds": thr,
        "cells": len(cells),
        "cells_with_at_least": {k: sum(x >= k for x in per) for k in (1, 5, 10, 20, 40)},
        "min_cell": per[0],
        "median_cell": per[len(per) // 2],
        "rarest": sorted(cells, key=lambda c: counts.get(c, 0))[:10],
    }
    (RES / "pool_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
