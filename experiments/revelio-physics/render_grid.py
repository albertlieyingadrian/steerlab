"""Render pairs for concept cells with Ep 6's make_pair (laptop, 8 processes).

    python render_grid.py pool [n_per_cell]    6 pairs in each of the 576 cells -> data/clips/, results/grid_manifest.jsonl,
                                               data/items/pool.jsonl
    python render_grid.py rep <sets.json>      20 fresh pairs per set (uniform over the set's matching cells), seeds not
                                               used before -> data/clips/, results/rep_manifest.jsonl, data/items/rep.jsonl

Rejection sampling: seeds of a cell are tried in increasing order; a seed is accepted only if make_pair succeeded on its
first layout attempt (so the rendered pair is the one the concept values were read from) and the rendered labels agree
with the pool's (v, number of distractors, camera height). Every used or rejected seed is logged, so replication never
reuses one.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import concepts as C
from items import pair_items, write

RES = HERE / "results"
CLIPS = HERE / "data" / "clips"
USED = RES / "seeds_used.jsonl"


def render(job):
    pid, vtype, seed, want = job
    p = C.sn.make_pair(seed, vtype)
    lab = p.labels
    ok = (
        lab["attempt"] == 0
        and lab["v"] == want["v"]
        and lab["n_distractors"] == want["n_distractors"]
        and abs(lab["camera"]["pos"][2] - want["cam_z"]) < 1e-9
    )
    if not ok:
        return {"pid": pid, "ok": False, "attempt": lab["attempt"]}
    np.savez_compressed(CLIPS / f"{pid}.npz", possible=p.possible, impossible=p.impossible)
    diff = (p.possible != p.impossible).any(-1)  # 16 x H x W
    v = lab["v"]
    return {
        "pid": pid,
        "ok": True,
        "changed_px": int(diff.sum()),
        "diff_v": float(np.abs(p.possible[v].astype(int) - p.impossible[v].astype(int)).mean()),
    }


def used_seeds() -> set:
    if not USED.exists():
        return set()
    return {(d["vtype"], d["seed"]) for d in map(json.loads, USED.read_text().splitlines())}


def fill(requests: list[tuple[str, tuple]], tag: str, by_cell: dict, used: set) -> list[dict]:
    """requests: (request_id, cell) — one accepted pair per request. Returns manifest rows."""
    cursor = {c: 0 for c in by_cell}
    pending = list(requests)
    out = []
    CLIPS.mkdir(parents=True, exist_ok=True)
    with Pool(8) as pool:
        while pending:
            jobs, meta = [], []
            for rid, cell in pending:
                seeds = by_cell[cell]
                while cursor[cell] < len(seeds) and (seeds[cursor[cell]]["vtype"], seeds[cursor[cell]]["seed"]) in used:
                    cursor[cell] += 1
                if cursor[cell] >= len(seeds):
                    raise RuntimeError(f"cell {cell} ran out of seeds")
                r = seeds[cursor[cell]]
                used.add((r["vtype"], r["seed"]))
                cursor[cell] += 1
                jobs.append((f"{tag}_{r['vtype']}_{r['seed']}", r["vtype"], r["seed"], r))
                meta.append((rid, cell, r))
            res = pool.map(render, jobs, chunksize=4)
            retry = []
            with USED.open("a") as f:
                for (rid, cell, r), x in zip(meta, res, strict=True):
                    f.write(json.dumps({"vtype": r["vtype"], "seed": r["seed"], "tag": tag, "ok": x["ok"]}) + "\n")
                    if x["ok"]:
                        out.append({"pid": x["pid"], "request": rid, "cell": C.cell_id(cell), **r, **x})
                    else:
                        retry.append((rid, cell))
            print(tag, "accepted", len(out), "retry", len(retry), flush=True)
            pending = retry
    return out


def main() -> None:
    cmd = sys.argv[1]
    pool, thr = C.load_pool(RES / "pool.jsonl")
    by_cell: dict = {}
    for r in sorted(pool, key=lambda r: (r["vtype"], r["seed"])):
        by_cell.setdefault(C.cell_of(r, thr), []).append(r)
    used = used_seeds()
    if cmd == "pool":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        reqs = [(f"{C.cell_id(c)}#{k}", c) for c in C.all_cells() for k in range(n)]
        rows = fill(reqs, "g", by_cell, used)
        (RES / "grid_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        write("pool", [i for r in rows for i in pair_items(r["pid"], f"clips/{r['pid']}.npz", "FC1")])
    elif cmd == "rep":
        sets = json.loads(Path(sys.argv[2]).read_text())
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
        rng = np.random.default_rng(12345)
        cells = C.all_cells()
        reqs = []
        for s in sets:
            match = [c for c in cells if all(c[C.AXIS_NAMES.index(a)] == v for a, v in s["concepts"].items())]
            for k in range(n):
                reqs.append((f"{s['key']}#{k}", match[int(rng.integers(len(match)))]))
        rows = fill(reqs, "r", by_cell, used)
        (RES / "rep_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        write("rep", [i for r in rows for i in pair_items(r["pid"], f"clips/{r['pid']}.npz", "FC1")])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
