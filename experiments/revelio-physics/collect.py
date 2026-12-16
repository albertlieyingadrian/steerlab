"""Turn pulled Modal outputs into one row per pair (laptop).

    python collect.py pilot     data/out/pilot_FC1/ + Ep 6 manifest     -> results/pilot_answers.jsonl
    python collect.py pool      data/out/pool/ + results/grid_manifest   -> results/pool_answers.jsonl
    python collect.py rep       data/out/rep/ + results/rep_manifest     -> results/rep_answers.jsonl

Per pair: pA = P(correct) with the impossible clip as Video 1, pB = with it as Video 2 (each normalised over "1"/"2"),
p_correct = their mean, error = p_correct <= 0.5,
strict_error = wrong in at least one order (amendment A1); the two clips' scores under Ep 6's probe and the shuffled-label probe,
and whether the impossible clip outscored the possible one (probe_rank, shuf_rank). The pilot rows also carry the
identical-clip control's P("1").
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from probe import apply, load_probe

RES = HERE / "results"
OUT = HERE / "data" / "out"
EP6 = HERE.parent / "vlm-impossible-physics"


def p_one(d: dict) -> float:
    a, b = np.exp(d["lp1"]), np.exp(d["lp2"])
    return float(a / (a + b))


def load_out(tag: str) -> tuple[dict, dict]:
    scores, feats = {}, {}
    for p in sorted((OUT / tag).glob("scores_*.jsonl")):
        for line in p.read_text().splitlines():
            d = json.loads(line)
            scores[d["id"]] = d
    for p in sorted((OUT / tag).glob("feats_*.npz")):
        z = np.load(p)
        feats.update(zip([str(i) for i in z["ids"]], z["x"].astype(np.float32), strict=True))
    return scores, feats


def rows_for(rows: list[dict], key: str, tag: str, prompt: str = "FC1") -> list[dict]:
    scores, feats = load_out(tag)
    w = load_probe()
    out = []
    for r in rows:
        pid = r[key]
        a, b = scores[f"{pid}|A|{prompt}"], scores[f"{pid}|B|{prompt}"]
        pa, pb = p_one(a), 1 - p_one(b)
        X = np.stack([feats[f"{pid}|possible"], feats[f"{pid}|impossible"]])
        s, ssh = apply(w, X), apply(w, X, "shuf_")
        row = {
            **r,
            "pA": pa,
            "pB": pb,
            "p_correct": (pa + pb) / 2,
            "error": int((pa + pb) / 2 <= 0.5),
            "strict_error": int(not (pa > 0.5 and pb > 0.5)),
            "mass_min": min(a["mass"], b["mass"]),
            "probe_possible": float(s[0]),
            "probe_impossible": float(s[1]),
            "probe_rank": int(s[1] > s[0]),
            "shuf_rank": int(ssh[1] > ssh[0]),
        }
        same = scores.get(f"{pid}|same|{prompt}")
        if same:
            row["same_p1"] = p_one(same)
        out.append(row)
    return out


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "pilot":
        man = [json.loads(x) for x in (EP6 / "results" / "manifest.jsonl").read_text().splitlines()]
        rows = [
            {"pid": r["base"], "vtype": r["vtype"], "seed": r["seed"], "v": r["v"]} for r in man if r["split"] == "test"
        ]
        out = rows_for(rows, "pid", "pilot_FC1")
    else:
        man = [
            json.loads(x)
            for x in (RES / f"{'grid' if cmd == 'pool' else 'rep'}_manifest.jsonl").read_text().splitlines()
        ]
        out = rows_for(man, "pid", cmd)
    (RES / f"{cmd}_answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    err = np.mean([r["error"] for r in out])
    print(
        cmd,
        len(out),
        "pairs; pair accuracy",
        round(1 - err, 3),
        "; probe ranking",
        round(np.mean([r["probe_rank"] for r in out]), 3),
    )


if __name__ == "__main__":
    main()
