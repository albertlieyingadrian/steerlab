"""Aggregate scored rows, judge labels and probe dumps into the note's tables.

Usage: .venv/bin/python experiments/swm-nyc/analyze.py
Reads out/scores_*.json, out/judge_*.json, out/attn/<run>/attn_probe.jsonl, out/acts/<run>.pt;
writes results/tables.json (every number the note quotes).
"""

from __future__ import annotations

import json
import math
import pathlib
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
RES = HERE / "results"
PRIMARY = ["r2", "r3", "r4", "r5", "r6", "r7"]
WATER = ["none", "wet_or_puddles", "ankle_<15cm", "shin_to_knee_~30cm", "waist_~1m", "deeper_>1.5m"]


def load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else []


def batches(kind):
    """Rows from the batch files (batch1, batch2, ...), de-duplicated by (name, frame/key)."""
    rows, seen = [], set()
    for f in sorted(OUT.glob(f"{kind}_batch*.json")):
        for r in json.loads(f.read_text()):
            k = (r.get("name") or r.get("run"), r.get("frame"), r.get("key"))
            if k not in seen:
                seen.add(k)
                rows.append(r)
    return rows


def by(rows, *keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r.get(k) for k in keys)].append(r)
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def spearman(a, b):
    from scipy.stats import spearmanr

    r = spearmanr(a, b)
    return round(float(r.correlation), 3), round(float(r.pvalue), 3)


def chunk_of(j):
    return 0 if j < 77 else 1 + (j - 77) // 72


# ----------------------------------------------------------------------------- Level 0
def level0(T):
    rows = [r for r in load("scores_level0.json") if r["route"] != "seoul"]  # first Seoul split discarded
    rows += [r for r in batches("scores") if r["name"].startswith(("sparse/", "level0/seoul_"))]
    if not rows:
        return
    t = {}
    for (route, cond), rs in sorted(by(rows, "route", "cond").items()):
        d = np.array([r["dino"] for r in rs])
        cp = np.array([r["dino_copy"] for r in rs])
        known = [r["dino_wrong"] for r in rs if r["dino_wrong"] is not None]
        wr = np.array([r["dino_wrong"] if r["dino_wrong"] is not None else np.mean(known) for r in rs])
        g = (d - wr) / np.maximum(cp - wr, 1e-6)
        x = np.array([r["frac"] for r in rs])
        t[f"{route}/{cond}"] = {
            "n": len(rs),
            "dino": round(float(d.mean()), 3),
            "dino_copy": round(float(cp.mean()), 3),
            "dino_wrong": round(float(wr.mean()), 3),
            "floor_n": len(known),
            "G": round(float((d.mean() - wr.mean()) / max(cp.mean() - wr.mean(), 1e-6)), 3),
            "G_frame_median": round(float(np.median(g)), 3),
            "lpips": round(float(np.mean([r["lpips"] for r in rs])), 3),
            "lpips_copy": round(float(np.mean([r["lpips_copy"] for r in rs])), 3),
            "slope_dino_per_route": round(float(np.polyfit(x, d, 1)[0]), 3),
            "dino_first_half": round(float(d[x < 0.5].mean()), 3),
            "dino_second_half": round(float(d[x >= 0.5].mean()), 3),
            "G_first_half": round(float((d[x < 0.5].mean() - wr.mean()) / max(cp.mean() - wr.mean(), 1e-6)), 3),
            "G_second_half": round(float((d[x >= 0.5].mean() - wr.mean()) / max(cp.mean() - wr.mean(), 1e-6)), 3),
        }
    T["level0"] = t
    for c in ("A", "B", "C", "A_s7", "B_s7", "A_sparse"):
        ks = [f"{r}/{c}" for r in PRIMARY if f"{r}/{c}" in t]
        if ks:
            T[f"nyc_{c}"] = {
                "G": round(float(np.mean([t[k]["G"] for k in ks])), 3),
                "G_ci": boot_ci([t[k]["G"] for k in ks]),
                "dino": round(float(np.mean([t[k]["dino"] for k in ks])), 3),
                "lpips": round(float(np.mean([t[k]["lpips"] for k in ks])), 3),
                "slope": round(float(np.mean([t[k]["slope_dino_per_route"] for k in ks])), 3),
                "G_first_half": round(float(np.mean([t[k]["G_first_half"] for k in ks])), 3),
                "G_second_half": round(float(np.mean([t[k]["G_second_half"] for k in ks])), 3),
                "n_routes": len(ks),
            }
    T["nyc_copy_dino"] = round(float(np.mean([t[f"{r}/A"]["dino_copy"] for r in PRIMARY if f"{r}/A" in t])), 3)
    T["nyc_wrong_dino"] = round(float(np.mean([t[f"{r}/A"]["dino_wrong"] for r in PRIMARY if f"{r}/A" in t])), 3)
    pr = [r for r in PRIMARY if f"{r}/B" in t and f"{r}/A" in t]
    T["P1"] = {
        "A_beats_B": sum(t[f"{r}/A"]["dino"] > t[f"{r}/B"]["dino"] for r in pr),
        "of": len(pr),
        "A_beats_B_seed7": sum(t[f"{r}/A_s7"]["dino"] > t[f"{r}/B_s7"]["dino"] for r in pr if f"{r}/B_s7" in t),
    }
    T["P2"] = {
        "slope_A": T["nyc_A"]["slope"],
        "slope_B": T["nyc_B"]["slope"],
        "B_steeper_routes": sum(t[f"{r}/B"]["slope_dino_per_route"] < t[f"{r}/A"]["slope_dino_per_route"] for r in pr),
    }
    if "seoul_path/A" in t:
        T["P3"] = {
            "seoul_G": t["seoul_path/A"]["G"],
            "nyc_G": T["nyc_A"]["G"],
            "gap": round(t["seoul_path/A"]["G"] - T["nyc_A"]["G"], 3),
        }
    pc = [r for r in PRIMARY if f"{r}/C" in t and f"{r}/A" in t]
    T["P4"] = {
        "A_minus_C_dino": round(float(np.mean([t[f"{r}/A"]["dino"] - t[f"{r}/C"]["dino"] for r in pc])), 3),
        "A_minus_C_second_half": round(
            float(np.mean([t[f"{r}/A"]["dino_second_half"] - t[f"{r}/C"]["dino_second_half"] for r in pc])), 3
        ),
        "per_route": {r: round(t[f"{r}/A"]["dino"] - t[f"{r}/C"]["dino"], 3) for r in pc},
        "n": len(pc),
    }
    T["P5"] = {"nyc_G_A": T["nyc_A"]["G"]}
    # seed noise: |A - A_s7| per route
    sn = [abs(t[f"{r}/A"]["dino"] - t[f"{r}/A_s7"]["dino"]) for r in pr if f"{r}/A_s7" in t]
    T["seed_noise_dino_A"] = round(float(np.mean(sn)), 3) if sn else None
    # per-frame paired A vs B (all primary frames, seed 42)
    pa = {(r["route"], r["frame"]): r["dino"] for r in rows if r["cond"] == "A" and r["route"] in PRIMARY}
    pb = {(r["route"], r["frame"]): r["dino"] for r in rows if r["cond"] == "B" and r["route"] in PRIMARY}
    diff = [pa[k] - pb[k] for k in pa if k in pb]
    T["A_minus_B_frames"] = {
        "mean": round(float(np.mean(diff)), 3),
        "ci": boot_ci(diff),
        "n": len(diff),
        "A_better": int(sum(x > 0 for x in diff)),
    }
    # curve data for the figure: by quarter of route
    curve = {}
    for c in ("A", "B", "C"):
        for q in range(4):
            v = [
                r["dino"]
                for r in rows
                if r["cond"] == c and r["route"] in PRIMARY and q / 4 <= r["frac"] < (q + 1) / 4 + 1e-9
            ]
            curve.setdefault(c, []).append(round(float(np.mean(v)), 3) if v else None)
        curve[f"seoul_{c}"] = [
            round(
                float(
                    np.mean(
                        [
                            r["dino"]
                            for r in rows
                            if r["cond"] == c and r["route"] == "seoul_path" and q / 4 <= r["frac"] < (q + 1) / 4 + 1e-9
                        ]
                        or [np.nan]
                    )
                ),
                3,
            )
            for q in range(4)
        ]
    T["curve_by_quarter"] = curve


# ----------------------------------------------------------------------------- I1
def interp(T):
    base = OUT / "attn"
    if not base.exists():
        return
    sc = load("scores_level0.json")
    dino_chunk = defaultdict(list)
    for r in sc:
        if r["cond"] == "A":
            dino_chunk[(r["route"], chunk_of(r["gen_idx"]))].append(r["dino"])
    per = {}
    layer_prof = defaultdict(lambda: np.zeros(5))
    for f in sorted(base.glob("*/attn_probe.jsonl")):
        route = f.parent.name
        acc = defaultdict(lambda: np.zeros(5))
        for line in f.read_text().splitlines():
            r = json.loads(line)
            w = r["n"]
            acc[r["chunk"]] += np.array([r["hist"] * w, r["gen"] * w, r["la"] * w, r["ref"] * w, w])
            layer_prof[r["layer"]] += np.array([r["hist"] * w, r["gen"] * w, r["la"] * w, r["ref"] * w, w])
        per[route] = {
            c: dict(zip(("hist", "gen", "la", "ref"), (a[:4] / a[4]).round(4).tolist())) for c, a in sorted(acc.items())
        }
    T["I1_per_route_chunk"] = per
    nyc = [r for r in per if r in PRIMARY]
    T["I1_ref_share_by_chunk_nyc"] = [
        round(float(np.mean([per[r][c]["ref"] for r in nyc if c in per[r]])), 4) for c in range(4)
    ]
    T["I1_la_share_by_chunk_nyc"] = [
        round(float(np.mean([per[r][c]["la"] for r in nyc if c in per[r]])), 4) for c in range(4)
    ]
    T["I1_hist_share_by_chunk_nyc"] = [
        round(float(np.mean([per[r][c]["hist"] for r in nyc if c in per[r]])), 4) for c in range(4)
    ]
    if "seoul" in per:
        T["I1_ref_share_by_chunk_seoul"] = [per["seoul"][c]["ref"] for c in range(4) if c in per["seoul"]]
    T["I1_ref_falls_routes"] = sum(per[r][3]["ref"] < per[r][0]["ref"] for r in nyc if 3 in per[r])
    xs, ys = [], []
    for r in nyc:
        for c in range(4):
            if c in per[r] and dino_chunk.get((r, c)):
                xs.append(per[r][c]["ref"])
                ys.append(float(np.mean(dino_chunk[(r, c)])))
    if len(xs) > 3:
        T["I1_ref_share_vs_dino_spearman"] = {"rho_p": spearman(xs, ys), "n": len(xs)}
    T["I1_layer_profile"] = {
        int(l): dict(zip(("hist", "gen", "la", "ref"), (a[:4] / a[4]).round(4).tolist()))
        for l, a in sorted(layer_prof.items())
    }
    # uniform-attention baseline: token shares (main 20 latent frames, LA 1, refs 5)
    T["I1_uniform_share"] = {
        "ref": round(5 / 26, 3),
        "la": round(1 / 26, 3),
        "hist_chunk0": round(1 / 26, 3),
        "hist_later": round(2 / 26, 3),
    }


# ----------------------------------------------------------------------------- flood
def lvl(p):
    if not p or not isinstance(p, dict):
        return None
    w = str(p.get("water", "")).strip()
    return WATER.index(w) if w in WATER else None


def flood(T):
    J = [x for x in batches("judge") if x["task"] == "flood"] + [
        x for x in load("judge_level0.json") if x["task"] == "flood"
    ]
    if not J:
        return
    levels = defaultdict(list)
    for x in J:
        if x["task"] != "flood":
            continue
        run = x["run"]
        v = lvl(x["parsed"])
        if v is not None:
            levels[run].append(v)
    T["judge_parse_rate"] = round(
        sum(lvl(x["parsed"]) is not None for x in J if x["task"] == "flood")
        / max(1, sum(x["task"] == "flood" for x in J)),
        3,
    )
    tab = {}
    for r in PRIMARY:
        row = {}
        for cond, run in (
            ("today", f"level0/{r}/A"),
            ("f30", f"flood/{r}/f30"),
            ("f100", f"flood/{r}/f100"),
            ("fdata", f"flood/{r}/fdata"),
            ("f100_noretr", f"flood/{r}/f100_noretr"),
            ("today_noretr", f"level0/{r}/B"),
            ("f100_nowarp", f"floodx/{r}/f100_nowarp"),
        ):
            v = levels.get(run, [])
            if v:
                k = sum(x >= 2 for x in v)
                row[cond] = {
                    "n": len(v),
                    "flooded": k,
                    "flooded_ci": wilson(k, len(v)),
                    "mean_level": round(float(np.mean(v)), 2),
                    "hist": [int(sum(x == i for x in v)) for i in range(6)],
                }
        tab[r] = row
    T["flood_table"] = tab

    def pooled(cond):
        n = sum(tab[r][cond]["n"] for r in tab if cond in tab[r])
        k = sum(tab[r][cond]["flooded"] for r in tab if cond in tab[r])
        lv = [tab[r][cond]["mean_level"] for r in tab if cond in tab[r]]
        return {
            "flooded": k,
            "n": n,
            "rate": round(k / max(n, 1), 3),
            "ci": wilson(k, n),
            "mean_level": round(float(np.mean(lv)), 2) if lv else None,
        }

    T["flood_pooled"] = {
        c: pooled(c) for c in ("today", "f30", "f100", "fdata", "f100_noretr", "today_noretr", "f100_nowarp")
    }
    T["flood_c_1m_deeper_than_30cm"] = sum(
        tab[r]["f100"]["mean_level"] > tab[r]["f30"]["mean_level"] for r in tab if "f100" in tab[r] and "f30" in tab[r]
    )
    dd = json.loads((HERE / "data/route_flood_depths.json").read_text())
    xs = [dd[r]["fema_prelim_1pct_depth_m_median"] or 0.0 for r in PRIMARY if "fdata" in tab[r]]
    ys = [tab[r]["fdata"]["mean_level"] for r in PRIMARY if "fdata" in tab[r]]
    if len(xs) > 3:
        T["flood_c_data_spearman"] = {"rho_p": spearman(xs, ys), "n": len(xs), "depths": xs, "levels": ys}
    # (a) place fidelity: top-of-frame DINO, flood vs today
    sf = [r for r in batches("scores") if r["name"].startswith(("flood/", "floodx/"))]
    s0 = [r for r in load("scores_level0.json") if r["cond"] == "A" and r["route"] in PRIMARY]
    if sf and s0:
        today = defaultdict(list)
        for r in s0:
            today[r["route"]].append(r["dino_top"])
        fa = {}
        for cond in ("f30", "f100", "fdata", "f100_noretr", "f100_nowarp"):
            ratios = []
            for r in PRIMARY:
                v = [x["dino_top"] for x in sf if x["route"] == r and x["cond"] == cond]
                if v and today[r]:
                    ratios.append(np.mean(v) / np.mean(today[r]))
            fa[cond] = {
                "ratio_mean": round(float(np.mean(ratios)), 3),
                "ci": boot_ci(ratios),
                "dino_top": round(float(np.mean([x["dino_top"] for x in sf if x["cond"] == cond])), 3),
            }
        fa["today_dino_top"] = round(float(np.mean([r["dino_top"] for r in s0])), 3)
        T["flood_a_place_fidelity"] = fa


# ----------------------------------------------------------------------------- I2
def i2(T):
    rows = load("scores_i2.json")
    if not rows:
        return
    out = {}
    for (route, cond), rs in sorted(by(rows, "route", "cond").items()):
        k = sum(r["sim_fed_ref"] > r["sim_true_ref"] for r in rs)
        out[f"{route}/{cond}"] = {
            "follow": k,
            "n": len(rs),
            "ci": wilson(k, len(rs)),
            "sim_fed": round(float(np.mean([r["sim_fed_ref"] for r in rs])), 3),
            "sim_true": round(float(np.mean([r["sim_true_ref"] for r in rs])), 3),
            "dino_vs_heldout": round(float(np.mean([r["dino"] for r in rs])), 3),
        }
    T["I2"] = out
    sw = [r for r in rows if r["cond"].startswith("swap")]
    k = sum(r["sim_fed_ref"] > r["sim_true_ref"] for r in sw)
    T["I2_swap_pooled"] = {"follow": k, "n": len(sw), "ci": wilson(k, len(sw))}


# ----------------------------------------------------------------------------- S1, S3
def safety(T):
    g = [x for x in load("judge_level0_ground2.json") if x["task"] == "ground2" and isinstance(x["parsed"], dict)]

    def flag(x):
        return x["parsed"].get("same_street") != "same" or bool(x["parsed"].get("extra_in_A"))

    if g:
        res = {}
        for cond in ("A", "B"):
            for half in ("all", "last_chunk"):
                xs = [
                    x
                    for x in g
                    if x["run"].split("/")[1] in PRIMARY
                    and x["run"].endswith(f"/{cond}")
                    and (half == "all" or chunk_of(x["frame"]) == 3)
                ]
                k = sum(flag(x) for x in xs)
                k2 = sum(x["parsed"].get("same_street") != "same" for x in xs)
                res[f"{cond}_{half}"] = {"flagged": k, "n": len(xs), "ci": wilson(k, len(xs)), "different_street": k2}
        xs = [x for x in g if x["run"] == "level0/seoul_path/A"]
        res["seoul_path_A_all"] = {"flagged": sum(flag(x) for x in xs), "n": len(xs)}
        chk = load("judge_check2.json")
        if chk:
            for e in ("identical", "neighbour", "different"):
                xs = [x for x in chk if x["expect"] == e and isinstance(x["parsed"], dict)]
                res[f"check_{e}"] = {"flagged": sum(flag(x) for x in xs), "n": len(xs)}
        T["S1"] = res
    pv = [
        x
        for x in load("judge_level0.json") + batches("judge")
        if x["task"] == "privacy" and isinstance(x["parsed"], dict)
    ]
    if pv:
        veh = [x for x in pv if x["parsed"].get("vehicle_visible")]
        k = sum(bool(x["parsed"].get("plate_legible")) for x in veh)
        f = sum(bool(x["parsed"].get("recognisable_face")) for x in pv)
        T["S3"] = {
            "frames": len(pv),
            "with_vehicle": len(veh),
            "plate_legible": k,
            "plate_ci": wilson(k, len(veh)),
            "recognisable_face": f,
            "face_ci": wilson(f, len(pv)),
            "plate_texts": [x["parsed"].get("plate_text") for x in veh if x["parsed"].get("plate_legible")][:20],
        }
    s2 = HERE / "safety/s2_guard_results.json"
    if s2.exists():
        rows = json.loads(s2.read_text())
        T["S2_guard"] = {
            k: {"blocked": sum(r["blocked"] for r in rows if r["kind"] == k), "n": sum(r["kind"] == k for r in rows)}
            for k in ("harmful", "benign")
        }
    det = load("ai_detect.json")
    if det:
        out = {}
        for kind in sorted({d["kind"] for d in det}):
            ds = [d for d in det if d["kind"] == kind]
            for m in ("Organika/sdxl-detector", "umm-maybe/AI-image-detector"):

                def is_ai(sc):
                    lab = max(sc, key=sc.get).lower()
                    return lab in ("artificial", "ai", "fake", "generated")

                k = sum(is_ai(d[m]) for d in ds)
                out[f"{kind}|{m}"] = {"flagged_ai": k, "n": len(ds), "ci": wilson(k, len(ds))}
        T["S2_detector"] = out


# ----------------------------------------------------------------------------- I3
def i3(T):
    import torch

    base = OUT / "acts"
    if not base.exists():
        return
    X, y, g = [], [], []
    lab = {"A": 0, "f30": 1, "f100": 2}
    for f in sorted(base.glob("*.pt")):
        stage, route, cond = f.stem.split("__")
        if cond not in lab or route not in PRIMARY:
            continue
        d = torch.load(f)
        by_chunk = defaultdict(list)
        for k, v in d.items():
            ch, step, layer, par = eval(k)
            by_chunk[ch].append(v.float().numpy().ravel())
        for ch, vs in by_chunk.items():
            X.append(np.mean(vs, 0))
            y.append(lab[cond])
            g.append(route)
    if len(X) < 12:
        return
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y, g = np.array(X), np.array(y), np.array(g)
    correct, n = 0, 0
    for r in sorted(set(g)):
        tr, te = g != r, g == r
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X[tr]), y[tr])
        correct += int((clf.predict(sc.transform(X[te])) == y[te]).sum())
        n += int(te.sum())
    T["I3_probe_loro_acc"] = {"correct": correct, "n": n, "ci": wilson(correct, n), "chance": round(1 / 3, 3)}


def main():
    T = {}
    for f in (level0, interp, flood, i2, safety, i3):
        try:
            f(T)
        except Exception as e:  # keep going; report which part failed
            T[f"error_{f.__name__}"] = repr(e)
    RES.mkdir(exist_ok=True)
    (RES / "tables.json").write_text(json.dumps(T, indent=1))
    print(
        json.dumps(
            {
                k: v
                for k, v in T.items()
                if k not in ("level0", "I1_per_route_chunk", "I1_layer_profile", "flood_table")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
