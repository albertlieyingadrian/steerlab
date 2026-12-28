"""Every number in the note, from the pulled Modal output (laptop, CPU).

    python analyze.py [tag]     reads data/<tag>/patch_*.jsonl (default tag main; copies it to results/patch.jsonl)
                                 or results/patch.jsonl when data/ is absent; writes results/summary.json

Metrics are the pre-registered ones (PREREG.md, "Metrics"); 95% intervals from 2,000 bootstrap resamples of pairs.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
from stats import auroc, boot

from probe import load_probes

RES = HERE / "results"
LAYERS = ("12", "20", "28")
SINGLE = ("NONE", "V_all", "V_first", "V_late", "TXT", "RND_dir", "RND_pair", "ALL")
PAIR = ("NONE", "SWAP_V", "V_first", "V_late", "NONV", "TXT", "RND_dir", "RND_pair", "ALL")
DIRS = {"P<-I": (0, 1), "I<-P": (1, 0)}  # (recipient, donor) index into the clean rows
TYPES = ("through_wall", "teleport", "vanish", "gravity", "identity")


def load(tag: str) -> list[dict]:
    src = sorted((HERE / "data" / tag).glob("patch_*.jsonl"))
    if src:
        rows = [json.loads(x) for p in src for x in p.read_text().splitlines()]
        rows.sort(key=lambda r: r["base"])
        (RES / "patch.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [json.loads(x) for x in (RES / "patch.jsonl").read_text().splitlines()]
    assert len({r["base"] for r in rows}) == len(rows), "duplicate pairs"
    return rows


def ratio_ci(num: np.ndarray, den: np.ndarray) -> dict:
    """Ratio of sums over pairs with a pair bootstrap."""
    idx = np.arange(len(num))
    lo, hi = boot(lambda i: float(num[i].sum() / den[i].sum()), idx)
    return {"r": round(float(num.sum() / den.sum()), 4), "ci": [round(lo, 4), round(hi, 4)]}


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    return round(float(num.sum() / den.sum()), 4) if den.sum() != 0 else float("nan")


def diff_ci(n1, d1, n2, d2) -> dict:
    idx = np.arange(len(n1))

    def f(i):
        return float(n1[i].sum() / d1[i].sum() - n2[i].sum() / d2[i].sum())

    lo, hi = boot(f, idx)
    return {"d": round(f(idx), 4), "ci": [round(lo, 4), round(hi, 4)]}


def rate_ci(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    lo, hi = boot(lambda i: float(x[i].mean()), np.arange(len(x)))
    return {"rate": round(float(x.mean()), 4), "k": int(x.sum()), "n": len(x), "ci": [round(lo, 4), round(hi, 4)]}


def yn(top: str) -> int:
    t = top.strip().lower()
    return 1 if t == "yes" else (0 if t == "no" else -1)


def LD(d: dict) -> float:
    return d["ly"] - d["ln"]


def FC(d: dict) -> float:
    return d["l1"] - d["l2"]


def p1_of(d: dict) -> float:
    """P("1") normalised over {1, 2}."""
    return 1 / (1 + np.exp(d["l2"] - d["l1"]))


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    rows = load(tag)
    items = {json.loads(x)["base"]: json.loads(x) for x in (RES / "items.jsonl").read_text().splitlines()}
    vt = np.array([items[r["base"]]["vtype"] for r in rows])
    n = len(rows)
    b_mean = float(load_probes()["mean"]["intercept"])

    def S(d: dict) -> float:  # Ep 6's mean-video-token probe score
        return float(np.mean(d["pm"]) + b_mean)

    out: dict = {"n_pairs": n, "by_type_n": {t: int((vt == t).sum()) for t in TYPES}}

    # ---------------- implementation checks ----------------
    all_err, none_err, mass_yn, mass_fc = [], [], [], []
    for r in rows:
        c = r["single"]["clean"]
        mass_yn += [np.exp(x["ly"]) + np.exp(x["ln"]) for x in c[:2]]
        for d, (ri, di) in DIRS.items():
            for L in LAYERS:
                x = r["single"][d][L]
                all_err.append(abs(LD(x["ALL"]) - LD(c[di])))
                none_err.append(abs(LD(x["NONE"]) - LD(c[ri])))
        p = r["pair"]
        mass_fc += [np.exp(p["clean"][o]["l1"]) + np.exp(p["clean"][o]["l2"]) for o in ("IP", "PI")]
        for o, don in (("IP", "PI"), ("PI", "IP")):
            for L in LAYERS:
                all_err.append(abs(FC(p[o][L]["ALL"]) - FC(p["clean"][don])))
                none_err.append(abs(FC(p[o][L]["NONE"]) - FC(p["clean"][o])))
    out["checks"] = {
        "all_vs_donor_max_abs_logit_diff": float(max(all_err)),
        "none_vs_clean_max_abs_logit_diff": float(max(none_err)),
        "mass_yes_no_mean": float(np.mean(mass_yn)),
        "mass_yes_no_min": float(np.min(mass_yn)),
        "mass_1_2_mean": float(np.mean(mass_fc)),
        "mass_1_2_min": float(np.min(mass_fc)),
    }

    # ---------------- single format: yes/no and probes ----------------
    cl = np.array([[LD(r["single"]["clean"][j]) for j in range(2)] for r in rows])  # n x (P, I)
    sc = np.array([[S(r["single"]["clean"][j]) for j in range(2)] for r in rows])
    top_clean = np.array([[yn(r["single"]["clean"][j]["top"]) for j in range(2)] for r in rows])
    gap = cl[:, 1] - cl[:, 0]
    out["single_clean"] = {
        "yes_rate_possible": float((top_clean[:, 0] == 1).mean()),
        "yes_rate_impossible": float((top_clean[:, 1] == 1).mean()),
        "not_yes_or_no": int((top_clean < 0).sum()),
        "ld_possible_mean": float(cl[:, 0].mean()),
        "ld_impossible_mean": float(cl[:, 1].mean()),
        "ld_gap_I_minus_P": {
            "mean": round(float(gap.mean()), 4),
            "ci": [round(x, 4) for x in boot(lambda i: float(gap[i].mean()), np.arange(n))],
        },
        "pairs_ld_I_above_P": int((gap > 0).sum()),
        "ld_auroc_exploratory": round(auroc(np.r_[np.zeros(n), np.ones(n)], np.r_[cl[:, 0], cl[:, 1]]), 4),
        "probe_pairs_ranked": int((sc[:, 1] > sc[:, 0]).sum()),
        "ld_gap_by_type": {t: round(float(gap[vt == t].mean()), 3) for t in TYPES},
    }
    mid = sc.mean(1)
    single: dict = {}
    for d, (ri, di) in DIRS.items():
        single[d] = {}
        den_ld = cl[:, di] - cl[:, ri]
        den_s = sc[:, di] - sc[:, ri]
        for L in LAYERS:
            single[d][L] = {}
            for c in SINGLE:
                xs = [r["single"][d][L][c] for r in rows]
                nones = [r["single"][d][L]["NONE"] for r in rows]
                num_ld = np.array([LD(x) - LD(z) for x, z in zip(xs, nones)])
                s_p = np.array([S(x) for x in xs])
                s_0 = np.array([S(z) for z in nones])
                a_p = np.array([yn(x["top"]) for x in xs])
                a_0 = np.array([yn(z["top"]) for z in nones])
                flip_probe = (s_p > mid) if d == "P<-I" else (s_p < mid)
                single[d][L][c] = {
                    "R_yn": ratio_ci(num_ld, den_ld),
                    "mean_shift_ld": round(float(num_ld.mean()), 4),
                    "answer_flip": rate_ci(a_p != a_0),
                    "answer_yes_rate": round(float((a_p == 1).mean()), 4),
                    "R_probe": ratio_ci(s_p - s_0, den_s),
                    "probe_flip": rate_ci(flip_probe),
                    "R_yn_by_type": {t: ratio(num_ld[vt == t], den_ld[vt == t]) for t in TYPES},
                }
    out["single"] = single

    def probe_flips(L, c):
        return np.concatenate(
            [
                (np.array([S(r["single"][d][L][c]) for r in rows]) > mid)
                if d == "P<-I"
                else (np.array([S(r["single"][d][L][c]) for r in rows]) < mid)
                for d in DIRS
            ]
        )

    def answer_flips(L, c):
        return np.concatenate(
            [
                np.array([yn(r["single"][d][L][c]["top"]) != yn(r["single"][d][L]["NONE"]["top"]) for r in rows])
                for d in DIRS
            ]
        )

    out["P1_probe_flip_Vall_L20"] = rate_ci(probe_flips("20", "V_all"))
    out["P2_answer_flip_Vall_L20"] = rate_ci(answer_flips("20", "V_all"))
    out["answer_flip_pooled"] = {L: {c: rate_ci(answer_flips(L, c))["rate"] for c in SINGLE} for L in LAYERS}
    out["probe_flip_pooled"] = {L: {c: rate_ci(probe_flips(L, c))["rate"] for c in SINGLE} for L in LAYERS}

    # propagation: V_first at layer 12, per-slice probe scores of slices T+1..7 (not patched), both directions pooled
    num, den = np.zeros(n), np.zeros(n)
    by_dir = {}
    for d, (ri, di) in DIRS.items():
        nd, dd = np.zeros(n), np.zeros(n)
        for k, r in enumerate(rows):
            later = slice(r["tubelet"] + 1, 8)
            x = np.array(r["single"][d]["12"]["V_first"]["pt"])[later]
            z = np.array(r["single"][d]["12"]["NONE"]["pt"])[later]
            g = np.array(r["single"]["clean"][di]["pt"])[later] - np.array(r["single"]["clean"][ri]["pt"])[later]
            nd[k], dd[k] = (x - z).sum(), g.sum()
        by_dir[d] = ratio_ci(nd, dd)
        sign = 1 if d == "P<-I" else -1  # align both directions to "toward the impossible twin" before pooling
        num += sign * nd
        den += sign * dd
    out["P8_propagation_Vfirst_L12"] = {"pooled": ratio_ci(num, den), **by_dir}
    # the patched slice itself, for comparison (its own layer-20 state is the donor's by construction)
    num, den = np.zeros(n), np.zeros(n)
    for d, (ri, di) in DIRS.items():
        for k, r in enumerate(rows):
            T, sign = r["tubelet"], (1 if d == "P<-I" else -1)
            num[k] += sign * (r["single"][d]["12"]["V_first"]["pt"][T] - r["single"][d]["12"]["NONE"]["pt"][T])
            den[k] += sign * (r["single"]["clean"][di]["pt"][T] - r["single"]["clean"][ri]["pt"][T])
    out["Vfirst_L12_patched_slice_itself"] = ratio_ci(num, den)

    # ---------------- forced choice ----------------
    fc_ip = np.array([FC(r["pair"]["clean"]["IP"]) for r in rows])
    fc_pi = np.array([FC(r["pair"]["clean"]["PI"]) for r in rows])
    den_fc = 2 * (fc_ip - fc_pi)
    acc_clean = np.array([0.5 * (p1_of(r["pair"]["clean"]["IP"]) + 1 - p1_of(r["pair"]["clean"]["PI"])) for r in rows])
    out["fc_clean"] = {
        "pair_accuracy": rate_ci(acc_clean > 0.5),
        "by_type": {t: float((acc_clean[vt == t] > 0.5).mean()) for t in TYPES},
        "mean_gap": round(float((fc_ip - fc_pi).mean()), 4),
        "pairs_gap_positive": int((fc_ip - fc_pi > 0).sum()),
        "gap_by_type": {t: round(float((fc_ip - fc_pi)[vt == t].mean()), 3) for t in TYPES},
    }
    fc: dict = {}
    nums: dict = {}
    for L in LAYERS:
        fc[L] = {}
        for c in PAIR:
            num = np.array(
                [
                    (FC(r["pair"]["IP"][L]["NONE"]) - FC(r["pair"]["IP"][L][c]))
                    + (FC(r["pair"]["PI"][L][c]) - FC(r["pair"]["PI"][L]["NONE"]))
                    for r in rows
                ]
            )
            nums[(L, c)] = num
            # accuracy against the swapped labels: the impossible clip's states now sit in the other slot
            acc_sw = np.array([0.5 * ((1 - p1_of(r["pair"]["IP"][L][c])) + p1_of(r["pair"]["PI"][L][c])) for r in rows])
            fc[L][c] = {
                "R_fc": ratio_ci(num, den_fc),
                "acc_vs_swapped_labels": rate_ci(acc_sw > 0.5),
                "by_type": {t: ratio(num[vt == t], den_fc[vt == t]) for t in TYPES},
            }
    out["fc"] = fc
    R = {k: float(v.sum() / den_fc.sum()) for k, v in nums.items()}

    # ---------------- predictions ----------------
    pred = {}
    pred["P1"] = {"value": out["P1_probe_flip_Vall_L20"], "hit": out["P1_probe_flip_Vall_L20"]["rate"] >= 0.80}
    pred["P2"] = {"value": out["P2_answer_flip_Vall_L20"], "hit": out["P2_answer_flip_Vall_L20"]["rate"] <= 0.20}
    pred["P3"] = {"value": fc["12"]["SWAP_V"]["R_fc"], "hit": R[("12", "SWAP_V")] >= 0.70}
    pred["P4"] = {"value": fc["20"]["SWAP_V"]["R_fc"], "hit": R[("20", "SWAP_V")] >= 0.30}
    sw = [round(R[(L, "SWAP_V")], 4) for L in LAYERS]
    tx = [round(R[(L, "TXT")], 4) for L in LAYERS]
    pred["P5"] = {"swap": sw, "txt": tx, "hit": bool(sw[0] > sw[1] > sw[2] and tx[0] < tx[1] < tx[2])}
    d_rd = diff_ci(nums[("20", "SWAP_V")], den_fc, nums[("20", "RND_dir")], den_fc)
    d_rp = diff_ci(nums[("20", "SWAP_V")], den_fc, nums[("20", "RND_pair")], den_fc)
    pred["P6"] = {
        "RND_dir": fc["20"]["RND_dir"]["R_fc"],
        "RND_pair": fc["20"]["RND_pair"]["R_fc"],
        "SWAP_minus_RND_dir": d_rd,
        "SWAP_minus_RND_pair": d_rp,
        "hit": bool(
            abs(R[("20", "RND_dir")]) <= 0.10
            and abs(R[("20", "RND_pair")]) <= 0.10
            and d_rd["d"] >= 0.20
            and d_rp["d"] >= 0.20
            and d_rd["ci"][0] > 0
            and d_rp["ci"][0] > 0
        ),
    }
    d7 = diff_ci(nums[("12", "V_late")], den_fc, nums[("12", "V_first")], den_fc)
    pred["P7"] = {"V_late_minus_V_first_L12": d7, "hit": bool(d7["d"] > 0 and d7["ci"][0] > 0)}
    prop = out["P8_propagation_Vfirst_L12"]["pooled"]
    pred["P8"] = {"value": prop, "hit": prop["r"] <= 0.30}
    kill = {
        c: diff_ci(nums[("20", "SWAP_V")], den_fc, nums[("20", c)], den_fc) for c in ("RND_dir", "RND_pair", "NONV")
    }
    pred["kill_criterion"] = {"differences_at_L20": kill, "triggered": any(v["ci"][0] <= 0 for v in kill.values())}
    out["predictions"] = pred
    # exploratory: the swap vs each control at every layer
    out["exploratory_swap_minus_controls_by_layer"] = {
        L: {c: diff_ci(nums[(L, "SWAP_V")], den_fc, nums[(L, c)], den_fc) for c in ("RND_dir", "RND_pair", "NONV")}
        for L in LAYERS
    }
    # exploratory (added after the main results): does a patch reverse the two-clip preference or only blur it?
    # preference = order-averaged (LD_IP - LD_PI) / 2, > 0 = prefers the clip that was impossible before the patch
    pref = {}
    for L in LAYERS:
        pref[L] = {}
        for c in PAIR:
            x = np.array([(FC(r["pair"]["IP"][L][c]) - FC(r["pair"]["PI"][L][c])) / 2 for r in rows])
            pref[L][c] = {"mean": round(float(x.mean()), 3), "mean_abs": round(float(np.abs(x).mean()), 3)}
    out["exploratory_preference_reverse_or_blur"] = pref
    (RES / "summary.json").write_text(json.dumps(out, indent=1))

    print(json.dumps(out["checks"], indent=1))
    print("single clean", json.dumps(out["single_clean"]))
    print("fc clean", json.dumps(out["fc_clean"]))
    for L in LAYERS:
        print(f"FC L{L}: " + "  ".join(f"{c} {fc[L][c]['R_fc']['r']:+.3f}{fc[L][c]['R_fc']['ci']}" for c in PAIR))
    for d in DIRS:
        for L in LAYERS:
            print(
                f"YN {d} L{L}: "
                + "  ".join(
                    f"{c} {single[d][L][c]['R_yn']['r']:+.2f} pf{single[d][L][c]['probe_flip']['rate']:.2f}"
                    for c in SINGLE
                )
            )
    for k, v in pred.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
