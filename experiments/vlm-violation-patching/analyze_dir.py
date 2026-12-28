"""The follow-up's numbers (PREREG.md, amendment A3), from the pulled Modal output (laptop, CPU).

    python analyze_dir.py [tag]     reads data/<tag>/dir_*.jsonl (default dir_main; copies it to results/dir.jsonl)
                                    or results/dir.jsonl when data/ is absent; writes results/summary_dir.json

R_fc is the main run's metric (analyze.py) against the batch's NONE row; 95% intervals from 2,000 bootstrap resamples
of pairs. RMATCH is the mean of the three RMATCH seeds' numerators per pair.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vlm-impossible-physics"))
sys.path.insert(0, str(HERE))  # first, so this folder's analyze.py wins over Ep 6's
from analyze import FC, diff_ci, p1_of, rate_ci, ratio_ci

RES = HERE / "results"
CONDS = {
    "12": ("SWAP_V", "PDIR", "PORTH", "DMDIR", "RSWAP", "RMATCH0", "RMATCH1", "RMATCH2", "P20AT12"),
    "20": ("SWAP_V", "PDIR", "PORTH", "DMDIR", "RSWAP", "RMATCH0", "RMATCH1", "RMATCH2"),
}


def load(tag: str) -> list[dict]:
    src = sorted((HERE / "data" / tag).glob("dir_[0-9]*.jsonl"))
    if src:
        rows = [json.loads(x) for p in src for x in p.read_text().splitlines()]
        rows.sort(key=lambda r: r["base"])
        (RES / "dir.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    rows = [json.loads(x) for x in (RES / "dir.jsonl").read_text().splitlines()]
    assert len({r["base"] for r in rows}) == len(rows), "duplicate pairs"
    return rows


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "dir_main"
    rows = load(tag)
    n = len(rows)
    out: dict = {"n_pairs": n}
    main_sum = json.loads((RES / "summary.json").read_text())
    main_swap = {L: main_sum["fc"][L]["SWAP_V"]["R_fc"]["r"] for L in CONDS}  # the main run's R_fc(SWAP_V)

    fc_ip = np.array([FC(r["pair"]["clean"]["IP"]) for r in rows])
    fc_pi = np.array([FC(r["pair"]["clean"]["PI"]) for r in rows])
    den = 2 * (fc_ip - fc_pi)
    nums: dict = {}
    none_err = []
    for L, conds in CONDS.items():
        for c in conds:
            nums[(L, c)] = np.array(
                [
                    (FC(r["pair"]["IP"][L]["NONE"]) - FC(r["pair"]["IP"][L][c]))
                    + (FC(r["pair"]["PI"][L][c]) - FC(r["pair"]["PI"][L]["NONE"]))
                    for r in rows
                ]
            )
        nums[(L, "RMATCH")] = np.mean([nums[(L, f"RMATCH{k}")] for k in range(3)], axis=0)
        for r in rows:
            for o in ("IP", "PI"):
                none_err.append(abs(FC(r["pair"][o][L]["NONE"]) - FC(r["pair"]["clean"][o])))

    def R(L, c):
        return float(nums[(L, c)].sum() / den.sum())

    fc: dict = {}
    for L, conds in CONDS.items():
        fc[L] = {}
        for c in (*conds, "RMATCH"):
            row = {"R_fc": ratio_ci(nums[(L, c)], den)}
            if c != "RMATCH":
                acc = np.array(
                    [0.5 * ((1 - p1_of(r["pair"]["IP"][L][c])) + p1_of(r["pair"]["PI"][L][c])) for r in rows]
                )
                row["pairs_choice_follows_swap"] = rate_ci(acc > 0.5)
                size = np.array([[r["size"][o][L][c] for o in ("IP", "PI")] for r in rows])
                row["change_size_vs_full_swap"] = round(float(size.mean()), 5)
            fc[L][c] = row
    out["fc"] = fc

    # Ep 6's layer-20 probe readout after layer-12 patches: share of the clean twin gap, aligned toward the twin
    # probe20[order][L][c] = [slot1, slot2]; clean = [[slot1_IP, slot1_PI], [slot2_IP, slot2_PI]]
    probe: dict = {}
    for c in CONDS["12"]:
        num, dd = np.zeros(n), np.zeros(n)
        for k, r in enumerate(rows):
            cl = r["probe20"]["clean"]
            for o, (ri, ti) in (("IP", (0, 1)), ("PI", (1, 0))):
                for slot in (0, 1):
                    gap = cl[slot][ti] - cl[slot][ri]
                    s = np.sign(gap) if gap != 0 else 0.0
                    x = r["probe20"][o]["12"]
                    num[k] += s * (x[c][slot] - x["NONE"][slot])
                    dd[k] += s * gap
        probe[c] = ratio_ci(num, dd)
    out["R_probe20_after_layer12_patch"] = probe

    src_chk, res_chk = HERE / "data" / tag / "dir_checks.json", RES / "dir_checks.json"
    if src_chk.exists():
        res_chk.write_text(src_chk.read_text())
    chk = json.loads(res_chk.read_text()) if res_chk.exists() else {}
    size12 = {c: fc["12"][c]["change_size_vs_full_swap"] for c in ("PDIR", "RMATCH0", "RMATCH1", "RMATCH2")}
    out["checks"] = {
        "none_vs_clean_median_abs": float(np.median(none_err)),
        "none_vs_clean_max_abs": float(np.max(none_err)),
        "swap_v_vs_main_run": {L: round(R(L, "SWAP_V") - main_swap[L], 4) for L in main_swap},
        "pdir_projection_error": chk.get("projection_error"),
        "rmatch_size_over_pdir_size_L12": {k: round(v / size12["PDIR"], 4) for k, v in size12.items() if k != "PDIR"},
    }
    c_ = out["checks"]
    pe = c_["pdir_projection_error"]
    out["checks_pass"] = bool(
        c_["none_vs_clean_median_abs"] <= 0.05
        and all(abs(v) <= 0.02 for v in c_["swap_v_vs_main_run"].values())
        and (pe is None or pe["mean"] <= 0.02)
        and all(abs(v - 1) <= 0.02 for v in c_["rmatch_size_over_pdir_size_L12"].values())
    )

    q2 = diff_ci(nums[("12", "PDIR")], den, nums[("12", "RMATCH")], den)
    pred = {
        "Q1": {"value": fc["12"]["PDIR"]["R_fc"], "hit": R("12", "PDIR") <= 0.15},
        "Q2": {"PDIR_minus_RMATCH_L12": q2, "hit": bool(q2["d"] > 0 and q2["ci"][0] > 0)},
        "Q3": {"value": fc["12"]["PORTH"]["R_fc"], "hit": R("12", "PORTH") >= 0.85},
        "Q4": {
            "DMDIR": fc["12"]["DMDIR"]["R_fc"],
            "PDIR": fc["12"]["PDIR"]["R_fc"],
            "hit": R("12", "DMDIR") > R("12", "PDIR"),
        },
        "Q5": {"value": fc["20"]["PDIR"]["R_fc"], "hit": R("20", "PDIR") <= 0.10},
        "Q6": {"value": fc["12"]["P20AT12"]["R_fc"], "hit": abs(R("12", "P20AT12")) <= 0.05},
        "Q7": {"value": probe["PORTH"], "hit": probe["PORTH"]["r"] >= 0.70},
    }
    out["predictions"] = pred
    p12, o12 = R("12", "PDIR"), R("12", "PORTH")
    if p12 >= 0.50 and pred["Q2"]["hit"]:
        verdict = "the probe finds what the model uses"
    elif p12 <= 0.15 and o12 >= 0.85:
        verdict = "a side trace"
    else:
        verdict = "partly"
    out["reading_rule"] = {"verdict": verdict, "pdir_specific_vs_rmatch": pred["Q2"]["hit"]}
    # exploratory: the same comparisons at layer 20, and the probe component's share of the full swap there
    out["exploratory"] = {
        "PDIR_minus_RMATCH_L20": diff_ci(nums[("20", "PDIR")], den, nums[("20", "RMATCH")], den),
        "PDIR_over_SWAP_V_L20": round(R("20", "PDIR") / R("20", "SWAP_V"), 4),
        "DMDIR_minus_PDIR_L12": diff_ci(nums[("12", "DMDIR")], den, nums[("12", "PDIR")], den),
        "SWAP_V_minus_PORTH_L12": diff_ci(nums[("12", "SWAP_V")], den, nums[("12", "PORTH")], den),
    }
    (RES / "summary_dir.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"checks": out["checks"], "checks_pass": out["checks_pass"]}, indent=1))
    for L in CONDS:
        print(L, {c: fc[L][c]["R_fc"]["r"] for c in fc[L]})
    print("R_probe20", {c: v["r"] for c, v in probe.items()})
    print({k: v["hit"] for k, v in pred.items()}, verdict)


if __name__ == "__main__":
    main()
