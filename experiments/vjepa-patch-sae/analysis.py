"""Every number in the note, from the files in results/raw/ (pulled from the Modal volume by `run.py pull`). Laptop, $0.

    .venv/bin/python experiments/vjepa-patch-sae/analysis.py

Writes results/summary.json (extraction, training, scoring, robustness) and results/predictions.json (P1-P8 scored
against the thresholds in PREREG.md). Prints the summary.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
OUT = HERE / "results"
BLOCKS = [6, 12, 16, 20, 23]
# Modal list prices (modal billing rates, 2026-12-28): the Extractor container is 1 L40S + 4 cores + 24 GiB
L40S_H, CORE_H, GIB_H = 1.99, 0.0473, 0.008
EXTRACTOR_H = L40S_H + 4 * CORE_H + 24 * GIB_H


def jload(p):
    return json.loads(Path(p).read_text())


def records(run):
    return [jload(f) for f in sorted(glob.glob(str(RAW / "acts" / run / "records" / "*.json")))]


def hashes(run):
    m = jload(RAW / "acts" / run / "manifest.json")
    return {k: v["hashes"] for k, v in m["verify"].items()}, m


def r4(x):
    return None if x is None else round(float(x), 4)


def extraction():
    out = {}
    # P1, smoke: runs b, c, d against the clean run a, every block file and meta.npz
    ha, _ = hashes("smoke_a")
    smoke = {}
    for run, what in (
        ("smoke_b", "2 worker kills, then the driver cancelled and relaunched"),
        ("smoke_c", "2 kills, driver cancelled after 30 s, relaunched with another kill seed (2 more kills)"),
        ("smoke_d", "the induced crash alone"),
    ):
        h, m = hashes(run)
        recs = records(run)
        smoke[run] = {
            "faults": what,
            "shards": len(ha),
            "identical_to_clean": sum(h[k] == ha[k] for k in ha),
            "files_per_shard": len(next(iter(ha.values()))),
            "attempts": len(recs),
            "kills_logged_last_driver": sum(e["event"] == "kill" for e in m["events"]),
            "crashed": sum(r["state"] == "crashing" for r in recs),
            "tmp_leftovers": sum(len(v["tmp_leftovers"]) for v in m["verify"].values()),
            "verify_ok": m["verify_ok"],
        }
    out["smoke"] = smoke
    # P1, full run: every shard touched by a killed, crashed or orphaned attempt, against a clean re-extraction
    hf, mf = hashes("full")
    hc, _ = hashes("full_clean")
    recs = records("full")
    by = {}
    for r in recs:
        by.setdefault(r["shard"], []).append(r)
    touched = sorted(si for si, v in by.items() if len(v) > 1 or any(r["state"] != "done" for r in v))
    kills = [e for e in mf["events"] if e["event"] == "kill"]
    failed = {(e["shard"], e["attempt"]) for e in mf["events"] if e["event"] == "failed"}
    plan = jload(RAW / "acts" / "full" / "plan.json")
    n_clips = sum(len(p["ids"]) for p in plan["plan"])
    done = {}
    for r in recs:
        if r["state"] == "done" and r.get("ok"):
            done.setdefault(r["shard"], r)
    out["full"] = {
        "shards": len(hf),
        "clips": n_clips,
        "blocks": mf["blocks"],
        "bytes_total": sum(sum(f["bytes"] for f in r["files"].values()) for r in done.values()),
        "verify_ok": mf["verify_ok"],
        "driver_starts": sum(e["event"] == "driver_start" for e in mf["events"]),
        "kills": len(kills),
        "kills_landed_mid_shard": sum((k["shard"], k["attempt"]) in failed for k in kills),
        "kill_detail": [{k_: k[k_] for k_ in ("shard", "attempt", "age_s")} for k in kills],
        "crash_shards": sorted({r["shard"] for r in recs if r["state"] == "crashing"}),
        "orphan_duplicates": sorted(si for si, v in by.items() if sum(r["state"] == "done" for r in v) > 1),
        "touched": touched,
        "touched_identical_to_clean": sum(hf[str(s)] == hc[str(s)] for s in touched if str(s) in hc),
        "clean_rerun_shards": sorted(int(k) for k in hc),
        "clean_rerun_identical": sum(hf[k] == hc[k] for k in hc),
        "tmp_leftovers": sum(len(v["tmp_leftovers"]) for v in mf["verify"].values()),
        "attempts": len(recs),
    }
    # throughput from worker timings: the attempt that produced each shard's final files
    secs = sum(r["seconds"] for r in done.values())
    timing = {k: sum(r["timing"][k] for r in done.values()) for k in ("load_s", "gpu_s", "write_s", "commit_s")}
    out["throughput"] = {
        "clips": n_clips,
        "worker_seconds": round(secs, 1),
        "seconds_per_clip": round(secs / n_clips, 3),
        "clips_per_gpu_minute": round(n_clips / (secs / 60), 1),
        "timing_share": {k: round(v / secs, 3) for k, v in timing.items()},
        "usd_per_1000_clips_worker_time": round(secs / n_clips * 1000 / 3600 * EXTRACTOR_H, 3),
        "extractor_usd_per_hour": round(EXTRACTOR_H, 3),
        "note": "worker time inside the shard function at list prices (L40S + 4 cores + 24 GiB); excludes container "
        "start and model load, which the billing report includes but cannot split by function",
        "model_load_s_median": float(np.median([r["model_load_s"] for r in done.values()])),
    }
    vals = [v for r in done.values() for v in r["validators"].values()]
    out["validators"] = {
        "block_files_checked": len(vals),
        "all_ok": all(v["ok"] for v in vals),
        "nonfinite": sum(v["n_nonfinite"] for v in vals),
        "zero_tokens": sum(v["n_zero_tokens"] for v in vals),
        "norm_min": round(min(v["norm_min"] for v in vals), 2),
        "norm_max": round(max(v["norm_max"] for v in vals), 2),
    }
    _, mt = hashes("twin")
    out["twin"] = {"shards": len(mt["verify"]), "verify_ok": mt["verify_ok"], "blocks": mt["blocks"]}
    rx = jload(RAW / "checks" / "reextract_full.json")
    out["reextract"] = {
        "clips": len(rx["clips"]),
        "tokens": rx["n_tokens"],
        "p999_max_over_blocks": float(f"{rx['p999_max_over_blocks']:.3g}"),
        "blocks": {
            b: {k: float(f"{v[k]:.3g}") for k in ("rel_l2_p50", "rel_l2_p99", "rel_l2_p999", "rel_l2_max")}
            for b, v in rx["blocks"].items()
        },
    }
    return out


def training():
    out = {}
    d = RAW / "dicts"
    p2, pm = jload(d / "p3_ddp2_b23_train.json"), jload(d / "p3_inmem_b23_train.json")
    out["p3"] = {
        "train_tokens": p2["n_train_tokens"],
        "epochs": len(p2["steps_per_epoch"]),
        "ddp2_train_seconds": p2["train_seconds"],
        "ddp2_tokens_per_s": p2["tokens_per_second"],
        "dicts": {
            k: {
                "streamed_r2": r4(p2["dicts"][k]["dev_r2"]),
                "in_memory_r2": r4(pm["dicts"][k]["dev_r2"]),
                "abs_diff": round(abs(p2["dicts"][k]["dev_r2"] - pm["dicts"][k]["dev_r2"]), 4),
            }
            for k in ("bsf8", "sae")
        },
    }
    runs = {}
    for f in sorted(d.glob("*_train.json")):
        tag = f.name.replace("_train.json", "")
        if tag.startswith(("smoke", "p3_")):
            continue
        r = jload(f)
        runs[tag] = {
            "world": r.get("world"),
            "train_tokens": r["n_train_tokens"],
            "steps": r.get("steps"),
            "steps_per_epoch": r.get("steps_per_epoch"),
            "train_seconds": r.get("train_seconds"),
            "tokens_per_second": r.get("tokens_per_second"),
            "data_wait_seconds_all_ranks": r.get("data_wait_seconds_all_ranks"),
            "dev_r2": {k: r4(v["dev_r2"]) for k, v in r["dicts"].items()},
        }
    out["runs"] = runs
    return out


def per_dict(path):
    s = jload(path)
    t4 = s.get("t4", {})
    return {
        "block": s["block"],
        "n_units": s["G"],
        "group_size": s["group_size"],
        "n_active": s["t1"]["n_active"],
        "n_physics": s["t1"]["n_physics"],
        "n_physics_ci": s["t1"]["n_physics_ci"],
        "physics_by_label": s["t1"]["physics_by_label"],
        "categories_active": s["t1"]["categories_active"],
        "r2_dev_all": r4(s["r2_dev_all"]),
        "r2_dev_obj": r4(s["r2_dev_obj"]),
        "t2_best_test": [r4(x) for x in s["t2"]["best_test"]],
        "t3_best_test": [r4(x) for x in s["t3"]["best_test"]],
        "t3_best_select": r4(s["t3"]["best_select"]),
        "t4_n_flag": t4.get("n_flag"),
        "t4_motion_units": len(t4.get("motion_units", [])),
        "t4_motion_flagged": t4.get("motion_flagged"),
        "t4_flag_by_concept": t4.get("flag_by_concept"),
    }


def scoring():
    sm = jload(RAW / "scores" / "main" / "summary.json")
    st = jload(RAW / "scores" / "twin" / "summary.json")
    out = {}
    out["checks"] = {
        "ep5_rescore": sm["check_ep5_rescore"],
        "t4_stimuli": sm["check_t4"],
        "t2_visible_auc": r4(sm["check_t2_visible"]["test_auc"]),
        "t2_counts": sm["t2_counts"],
        "t2_counts_pass": sm["t2_counts"]["test"]["pos"] >= 500 and sm["t2_counts"]["test"]["neg"] >= 2000,
        "t3_contact": sm["check_t3_contact"],
    }
    keys = ("t1", "t1_by_kind", "t2_best", "t2_cue_all", "t2_cue_single", "t2_raw_probe")
    out["main"] = {k: sm[k] for k in (*keys, "t3_best", "t3_cue_all", "t3_cue_single", "t4", "recon")}
    out["twin"] = {k: st[k] for k in ("t1_by_kind", "t2_best", "t3_best", "t4", "recon")}
    per = {}
    for f in sorted((RAW / "scores" / "main").glob("*.json")) + sorted((RAW / "scores" / "twin").glob("*.json")):
        if f.name != "summary.json":
            per[f.stem] = per_dict(f)
    out["per_dict"] = per
    # which NFP concept flags the motion units, per group (a unit can be flagged on several concepts)
    by_concept = {}
    for g in ("n2", "ep5"):
        c = {}
        for name in per:
            if not name.startswith(g + "_b"):
                continue
            s = jload(RAW / "scores" / "main" / f"{name}.json")["t4"]
            for k, ps in s.get("p_by_concept", {}).items():
                c[k] = c.get(k, 0) + int(sum(ps[u] < s["alpha"] for u in s["motion_units"]))
        by_concept[g] = c
    out["t4_motion_flag_by_concept"] = by_concept
    return out


def seed1():
    """Robustness (not registered): a second seed of the per-patch dictionaries, scored by the same code."""
    p = RAW / "scores" / "seed1"
    if not p.exists():
        return None
    out = {}
    for kind in ("bsf8", "sae"):
        per = {}
        for b in BLOCKS:
            f = p / f"n2s1_b{b:02d}_{kind}.json"
            if f.exists():
                per[b] = per_dict(f)["n_physics"]
        out[kind] = {"per_block": per, "total": sum(per.values()) if len(per) == len(BLOCKS) else None}
    return out


def predictions(ex, tr, sc):
    m, t = sc["main"], sc["twin"]
    kb = m["t1_by_kind"]
    n2b, n2s = kb["n2_bsf8"]["n_physics"], kb["n2_sae"]["n_physics"]
    e5b, e5s = kb["ep5_bsf8"]["n_physics"], kb["ep5_sae"]["n_physics"]
    t2n, t2e, t2c = m["t2_best"]["n2"]["test"], m["t2_best"]["ep5"]["test"], m["t2_cue_all"]["test"][0]
    t3n, t3e, t3c = m["t3_best"]["n2"]["test"], m["t3_best"]["ep5"]["test"], m["t3_cue_all"]["test"][0]
    sm = ex["smoke"]
    p1_smoke = all(v["identical_to_clean"] == v["shards"] for v in sm.values())
    p1_full = ex["full"]["touched_identical_to_clean"] == len(ex["full"]["touched"])
    tw_b, tw_s = t["t1_by_kind"]["twin_bsf8"]["n_physics"], t["t1_by_kind"]["twin_sae"]["n_physics"]
    tr_b = kb["n2_bsf8"]["per_block"]["n2_b23_bsf8"]
    tr_s = kb["n2_sae"]["per_block"]["n2_b23_sae"]
    p3 = tr["p3"]["dicts"]
    t4 = m["t4"]["n2"]
    return [
        {
            "id": "P1",
            "claim": "the pipeline recovers from induced failures with identical outputs",
            "threshold": "100% of shards hash equal to a clean extraction (smoke kill test, every touched full shard)",
            "confidence": 0.85,
            "value": {
                "smoke": {k: f"{v['identical_to_clean']}/{v['shards']}" for k, v in sm.items()},
                "full_touched": f"{ex['full']['touched_identical_to_clean']}/{len(ex['full']['touched'])}",
            },
            "hit": p1_smoke and p1_full,
        },
        {
            "id": "P2",
            "claim": "the 1% re-extraction matches",
            "threshold": "p99.9 of per-token relative L2 error <= 2e-3",
            "confidence": 0.90,
            "value": ex["reextract"]["p999_max_over_blocks"],
            "hit": ex["reextract"]["p999_max_over_blocks"] <= 2e-3,
        },
        {
            "id": "P3",
            "claim": "streamed DDP training matches in-memory training",
            "threshold": "|dev R² difference| <= 0.01 for BSF-8 and SAE",
            "confidence": 0.80,
            "value": {k: v["abs_diff"] for k, v in p3.items()},
            "hit": all(v["abs_diff"] <= 0.01 for v in p3.values()),
        },
        {
            "id": "P4",
            "claim": "per-patch dictionaries have more physics units than Episode 5's",
            "threshold": "> 45 (BSF-8) and > 202 (SAE), summed over 5 blocks",
            "confidence": 0.65,
            "value": {"bsf8": [n2b, e5b], "sae": [n2s, e5s]},
            "hit": n2b > 45 and n2s > 202,
        },
        {
            "id": "P5",
            "claim": "per-patch features see the hidden ball better",
            "threshold": "best-unit test AUROC per-patch minus Episode 5 >= +0.03, and per-patch lower bound > all-cue",
            "confidence": 0.50,
            "value": {"n2": t2n, "ep5": t2e, "diff": round(t2n[0] - t2e[0], 4), "all_cue": t2c},
            "scorer_check_passed": sc["checks"]["t2_counts_pass"],
            "hit": (t2n[0] - t2e[0] >= 0.03) and (t2n[1] > t2c),
            "note": "the registered label-count check failed (test: 287 hidden-ball and 1,614 negative tokens against "
            "500 and 2,000), so T2 is exploratory; the prediction also misses on its own terms",
        },
        {
            "id": "P6",
            "claim": "per-patch features see contact better",
            "threshold": "best-unit test AUROC per-patch minus Episode 5 >= +0.03, and per-patch lower bound > all-cue",
            "confidence": 0.40,
            "value": {"n2": t3n, "ep5": t3e, "diff": round(t3n[0] - t3e[0], 4), "all_cue": t3c},
            "hit": (t3n[0] - t3e[0] >= 0.03) and (t3n[1] > t3c),
        },
        {
            "id": "P7",
            "claim": "most motion units are not temporal",
            "threshold": "share of per-patch motion units flagged by T4 <= 0.25",
            "confidence": 0.65,
            "value": {"flagged": t4["motion_flagged"], "motion_units": t4["motion_units"], "share": r4(t4["share"])},
            "hit": t4["share"] <= 0.25,
        },
        {
            "id": "P8",
            "claim": "the random-init twin has far fewer physics units",
            "threshold": "twin / trained per-patch physics units at block 23 <= 1/3 for both kinds",
            "confidence": 0.80,
            "value": {"bsf8": [tw_b, tr_b, round(tw_b / tr_b, 3)], "sae": [tw_s, tr_s, round(tw_s / tr_s, 3)]},
            "hit": tw_b / tr_b <= 1 / 3 and tw_s / tr_s <= 1 / 3,
        },
    ]


def main():
    ex, tr, sc = extraction(), training(), scoring()
    s1 = seed1()
    P = predictions(ex, tr, sc)
    summary = {"extraction": ex, "training": tr, "scoring": sc, "seed1_robustness": s1}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "predictions.json").write_text(
        json.dumps({"predictions": P, "hits": sum(p["hit"] for p in P), "of": len(P)}, indent=1)
    )
    print(json.dumps({k: ex[k] for k in ("smoke", "full", "throughput", "reextract", "validators")}, indent=1))
    print(json.dumps(tr["p3"], indent=1))
    for p in P:
        print(p["id"], "HIT" if p["hit"] else "miss", json.dumps(p["value"]))
    print("seed1", s1)


if __name__ == "__main__":
    main()
