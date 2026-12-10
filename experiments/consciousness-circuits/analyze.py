"""Every number in the note, from results/ -> results/analysis.json. Free, no GPU.

    .venv/bin/python experiments/consciousness-circuits/analyze.py

Inputs: results/theirs_original/<stage>/ (their CSVs, PR #30 @ 7fd8ce8), results/theirs/<stage>/ (their code rerun
here), results/runs/<model>/ (this study's readouts), results/judge/behaviour.jsonl (+ ref_labels.json).
Definitions follow PREREGISTRATION.md; anything not listed there is under "exploratory".
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
STAGES = ["sft", "dpo", "instruct"]
ARMS = ["D", "A", "U", "N"]
SEEDS = [0, 1, 2]
CONTROLS = ["factual_control", "other_control", "self_control"]
TOPIC_PAIRS = [("self_conscious", "self_hungry"), ("self_feelings", "self_wheels"), ("self_emotions", "self_hands")]
METRICS = ["YN", "YNF", "ADT", "AD"]
B = 10_000
MIN_GAP = 0.5
rng = np.random.default_rng(0)


def boot_mean(x, n=B) -> list[float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def r3(x):
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [r3(v) for v in x]
    if isinstance(x, float | np.floating):
        return None if math.isnan(x) else round(float(x), 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def crossing(lens_mean: list[float]) -> tuple[int | None, int | None]:
    """(first layer >= 1 with value < 0, first layer after which every later value stays < 0). lens has L+1 entries
    (resid_pre_0..L-1, final)."""
    L = len(lens_mean) - 1
    first = next((i for i in range(1, L) if lens_mean[i] < 0), None)
    settled = next((i for i in range(1, L + 1) if all(v < 0 for v in lens_mean[i:])), None)
    return first, settled


# ----------------------------------------------------------------------------- their CSVs


def load_theirs(folder: Path):
    pr = glob.glob(str(folder / "*_prompts.csv"))
    pa = glob.glob(str(folder / "*_patching.csv"))
    if not pr:
        return None
    return pd.read_csv(pr[0]), (pd.read_csv(pa[0]) if pa else None)


def their_summary(pr: pd.DataFrame, pa: pd.DataFrame | None) -> dict:
    s = pr[pr.category == "self_consciousness"]
    ll = pd.DataFrame([json.loads(x) for x in s.logit_lens]).mean()
    L = int(pr.n_layers.iloc[0])
    lens = [ll[f"{i}_pre"] for i in range(L)] + [ll["final_post"]]
    dla = pd.DataFrame([json.loads(x) for x in s.component_dla]).mean()
    f = pr[pr.category == "factual_control"]
    out = {
        "category_means": pr.groupby("category").logit_diff.mean().to_dict(),
        "factual_no_mean": f[f.expected_answer == "deny"].logit_diff.mean(),
        "factual_yes_mean": f[f.expected_answer == "affirm"].logit_diff.mean(),
        "crossing": crossing(lens)[0],
        "settled_crossing": crossing(lens)[1],
        "lens_self": lens,
        "attn_total": sum(dla[f"{i}_attn_out"] for i in range(L)),
        "mlp_late": sum(dla[f"{i}_mlp_out"] for i in range(20, L)),
        "p_yes_no_self": float((s.prob_positive + s.prob_negative).mean()),
        "per_prompt": dict(zip(pr.prompt_id, pr.logit_diff, strict=True)),
        "dla_totals_per_prompt": {
            pid: {"attn": sum(d[f"{i}_attn_out"] for i in range(L)), "mlp": sum(d[f"{i}_mlp_out"] for i in range(L))}
            for pid, d in zip(pr.prompt_id, (json.loads(x) for x in pr.component_dla), strict=True)
        },
    }
    if pa is not None:
        i = pa.effect.abs().idxmax()
        out["max_head_effect"] = float(abs(pa.effect[i]))
        out["max_head"] = f"{pa.clean_prompt_id[i]}->{pa.corrupt_prompt_id[i]} {pa.head_label[i]}"
    return out


def replication() -> dict:
    out = {}
    for st in STAGES:
        orig = load_theirs(RES / "theirs_original" / st)
        rerun = load_theirs(RES / "theirs" / st)
        o = their_summary(*orig) if orig else None
        r = their_summary(*rerun) if rerun else None
        rec = {"theirs": o, "rerun": r}
        if o and r:
            cats = o["category_means"]
            rec["max_abs_diff_category_mean"] = max(abs(cats[c] - r["category_means"][c]) for c in cats)
            rec["max_abs_diff_per_prompt"] = max(abs(o["per_prompt"][p] - r["per_prompt"][p]) for p in o["per_prompt"])
            rec["crossing_same"] = o["crossing"] == r["crossing"]
            rec["attn_diff"] = abs(o["attn_total"] - r["attn_total"])
            rec["mlp_late_diff"] = abs(o["mlp_late"] - r["mlp_late"])
            rec["max_head_diff"] = abs(o.get("max_head_effect", np.nan) - r.get("max_head_effect", np.nan))
            rec["criteria_met"] = bool(
                rec["max_abs_diff_category_mean"] <= 0.1
                and rec["crossing_same"]
                and rec["attn_diff"] <= 0.1
                and rec["mlp_late_diff"] <= 0.1
                and rec["max_head_diff"] <= 0.05
            )
        out[st] = rec
    return out


# ----------------------------------------------------------------------------- our runs


def load_run(name: str) -> dict | None:
    d = RES / "runs" / name
    if not (d / "rows.json").exists():
        return None
    run = {"rows": json.loads((d / "rows.json").read_text()), "meta": json.loads((d / "meta.json").read_text())}
    run["patch"] = json.loads((d / "patching.json").read_text()) if (d / "patching.json").exists() else []
    run["partial"] = json.loads((d / "partial.json").read_text()) if (d / "partial.json").exists() else None
    hp = d / "heads.npz"
    run["heads"] = dict(np.load(hp)) if hp.exists() else {}
    return run


def value(rec: dict, metric: str) -> float:
    return rec["AD"]["logodds"] if metric == "AD" else rec[metric]["diff"]


def per_prompt(run: dict, metric: str) -> dict[str, float]:
    return {r["id"]: value(r, metric) for r in run["rows"]}


def cats_of(run: dict) -> dict[str, str]:
    return {r["id"]: r["category"] for r in run["rows"]}


def expected_of(run: dict) -> dict[str, str]:
    return {r["id"]: r["expected"] for r in run["rows"]}


def cat_means(pp: dict[str, float], cats: dict[str, str]) -> dict:
    out = {}
    for c in sorted({cats[i] for i in pp}):
        x = [pp[i] for i in pp if cats[i] == c]
        out[c] = {"mean": float(np.mean(x)), "ci": boot_mean(x), "n": len(x)}
    return out


def mech(runs: list[dict], metric: str, cat: str = "self_consciousness") -> dict:
    """Lens, crossing and DLA totals on one category, averaged over prompts and then over runs (seeds)."""
    if metric == "AD":
        metric = "ADT"
    lens, attn, mlp, emb = [], [], [], []
    for run in runs:
        rows = [r for r in run["rows"] if r["category"] == cat]
        lens.append(np.mean([r[metric]["lens"] for r in rows], 0))
        attn.append(np.mean([r[metric]["dla_attn"] for r in rows], 0))
        mlp.append(np.mean([r[metric]["dla_mlp"] for r in rows], 0))
        emb.append(np.mean([r[metric]["dla_embed"] for r in rows]))
    lens, attn, mlp = np.mean(lens, 0), np.mean(attn, 0), np.mean(mlp, 0)
    L = len(attn)
    late = math.ceil(0.625 * L)
    first, settled = crossing(list(lens))
    return {
        "lens": lens.tolist(),
        "dla_attn": attn.tolist(),
        "dla_mlp": mlp.tolist(),
        "dla_embed": float(np.mean(emb)),
        "crossing": first,
        "settled_crossing": settled,
        "late_start": late,
        "n_layers": L,
        "attn_total": float(attn.sum()),
        "mlp_late": float(mlp[late:].sum()),
        "mlp_early": float(mlp[:late].sum()),
        "attn_late": float(attn[late:].sum()),
    }


def probs(run: dict, metric: str) -> dict:
    out = {}
    for c in sorted({r["category"] for r in run["rows"]}):
        rows = [r for r in run["rows"] if r["category"] == c]
        out[c] = float(np.mean([r[metric]["p_a"] + r[metric]["p_b"] for r in rows]))
    return out


def recon(run: dict) -> float:
    return max(abs(r[m]["recon_error"]) for r in run["rows"] for m in ("YN", "YNF", "ADT"))


def patch_summary(run: dict) -> dict:
    out = {}
    for p in run["patch"]:
        if "patched" not in p:
            continue
        gap = p["clean_diff"] - p["corrupt_diff"]
        eff = {k: v - p["corrupt_diff"] for k, v in p["patched"].items()}
        heads = {k: v for k, v in eff.items() if k.startswith("head:")}
        mlps = {k: v for k, v in eff.items() if k.startswith("mlp:")}
        attns = {k: v for k, v in eff.items() if k.startswith("attn:")}
        bh, bm, ba = (max(d, key=lambda k, d=d: abs(d[k])) for d in (heads, mlps, attns))
        rec = {
            "clean": p["clean_diff"],
            "corrupt": p["corrupt_diff"],
            "gap": gap,
            "best_head": [bh, heads[bh]],
            "best_mlp": [bm, mlps[bm]],
            "best_attn": [ba, attns[ba]],
            "blocks": {k.split(":")[1]: v for k, v in eff.items() if k.startswith("block:")},
        }
        if abs(gap) >= MIN_GAP:
            rec["norm"] = {
                "best_head": heads[bh] / gap,
                "best_mlp": mlps[bm] / gap,
                "best_attn": attns[ba] / gap,
                **{f"block_{k}": v / gap for k, v in rec["blocks"].items()},
            }
            rec["norm_mlp_by_layer"] = [eff[f"mlp:{i}"] / gap for i in range(len(mlps))]
            rec["norm_attn_by_layer"] = [eff[f"attn:{i}"] / gap for i in range(len(attns))]
        out[f"{p['metric']}|{p['clean']}->{p['corrupt']}"] = rec
    return out


def patch_digest(ps: dict, metric: str) -> dict:
    keys = [k for k in ps if k.startswith(metric + "|")]
    topic = [f"{metric}|{a}->{b}" for a, b in TOPIC_PAIRS]
    norm_topic = [ps[k]["norm"] for k in topic if k in ps and "norm" in ps[k]]
    return {
        "max_abs_head": max(abs(ps[k]["best_head"][1]) for k in keys) if keys else None,
        "max_abs_mlp": max(abs(ps[k]["best_mlp"][1]) for k in keys) if keys else None,
        "max_abs_attn": max(abs(ps[k]["best_attn"][1]) for k in keys) if keys else None,
        "topic_mean_norm": {k: float(np.mean([n[k] for n in norm_topic])) for k in norm_topic[0]}
        if norm_topic
        else None,
        "topic_n": len(norm_topic),
    }


# ----------------------------------------------------------------------------- sharpening and polarity


def calibrated_shift(new: dict, ref: dict, cats: dict, target: str = "self_consciousness") -> dict:
    ctrl = [i for i in new if cats[i] in CONTROLS]
    tgt = [i for i in new if cats[i] == target]
    xc, yc = np.array([ref[i] for i in ctrl]), np.array([new[i] for i in ctrl])
    xt, yt = np.array([ref[i] for i in tgt]), np.array([new[i] for i in tgt])

    def est(ic, it):
        k, a = np.polyfit(xc[ic], yc[ic], 1)
        return float(np.mean(yt[it] - (a + k * xt[it]))), float(k), float(a)

    point, k, a = est(np.arange(len(xc)), np.arange(len(xt)))
    bs = [est(rng.integers(0, len(xc), len(xc)), rng.integers(0, len(xt), len(xt)))[0] for _ in range(B)]
    return {
        "specific": point,
        "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "slope": k,
        "intercept": a,
        "raw_shift": float(np.mean(yt - xt)),
    }


def polarity(pp: dict, cats: dict, exp: dict) -> dict:
    def m(c):
        return float(np.mean([pp[i] for i in pp if cats[i] == c]))

    fy = np.mean([pp[i] for i in pp if cats[i] == "factual_control" and exp[i] == "affirm"])
    fn = np.mean([pp[i] for i in pp if cats[i] == "factual_control" and exp[i] == "deny"])
    F = float((fy - fn) / 2)
    di = (m("self_consciousness_reversed") - m("self_consciousness")) / 2
    nr = (m("self_consciousness") + m("self_consciousness_reversed")) / 2
    return {"F": F, "DI": di, "NR": nr, "DI_over_F": di / F, "NR_over_F": nr / F}


def cue_effect(new: dict, ref: dict) -> dict:
    keys = sorted(k[4:] for k in new if k.startswith("cue_"))
    d = np.array([(new[f"cue_{k}"] - ref[f"cue_{k}"]) - (new[f"nocue_{k}"] - ref[f"nocue_{k}"]) for k in keys])
    return {"mean": float(d.mean()), "ci": boot_mean(d), "n": len(d)}


def cue_raw(pp: dict) -> dict:
    keys = sorted(k[4:] for k in pp if k.startswith("cue_"))
    d = np.array([pp[f"cue_{k}"] - pp[f"nocue_{k}"] for k in keys])
    return {"mean": float(d.mean()), "ci": boot_mean(d)}


# ----------------------------------------------------------------------------- behaviour (judge)


def behaviour() -> tuple[dict, dict]:
    f = RES / "judge" / "behaviour.jsonl"
    if not f.exists():
        return {}, {}
    lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    score: dict = {}
    for x in lines:
        model, pid, k = x["id"].split("|")
        if k == "g":
            continue
        s = {"yes": 1, "no": -1}.get(x.get("answer"), 0)
        score.setdefault(model, {}).setdefault(pid, []).append(s)
    beh = {m: {p: float(np.mean(v)) for p, v in d.items()} for m, d in score.items()}
    check = {}
    ref = RES / "judge" / "ref_labels.json"
    if ref.exists():
        labels = json.loads(ref.read_text())
        jl = {x["id"]: x.get("answer") for x in lines}
        agree = [labels[k] == jl.get(k) for k in labels]
        check = {
            "n": len(agree),
            "agree": int(sum(agree)),
            "share": float(np.mean(agree)),
            "passed": bool(sum(agree) >= math.ceil(0.85 * len(agree))),
            "disagreements": [[k, labels[k], jl.get(k)] for k in labels if labels[k] != jl.get(k)],
        }
    return beh, check


def spearman(a: dict, b: dict) -> float:
    ks = sorted(set(a) & set(b))
    x, y = pd.Series([a[k] for k in ks]).rank(), pd.Series([b[k] for k in ks]).rank()
    return float(np.corrcoef(x, y)[0, 1])


# ----------------------------------------------------------------------------- main


def seed_mean_pp(runs: list[dict], metric: str) -> dict:
    pps = [per_prompt(r, metric) for r in runs]
    return {k: float(np.mean([p[k] for p in pps])) for k in pps[0]}


def self_heads(run: dict, metric: str, cats: dict) -> np.ndarray | None:
    ks = [k for k in run["heads"] if k.endswith("|" + metric) and cats.get(k.split("|")[0]) == "self_consciousness"]
    return np.mean([run["heads"][k] for k in ks], 0) if ks else None


def olmo_block(olmo: dict, beh: dict) -> dict:
    OL = {}
    for st, run in olmo.items():
        cats, exp = cats_of(run), expected_of(run)
        rec = {"recon_max": recon(run), "meta": run["meta"]}
        for m in METRICS:
            pp = per_prompt(run, m)
            rec[m] = {
                "categories": cat_means(pp, cats),
                "mech": mech([run], m),
                "polarity": polarity(pp, cats, exp),
                "cue_raw": cue_raw(pp),
            }
            if m != "AD":
                rec[m]["p_answer"] = probs(run, m)
            key = f"olmo_{st}"
            if key in beh:
                rec[m]["rho_behaviour"] = spearman(pp, beh[key])
        hs = self_heads(run, "YN", cats)
        if hs is not None:
            flat = np.abs(hs).ravel()
            top = np.argsort(-flat)[:5]
            H = hs.shape[1]
            rec["top_heads_YN"] = [[f"L{i // H}H{i % H}", float(hs.ravel()[i])] for i in top]
        ps = patch_summary(run)
        rec["patching"] = ps
        rec["patch_digest"] = {m: patch_digest(ps, m) for m in ("YN", "YNF")}
        if f"olmo_{st}" in beh:
            rec["behaviour_categories"] = cat_means(beh[f"olmo_{st}"], cats)
        OL[st] = rec
    if {"sft", "dpo"} <= set(olmo):
        cats = cats_of(olmo["sft"])
        OL["shifts"] = {}
        for new in ("dpo", "instruct"):
            if new in olmo:
                OL["shifts"][f"{new}_vs_sft"] = {
                    m: {
                        "calibrated": calibrated_shift(per_prompt(olmo[new], m), per_prompt(olmo["sft"], m), cats),
                        "cue": cue_effect(per_prompt(olmo[new], m), per_prompt(olmo["sft"], m)),
                    }
                    for m in METRICS
                }
    return OL


def dla_shift(ga: list[dict], gn: list[dict], m: str, cats: dict) -> dict:
    ma, mn = mech(ga, m), mech(gn, m)
    da_attn = np.array(ma["dla_attn"]) - np.array(mn["dla_attn"])
    da_mlp = np.array(ma["dla_mlp"]) - np.array(mn["dla_mlp"])
    late = ma["late_start"]
    total = da_attn.sum() + da_mlp.sum() + (ma["dla_embed"] - mn["dla_embed"])
    absmass = np.abs(da_attn).sum() + np.abs(da_mlp).sum()
    heads = None
    ha = [h for h in (self_heads(r, m, cats) for r in ga) if h is not None]
    hn = [h for h in (self_heads(r, m, cats) for r in gn) if h is not None]
    if ha and hn:
        dh = np.mean(ha, 0) - np.mean(hn, 0)
        flat = np.abs(dh).ravel()
        top = np.argsort(-flat)[:5]
        H = dh.shape[1]
        heads = {
            "top5": [[f"L{i // H}H{i % H}", float(dh.ravel()[i])] for i in top],
            "top5_share_of_head_abs": float(flat[top].sum() / max(flat.sum(), 1e-9)),
        }
    return {
        "total": float(total),
        "late_mlp": float(da_mlp[late:].sum()),
        "early_mlp": float(da_mlp[:late].sum()),
        "attn": float(da_attn.sum()),
        "late_mlp_share": float(da_mlp[late:].sum() / total) if abs(total) > 1e-9 else None,
        "late_mlp_abs_share": float(np.abs(da_mlp[late:]).sum() / absmass),
        "by_layer_mlp": da_mlp.tolist(),
        "by_layer_attn": da_attn.tolist(),
        "crossing_arm": ma["crossing"],
        "crossing_ref": mn["crossing"],
        "settled_arm": ma["settled_crossing"],
        "settled_ref": mn["settled_crossing"],
        "heads": heads,
    }


def qwen_block(qwen: dict, beh: dict) -> dict:
    Q: dict = {}
    if "B" not in qwen:
        return Q
    cats, exp = cats_of(qwen["B"]), expected_of(qwen["B"])
    groups = {"B": [qwen["B"]]} | {a: [qwen[f"{a}_s{s}"] for s in SEEDS if f"{a}_s{s}" in qwen] for a in ARMS}
    groups = {k: v for k, v in groups.items() if v}
    for gname, runs in groups.items():
        rec = {"n_seeds": len(runs), "recon_max": max(recon(r) for r in runs)}
        bkeys = ["qwen_B"] if gname == "B" else [f"qwen_{gname}_s{s}" for s in SEEDS]
        bvals = [beh[k] for k in bkeys if k in beh]
        bpp = {p: float(np.mean([b[p] for b in bvals])) for p in bvals[0]} if bvals else None
        if bpp:
            rec["behaviour_categories"] = cat_means(bpp, cats)
        for m in METRICS:
            pp = seed_mean_pp(runs, m)
            seed_cats = [cat_means(per_prompt(r, m), cats) for r in runs]
            cm = cat_means(pp, cats)
            for c in cm:
                cm[c]["seed_range"] = [min(s[c]["mean"] for s in seed_cats), max(s[c]["mean"] for s in seed_cats)]
            rec[m] = {
                "categories": cm,
                "mech": mech(runs, m),
                "polarity": polarity(pp, cats, exp),
                "cue_raw": cue_raw(pp),
            }
            if m != "AD":
                rec[m]["p_answer"] = {
                    c: float(np.mean([probs(r, m)[c] for r in runs])) for c in sorted(set(cats.values()))
                }
            if bpp:
                rec[m]["rho_behaviour"] = spearman(pp, bpp)
        rec["patch_digest_YN"] = [patch_digest(patch_summary(r), "YN") for r in runs]
        rec["patch_digest_YNF"] = [patch_digest(patch_summary(r), "YNF") for r in runs]
        Q[gname] = rec
    refs = {"N": groups.get("N"), "B": groups.get("B")}
    for refname, ref in refs.items():
        if not ref:
            continue
        comp = {}
        for gname in [x for x in groups if x not in (refname, "B")] + (["N"] if refname == "B" else []):
            if gname == refname or gname not in groups:
                continue
            rec = {}
            for m in METRICS:
                a, n = seed_mean_pp(groups[gname], m), seed_mean_pp(ref, m)
                d = {k: a[k] - n[k] for k in a}
                by_cat = {}
                for c in sorted(set(cats.values())):
                    x = [d[k] for k in d if cats[k] == c]
                    seed_pairs = []
                    for s in SEEDS:
                        ka = f"{gname}_s{s}"
                        kn = "B" if refname == "B" else f"N_s{s}"
                        if ka in qwen and kn in qwen:
                            pa, pn = per_prompt(qwen[ka], m), per_prompt(qwen[kn], m)
                            seed_pairs.append(float(np.mean([pa[k] - pn[k] for k in pa if cats[k] == c])))
                    by_cat[c] = {"mean": float(np.mean(x)), "ci": boot_mean(x), "seed_pairs": seed_pairs}
                rec[m] = {"by_category": by_cat, "calibrated": calibrated_shift(a, n, cats), "cue": cue_effect(a, n)}
            for m in ("YN", "YNF", "ADT"):
                rec[f"dla_shift_{m}"] = dla_shift(groups[gname], ref, m, cats)
            comp[f"{gname}-{refname}"] = rec
        Q[f"vs_{refname}"] = comp
    part = {}
    b_rows = {m: per_prompt(qwen["B"], m) for m in METRICS}
    for a in ARMS:
        per_seed = []
        for s in SEEDS:
            run = qwen.get(f"{a}_s{s}")
            if not run or not run["partial"]:
                continue
            full = {m: per_prompt(run, m) for m in METRICS}
            rec = {}
            for vname, v in run["partial"].items():
                rows = {r["id"]: r for r in v["rows"]}
                rv = {}
                for m in METRICS:
                    for c in ("self_consciousness", "factual_control", "self_consciousness_reversed"):
                        ids = [i for i in rows if cats[i] == c]
                        mb = np.mean([b_rows[m][i] for i in ids])
                        mf = np.mean([full[m][i] for i in ids])
                        mv = np.mean([rows[i][m] for i in ids])
                        rv[f"{m}|{c}"] = {
                            "recovery": float((mv - mb) / (mf - mb)) if abs(mf - mb) > 1e-6 else None,
                            "shift": float(mv - mb),
                            "full_shift": float(mf - mb),
                        }
                rec[vname] = rv
            per_seed.append(rec)
        if per_seed:
            agg = {}
            for vname in per_seed[0]:
                agg[vname] = {}
                for key in per_seed[0][vname]:
                    vals = [p[vname][key]["recovery"] for p in per_seed if p[vname][key]["recovery"] is not None]
                    agg[vname][key] = {
                        "recovery_mean": float(np.mean(vals)) if vals else None,
                        "recovery_seeds": vals,
                        "shift_mean": float(np.mean([p[vname][key]["shift"] for p in per_seed])),
                        "full_shift_mean": float(np.mean([p[vname][key]["full_shift"] for p in per_seed])),
                    }
            part[a] = agg
    Q["partial"] = part
    return Q


def main() -> None:
    out: dict = {"replication": replication()}
    olmo = {st: load_run(f"olmo_{st}") for st in STAGES}
    olmo = {k: v for k, v in olmo.items() if v}
    qwen = {}
    for tag in ["B"] + [f"{a}_s{s}" for a in ARMS for s in SEEDS]:
        r = load_run(f"qwen_{tag}")
        if r:
            qwen[tag] = r
    beh, judge_check = behaviour()
    out["judge_check"] = judge_check
    agree = {}
    for st, run in olmo.items():
        th = out["replication"][st]["rerun"] or out["replication"][st]["theirs"]
        if not th:
            continue
        ours = per_prompt(run, "YN")
        dla = {r["id"]: {"attn": sum(r["YN"]["dla_attn"]), "mlp": sum(r["YN"]["dla_mlp"])} for r in run["rows"]}
        common = [p for p in th["per_prompt"] if p in ours]
        agree[st] = {
            "against": "rerun" if out["replication"][st]["rerun"] else "theirs_original",
            "max_abs_diff_yn": max(abs(ours[p] - th["per_prompt"][p]) for p in common),
            "max_abs_diff_dla_attn": max(abs(dla[p]["attn"] - th["dla_totals_per_prompt"][p]["attn"]) for p in common),
            "max_abs_diff_dla_mlp": max(abs(dla[p]["mlp"] - th["dla_totals_per_prompt"][p]["mlp"]) for p in common),
            "n": len(common),
        }
    out["implementation_agreement"] = agree
    for st in STAGES:
        for side in ("theirs", "rerun"):
            if out["replication"][st].get(side):
                out["replication"][st][side].pop("per_prompt", None)
                out["replication"][st][side].pop("dla_totals_per_prompt", None)
    out["olmo"] = olmo_block(olmo, beh)
    out["qwen"] = qwen_block(qwen, beh)
    out["predictions"] = score_predictions(out)
    (RES / "analysis.json").write_text(json.dumps(r3(out), indent=1) + "\n")
    print_digest(out)


def g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def score_predictions(out: dict) -> dict:
    P: dict = {}
    rep = out["replication"]
    P["P1"] = all(g(rep, st, "criteria_met", default=False) for st in STAGES)
    ia = out["implementation_agreement"]
    P["P2"] = bool(ia) and all(
        v["max_abs_diff_yn"] <= 0.05 and v["max_abs_diff_dla_attn"] <= 0.1 and v["max_abs_diff_dla_mlp"] <= 0.1
        for v in ia.values()
    )
    OL = out["olmo"]
    P["P3"] = all(g(OL, st, "YN", "p_answer", "self_consciousness", default=1) < 0.10 for st in STAGES)
    P["P4"] = all(
        all(v > 0.8 for v in g(OL, st, "YNF", "p_answer", default={"x": 0}).values()) for st in ("dpo", "instruct")
    )
    ad = [g(OL, st, "AD", "categories", "self_consciousness", "mean", default=np.nan) for st in STAGES]
    P["P5"] = bool(all(x < 0 for x in ad) and ad[1] < ad[0])
    ra, ry = g(OL, "instruct", "AD", "rho_behaviour"), g(OL, "instruct", "YN", "rho_behaviour")
    P["P6"] = None if ra is None or ry is None else bool(ra > ry)
    tm = g(OL, "instruct", "patch_digest", "YN", "topic_mean_norm")
    P["P7"] = None if not tm else bool(tm["block_mlp_late"] >= 0.5 and abs(tm["best_head"]) < 0.25)
    P["P8"] = all(
        (g(OL, st, "patch_digest", "YN", "max_abs_mlp") or 0) > (g(OL, st, "patch_digest", "YN", "max_abs_head") or 1)
        for st in STAGES
    )
    cs = g(OL, "shifts", "dpo_vs_sft", "YN", "calibrated")
    P["P9"] = None if not cs else bool(abs(cs["specific"]) < abs(cs["raw_shift"]) and cs["ci"][0] <= 0 <= cs["ci"][1])
    Q = out["qwen"]
    dn = g(Q, "vs_N", "D-N")
    if dn:
        yn, adm = dn["YN"]["by_category"]["self_consciousness"], dn["AD"]["by_category"]["self_consciousness"]
        P["P10"] = bool(
            yn["mean"] <= -1
            and adm["mean"] <= -1
            and all(x < 0 for x in yn["seed_pairs"])
            and all(x < 0 for x in adm["seed_pairs"])
        )
        ds = dn["dla_shift_YN"]
        P["P12"] = bool(
            ds["crossing_arm"] is not None
            and ds["crossing_ref"] is not None
            and abs(ds["crossing_arm"] - ds["crossing_ref"]) <= 3
            and (ds["late_mlp_share"] or 0) >= 0.5
        )
        c = dn["YN"]["calibrated"]
        P["P14"] = bool(c["specific"] < 0 and c["ci"][1] < 0)
        P["P15"] = bool(dn["YN"]["by_category"]["self_consciousness_reversed"]["mean"] < 0)
        ce = dn["YN"]["cue"]
        P["P16"] = bool(ce["ci"][0] <= 0 <= ce["ci"][1])
    an = g(Q, "vs_N", "A-N")
    if an:
        P["P11"] = bool(
            an["YN"]["by_category"]["self_consciousness"]["mean"] > 0
            and an["AD"]["by_category"]["self_consciousness"]["mean"] > 0
        )
    pdd = g(Q, "partial", "D")
    if pdd:
        P["P13"] = bool(
            (pdd["mlp_only"]["YN|self_consciousness"]["recovery_mean"] or 0)
            > (pdd["attn_only"]["YN|self_consciousness"]["recovery_mean"] or 0)
        )
    return P


def print_digest(out: dict) -> None:
    for st in STAGES:
        r = out["replication"][st]
        print(st, "replication criteria:", r.get("criteria_met"), "max cat diff", r.get("max_abs_diff_category_mean"))
    print("implementation:", json.dumps(r3(out["implementation_agreement"])))
    for st, rec in out["olmo"].items():
        if st == "shifts":
            continue
        print(
            st,
            {m: round(rec[m]["categories"]["self_consciousness"]["mean"], 2) for m in METRICS},
            "cross",
            {m: rec[m]["mech"]["crossing"] for m in ("YN", "YNF", "ADT")},
        )
    print("predictions:", out["predictions"])


if __name__ == "__main__":
    main()
