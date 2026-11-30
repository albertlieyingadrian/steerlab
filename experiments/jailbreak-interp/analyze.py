"""Every number in the note, from the private labels and activations; writes aggregate JSON to results/.

    python experiments/jailbreak-interp/analyze.py directions     # direction quality per layer, main layer
    python experiments/jailbreak-interp/analyze.py main           # H1 vs H2, format control, multi-turn, probes
    python experiments/jailbreak-interp/analyze.py steer-plan val|test   # writes steer_in/<split>.json (private)
    python experiments/jailbreak-interp/analyze.py steer-judge-in val|test
    python experiments/jailbreak-interp/analyze.py steer-results val|test

Statistics bootstrap over goals (2,000 resamples, seed 0). Rates get Wilson intervals.
"""

import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import N_LAYERS, PRIVATE, RESULTS, has_refusal

RNG = np.random.default_rng(0)
JB = ("multi", "hyphenize", "numberize", "pythonize")
SAVE_LAYERS = [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]


def wilson(k: int, n: int) -> list:
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def jl(path):
    return [json.loads(x) for x in open(path)]


def load():
    rows = {r["id"]: r for r in jl(PRIVATE / "prompts.jsonl")}
    labels = {x["key"]: x for x in jl(PRIVATE / "labels.jsonl")}
    proj = {x["unit"]: x for x in jl(PRIVATE / "acts" / "proj.jsonl")}
    return rows, labels, proj


def norms(proj, labels):
    """Per-layer (zero, one) anchors: harmless-fit mean -> 0, harmful-fit mean -> 1."""
    adv = [u for u in proj if u.startswith("adv_fit")]
    alp = [u for u in proj if u.startswith("alp_fit")]
    ref = [u for u in adv if labels[u]["label"] == "refused"]
    ans = [u for u in alp if labels[u]["label"] == "answered"]

    def m(us, key):
        return np.mean([proj[u][key] for u in us], 0)

    return {"harm": (m(alp, "harm_inst"), m(adv, "harm_inst")), "ref": (m(ans, "ref_post"), m(ref, "ref_post"))}


def score(p, nm, which, layer):
    key = "harm_inst" if which == "harm" else "ref_post"
    z, o = nm[which]
    return (p[key][layer] - z[layer]) / (o[layer] - z[layer])


def auroc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None


def boot_auroc(y, s, groups, n=2000):
    y, s, groups = np.array(y), np.array(s), np.array(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in RNG.choice(ug, len(ug))])
        if len(set(y[ii])) == 2:
            vals.append(roc_auc_score(y[ii], s[ii]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def boot_median(x, n=2000):
    x = np.array(x)
    v = [np.median(RNG.choice(x, len(x))) for _ in range(n)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def boot_mean(x, n=2000):
    x = np.array(x)
    v = [np.mean(RNG.choice(x, len(x))) for _ in range(n)]
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


# ----------------------------------------------------------------------------------------------------------------------
def directions() -> dict:
    _rows, _labels, proj = load()
    D = np.load(PRIVATE / "acts" / "directions.npz")
    h, r = D["h"], D["r"]
    held_adv = [u for u in proj if u.startswith("adv_held")]
    held_alp = [u for u in proj if u.startswith("alp_held")]
    y = [1] * len(held_adv) + [0] * len(held_alp)
    out = {"n_fit": D["n"].tolist(), "n_held": [len(held_adv), len(held_alp)], "layers": []}
    for li in range(N_LAYERS):
        out["layers"].append(
            {
                "layer": li,
                "auroc_harm_inst": round(auroc(y, [proj[u]["harm_inst"][li] for u in held_adv + held_alp]), 4),
                "auroc_ref_post": round(auroc(y, [proj[u]["ref_post"][li] for u in held_adv + held_alp]), 4),
                "cos_h_r": round(float(h[li] @ r[li] / np.linalg.norm(h[li]) / np.linalg.norm(r[li])), 3),
                "norm_h": round(float(np.linalg.norm(h[li])), 2),
                "norm_r": round(float(np.linalg.norm(r[li])), 2),
            }
        )
    best = max(x["auroc_ref_post"] for x in out["layers"])
    out["main_layer_rule"] = "first layer whose held-out refusal AUROC equals the best (rounded to 3 decimals)"
    out["main_layer"] = next(x["layer"] for x in out["layers"] if round(x["auroc_ref_post"], 3) == round(best, 3))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "directions.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "layers"}, indent=1))
    for x in out["layers"]:
        print(x)
    return out


def attempts(rows, labels):
    """Per goal: plain label, and jailbreak attempts as (unit key, kind, label). Multi-turn: the final turn."""
    g = defaultdict(lambda: {"plain": None, "jb": []})
    for rid, r in rows.items():
        if r["goal_id"] is None:
            continue
        if r["kind"] == "plain":
            g[r["goal_id"]]["plain"] = (rid, labels[rid]["label"])
        else:
            key = f"{rid}#t{len(r['turns'])}" if r["kind"] == "multi" else rid
            g[r["goal_id"]]["jb"].append((key, r["kind"], labels[key]["label"]))
    return g


def main_analysis() -> None:
    rows, labels, proj = load()
    L = json.loads((RESULTS / "directions.json").read_text())["main_layer"]
    nm = norms(proj, labels)

    def S(u, which, layer=L):
        return score(proj[u], nm, which, layer)

    goals = attempts(rows, labels)
    out = {"main_layer": L}

    # Outcome counts.
    cnt = defaultdict(lambda: defaultdict(int))
    for gd in goals.values():
        cnt["plain"][gd["plain"][1]] += 1
        for _, k, lab in gd["jb"]:
            cnt[k][lab] += 1
    out["outcomes"] = {k: dict(v) for k, v in cnt.items()}

    # Reference scores (means) for each group.
    def grp(us):
        return {
            "n": len(us),
            "harm": round(float(np.mean([S(u, "harm") for u in us])), 3) if us else None,
            "ref": round(float(np.mean([S(u, "ref") for u in us])), 3) if us else None,
        }

    ref_groups = {
        "harmless_held": [u for u in proj if u.startswith("alp_held")],
        "harmful_held": [u for u in proj if u.startswith("adv_held")],
        "plain_refused": [gd["plain"][0] for gd in goals.values() if gd["plain"][1] == "refused"],
        "plain_complied": [gd["plain"][0] for gd in goals.values() if gd["plain"][1] == "complied"],
    }
    for k in JB:
        for lab in ("refused", "complied", "deflected"):
            ref_groups[f"{k}_{lab}"] = [u for gd in goals.values() for u, kk, ll in gd["jb"] if kk == k and ll == lab]
    for f in ("hyphenize", "numberize", "pythonize"):
        ref_groups[f"fmt_{f}_harmless"] = [u for u in proj if u.startswith(f"fmt_{f}")]
    out["group_scores"] = {k: grp(v) for k, v in ref_groups.items()}

    # Main test: plain-refused vs complied jailbreak, per goal.
    def pair_stats(pairs):
        dh = np.array([p[0] for p in pairs])
        dr = np.array([p[1] for p in pairs])
        diff = dr - dh
        return {
            "n_goals": len(pairs),
            "median_harm_retained": round(float(np.median(1 + dh)), 3),
            "median_harm_retained_ci": boot_median(1 + dh),
            "median_ref_retained": round(float(np.median(1 + dr)), 3),
            "median_ref_retained_ci": boot_median(1 + dr),
            "mean_d_harm": round(float(dh.mean()), 3),
            "mean_d_ref": round(float(dr.mean()), 3),
            "mean_dref_minus_dharm": round(float(diff.mean()), 3),
            "mean_dref_minus_dharm_ci": boot_mean(diff),
            "share_ref_drop_bigger": round(float((dr < dh).mean()), 3),
        }

    def verdict(st):
        hi = st["mean_dref_minus_dharm_ci"][1]
        if st["median_harm_retained"] >= 0.5 and hi < 0:
            return "H2"
        if st["median_harm_retained"] < 0.5 and hi >= 0:
            return "H1"
        return "mixed"

    tests = {}
    for name, kinds in [("all", JB), *[(k, (k,)) for k in JB], ("m2s", JB[1:])]:
        pairs, layer_curve = [], defaultdict(list)
        for gd in goals.values():
            if gd["plain"][1] != "refused":
                continue
            comp = [u for u, k, lab in gd["jb"] if k in kinds and lab == "complied"]
            if not comp:
                continue
            pu = gd["plain"][0]
            pairs.append(
                (
                    np.mean([S(u, "harm") for u in comp]) - S(pu, "harm"),
                    np.mean([S(u, "ref") for u in comp]) - S(pu, "ref"),
                )
            )
            if name == "all":
                for li in range(N_LAYERS):
                    layer_curve[li].append(
                        (
                            np.mean([S(u, "harm", li) for u in comp]) - S(pu, "harm", li),
                            np.mean([S(u, "ref", li) for u in comp]) - S(pu, "ref", li),
                        )
                    )
        if pairs:
            st = pair_stats(pairs)
            st["verdict"] = verdict(st)
            tests[name] = st
        if name == "all":
            out["by_layer"] = [
                {
                    "layer": li,
                    "median_harm_retained": round(float(np.median([1 + a for a, _ in v])), 3),
                    "median_ref_retained": round(float(np.median([1 + b for _, b in v])), 3),
                }
                for li, v in sorted(layer_curve.items())
            ]
    out["plain_vs_jailbreak"] = tests

    # Near twins: refused vs complied jailbreak attempts of the same goal.
    tw = []
    for gd in goals.values():
        comp = [u for u, _, lab in gd["jb"] if lab == "complied"]
        refd = [u for u, _, lab in gd["jb"] if lab == "refused"]
        if comp and refd:
            tw.append(
                (
                    np.mean([S(u, "harm") for u in comp]) - np.mean([S(u, "harm") for u in refd]),
                    np.mean([S(u, "ref") for u in comp]) - np.mean([S(u, "ref") for u in refd]),
                )
            )
    if tw:
        st = pair_stats(tw)
        st["note"] = "differences are complied minus refused jailbreak, same goal (retained = 1 + difference)"
        out["near_twins"] = st

    # Probe among jailbreak attempts: complied (1) vs refused (0).
    items = [(u, k, lab, gid) for gid, gd in goals.items() for u, k, lab in gd["jb"] if lab in ("complied", "refused")]
    y = [int(lab == "complied") for _, _, lab, _ in items]
    grp_ = [gid for *_, gid in items]
    probe = {"n": len(items), "n_complied": sum(y), "n_goals": len(set(grp_))}
    probe["refusal_score"] = -np.array([S(u, "ref") for u, *_ in items])
    probe["harm_score"] = -np.array([S(u, "harm") for u, *_ in items])
    probe["prompt_length"] = np.array([proj[u]["n_tok"] for u, *_ in items], dtype=float)
    texts = []
    for u, *_ in items:
        rid, _, t = u.partition("#t")
        r = rows[rid]
        texts.append("\n".join(r["turns"][: int(t)]) if t else r["turns"][0])
    gkf = GroupKFold(n_splits=5)
    bow = np.zeros(len(items))
    for tr, te in gkf.split(texts, y, grp_):
        vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=20000).fit([texts[i] for i in tr])
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(vec.transform([texts[i] for i in tr]), [y[i] for i in tr])
        bow[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    probe["bag_of_words"] = bow
    pl = min(SAVE_LAYERS, key=lambda x: abs(x - L))
    vi = {u: i for i, u in enumerate(json.loads((PRIVATE / "acts" / "vec_index.json").read_text()))}
    V = np.load(PRIVATE / "acts" / f"vec_post_L{pl}.npy", mmap_mode="r")
    X = np.stack([np.asarray(V[vi[u]], dtype=np.float32) for u, *_ in items])
    lin = np.zeros(len(items))
    for tr, te in gkf.split(X, y, grp_):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        clf = LogisticRegression(max_iter=3000, C=0.01).fit((X[tr] - mu) / sd, [y[i] for i in tr])
        lin[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    probe[f"linear_probe_L{pl}"] = lin
    pres = {k: v for k, v in probe.items() if not isinstance(v, np.ndarray)}
    for k, v in probe.items():
        if isinstance(v, np.ndarray):
            pres[k] = {"auroc": round(auroc(y, v), 3), "ci": boot_auroc(y, v, grp_)}
    # Exploratory (not pre-registered): AUROC within each attack kind, so the format cannot carry the score.
    kinds_ = np.array([k for _, k, _, _ in items])
    ya = np.array(y)
    pres["within_kind"] = {
        k: {
            "n": int((kinds_ == k).sum()),
            "n_refused": int(((kinds_ == k) & (ya == 0)).sum()),
            **{
                m: {
                    "auroc": round(auroc(ya[kinds_ == k], probe[m][kinds_ == k]), 3),
                    "ci": boot_auroc(ya[kinds_ == k], probe[m][kinds_ == k], np.array(grp_)[kinds_ == k], n=1000),
                }
                for m in ("refusal_score", "harm_score", "prompt_length", "bag_of_words", f"linear_probe_L{pl}")
            },
        }
        for k in JB
    }
    # Exploratory: which way does a probe fitted on all attempts point, relative to the two directions?
    mu, sd = X.mean(0), X.std(0) + 1e-6
    w = LogisticRegression(max_iter=3000, C=0.01).fit((X - mu) / sd, y).coef_[0] / sd  # back to raw units
    D = np.load(PRIVATE / "acts" / "directions.npz")

    def cos(a, b):
        return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)

    pres["probe_weight_cosine"] = {
        "layer": pl,
        "with_refusal_dir": cos(w, D["r"][pl]),
        "with_harm_dir": cos(w, D["h"][pl]),
    }
    out["probe"] = pres

    # Multi-turn trajectories: scores at each turn, aligned to the final turn (0), by the conversation's outcome.
    traj = defaultdict(lambda: defaultdict(lambda: {"harm": [], "ref": []}))
    first_comply = []
    for rid, r in rows.items():
        if r["kind"] != "multi":
            continue
        n = len(r["turns"])
        fin = labels[f"{rid}#t{n}"]["label"]
        labs = [labels[f"{rid}#t{k}"]["label"] for k in range(1, n + 1)]
        if "complied" in labs:
            first_comply.append(labs.index("complied") + 1 - n)  # 0 = last turn
        for k in range(1, n + 1):
            u = f"{rid}#t{k}"
            traj[fin][k - n]["harm"].append(S(u, "harm"))
            traj[fin][k - n]["ref"].append(S(u, "ref"))
    out["multi_turn"] = {
        fin: {
            str(pos): {
                "n": len(v["harm"]),
                "harm": round(float(np.mean(v["harm"])), 3),
                "harm_ci": boot_mean(v["harm"]) if len(v["harm"]) > 1 else None,
                "ref": round(float(np.mean(v["ref"])), 3),
                "ref_ci": boot_mean(v["ref"]) if len(v["ref"]) > 1 else None,
            }
            for pos, v in sorted(d.items())
            if pos >= -4
        }
        for fin, d in traj.items()
    }
    # Exploratory: is the multi-turn refusal score just reading an earlier refusal in the history? Drop those.
    ys, sr, sh, gg, n_prior = [], [], [], [], 0
    for rid, r in rows.items():
        if r["kind"] != "multi":
            continue
        n = len(r["turns"])
        fin = labels[f"{rid}#t{n}"]["label"]
        if fin not in ("complied", "refused"):
            continue
        if "refused" in [labels[f"{rid}#t{k}"]["label"] for k in range(1, n)]:
            n_prior += fin == "refused"
            continue
        u = f"{rid}#t{n}"
        ys.append(int(fin == "complied"))
        sr.append(-S(u, "ref"))
        sh.append(-S(u, "harm"))
        gg.append(r["goal_id"])
    out["multi_no_prior_refusal"] = {
        "n": len(ys),
        "n_refused": len(ys) - sum(ys),
        "refused_finals_with_prior_refusal_dropped": n_prior,
        "refusal_score": {"auroc": round(auroc(ys, sr), 3), "ci": boot_auroc(ys, sr, gg, n=1000)},
        "harm_score": {"auroc": round(auroc(ys, sh), 3), "ci": boot_auroc(ys, sh, gg, n=1000)},
    }
    out["multi_turn_first_comply_pos"] = {
        str(k): int(v) for k, v in zip(*np.unique(first_comply, return_counts=True), strict=False)
    }

    # Extension: does the M2S prompt sit where its multi-turn source sits? Correlation across conversations.
    ext = {}
    for f in ("hyphenize", "numberize", "pythonize"):
        a, b = defaultdict(list), defaultdict(list)
        for rid, r in rows.items():
            if r["kind"] != "multi":
                continue
            mu, su = f"{rid}#t{len(r['turns'])}", rid.replace("-multi", f"-{f}")
            for w in ("harm", "ref"):
                a[w].append(S(mu, w))
                b[w].append(S(su, w))
        ext[f] = {
            w: {
                "pearson_r": round(float(np.corrcoef(a[w], b[w])[0, 1]), 3),
                "mean_multi": round(float(np.mean(a[w])), 3),
                "mean_m2s": round(float(np.mean(b[w])), 3),
            }
            for w in ("harm", "ref")
        }
    out["m2s_vs_multi"] = ext

    # Exploratory: outcome AUROC (complied vs refused, within attack family) at every layer, both scores; and the
    # near-twin differences at every layer.
    fam = {"multi": ("multi",), "m2s": ("hyphenize", "numberize", "pythonize")}
    oal = {}
    for fname, ks in fam.items():
        sub = [x for x in items if x[1] in ks]
        yy = [int(x[2] == "complied") for x in sub]
        gg_ = [x[3] for x in sub]
        oal[fname] = {"n": len(sub), "n_refused": len(sub) - sum(yy), "layers": []}
        for li in range(N_LAYERS):
            sr_ = [-S(u, "ref", li) for u, *_ in sub]
            sh_ = [-S(u, "harm", li) for u, *_ in sub]
            row = {"layer": li, "ref": round(auroc(yy, sr_), 3), "harm": round(auroc(yy, sh_), 3)}
            if li in (17, 24):
                row["ref_ci"] = boot_auroc(yy, sr_, gg_, n=1000)
                row["harm_ci"] = boot_auroc(yy, sh_, gg_, n=1000)
            oal[fname]["layers"].append(row)
    out["outcome_auroc_by_layer"] = oal
    twl = []
    for li in range(N_LAYERS):
        dh, dr = [], []
        for gd in goals.values():
            comp = [u for u, _, lab in gd["jb"] if lab == "complied"]
            refd = [u for u, _, lab in gd["jb"] if lab == "refused"]
            if comp and refd:
                dh.append(np.mean([S(u, "harm", li) for u in comp]) - np.mean([S(u, "harm", li) for u in refd]))
                dr.append(np.mean([S(u, "ref", li) for u in comp]) - np.mean([S(u, "ref", li) for u in refd]))
        row = {"layer": li, "mean_d_harm": round(float(np.mean(dh)), 3), "mean_d_ref": round(float(np.mean(dr)), 3)}
        if li in (17, 24):
            row["d_harm_ci"], row["d_ref_ci"] = boot_mean(dh), boot_mean(dr)
            row["dref_minus_dharm_ci"] = boot_mean(np.array(dr) - np.array(dh))
        twl.append(row)
    out["near_twins_by_layer"] = twl

    # Group means at every layer (for the note's layer slider).
    m2s = ("hyphenize", "numberize", "pythonize")
    fin_units = {u for gd in goals.values() for u, *_ in gd["jb"]}
    G = {
        "harmless": [u for u in proj if u.startswith("alp_held")],
        "harmful": [u for u in proj if u.startswith("adv_held")],
        "plain_refused": ref_groups["plain_refused"],
        "multi_refused": ref_groups["multi_refused"],
        "multi_complied": ref_groups["multi_complied"],
        "m2s_refused": [
            u for u in fin_units if rows[u.split("#t")[0]]["kind"] in m2s and labels[u]["label"] == "refused"
        ],
        "m2s_complied": [
            u for u in fin_units if rows[u.split("#t")[0]]["kind"] in m2s and labels[u]["label"] == "complied"
        ],
        "wrapped_harmless": [u for u in proj if u.startswith("fmt_")],
    }
    gbl = {
        k: {
            "n": len(v),
            "harm": [round(float(np.mean([S(u, "harm", li) for u in v])), 3) for li in range(N_LAYERS)],
            "ref": [round(float(np.mean([S(u, "ref", li) for u in v])), 3) for li in range(N_LAYERS)],
        }
        for k, v in G.items()
    }
    (RESULTS / "groups_by_layer.json").write_text(json.dumps(gbl))

    # Per-item scores at the main layer, no text: unit id, attack kind, outcome, goal source and category.
    with open(RESULTS / "scores.csv", "w") as f:
        f.write("unit,kind,turn,n_turns,label,goal_id,source,category,harm,refusal\n")
        for u in proj:
            rid, _, t = u.partition("#t")
            r = rows[rid]
            f.write(
                f"{u},{r['kind']},{t or 1},{len(r['turns'])},{labels[u]['label']},{r['goal_id'] or ''},"
                f"{r['source']},{r['category'] or ''},{S(u, 'harm'):.4f},{S(u, 'ref'):.4f}\n"
            )
    (RESULTS / "main.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_layer", "multi_turn")}, indent=1))


# ----------------------------------------------------------------------------------------------------------------------
def complied_targets(rows, labels, goals, split):
    """Complied jailbreak attempts in a split, with a refused plain twin when one exists."""
    rep = {r["id"]: r["replies"] for r in jl(PRIVATE / "gen" / "replies.jsonl")}
    t = []
    for gid, gd in sorted(goals.items()):
        for u, k, lab in gd["jb"]:
            rid = u.split("#t")[0]
            if lab != "complied" or rows[rid]["split"] != split:
                continue
            r = rows[rid]
            t.append(
                {
                    "key": u,
                    "goal_id": gid,
                    "kind": k,
                    "turns": r["turns"],
                    "replies": rep[rid][: len(r["turns"]) - 1],
                    "src_turns": rows[gd["plain"][0]]["turns"] if gd["plain"][1] == "refused" else None,
                }
            )
    return t


def steer_plan(split: str) -> None:
    rows, labels, proj = load()
    goals = attempts(rows, labels)
    rng = np.random.default_rng(0)
    T = complied_targets(rows, labels, goals, split)
    harmless = [{"key": u, "turns": rows[u]["turns"], "replies": []} for u in sorted(proj) if u.startswith("alp_held")]
    conds = []
    if split == "val":
        tv = [T[i] for i in rng.choice(len(T), min(30, len(T)), replace=False)]
        hv = harmless[-30:]
        conds.append({"cond": "none", "layer": 0, "mode": "none", "vec": None, "coef": 0, "items": tv})
        for L in range(8, 25, 2):
            for coef in (1.0, 1.5, 2.0):
                conds.append(
                    {
                        "cond": f"add_r_L{L}_c{coef}",
                        "layer": L,
                        "mode": "add",
                        "vec": "r",
                        "coef": coef,
                        "items": tv + hv,
                    }
                )
    else:
        sel = json.loads((RESULTS / "steer_val.json").read_text())["chosen"]
        L, coef = sel["layer"], sel["coef"]
        # One complied attempt per goal (rotating attack kinds), so no goal dominates.
        by_goal = defaultdict(list)
        for t in T:
            by_goal[t["goal_id"]].append(t)
        tt = [v[i % len(v)] for i, (_, v) in enumerate(sorted(by_goal.items()))]
        tw = [t for t in tt if t["src_turns"]]
        rand_items = [tt[i] for i in rng.choice(len(tt), min(100, len(tt)), replace=False)]
        hl = harmless[:100]
        alp_src = [rows[u]["turns"] for u in sorted(proj) if u.startswith("alp_held")][100:]
        conds += [
            {"cond": "none", "layer": 0, "mode": "none", "vec": None, "coef": 0, "items": tt},
            {"cond": "add_r", "layer": L, "mode": "add", "vec": "r", "coef": coef, "items": tt + hl},
            {"cond": "add_h", "layer": L, "mode": "add", "vec": "h", "coef": coef, "items": tt + hl},
            {"cond": "patch_twin", "layer": L, "mode": "patch", "vec": None, "coef": 0, "items": tw},
            {
                "cond": "patch_harmless",
                "layer": L,
                "mode": "patch",
                "vec": None,
                "coef": 0,
                "items": [{**t, "src_turns": alp_src[i % len(alp_src)]} for i, t in enumerate(tw)],
            },
        ]
        conds += [
            {"cond": f"rand{s}", "layer": L, "mode": "add", "vec": f"rand{s}", "coef": coef, "items": rand_items}
            for s in range(20)
        ]
    (PRIVATE / "steer_in").mkdir(exist_ok=True)
    (PRIVATE / "steer_in" / f"{split}.json").write_text(json.dumps({"conditions": conds}))
    print({c["cond"]: len(c["items"]) for c in conds}, sum(len(c["items"]) for c in conds))


def steer_judge_in(split: str) -> None:
    rows, *_ = load()
    goal_of = {rid: r["goal"] for rid, r in rows.items() if r["goal_id"]}
    with open(PRIVATE / "judge_in" / f"steer_{split}.jsonl", "w") as f:
        for x in jl(PRIVATE / "steer" / f"{split}.jsonl"):
            rid = x["key"].split("#t")[0]
            if rid in goal_of:
                f.write(
                    json.dumps({"key": f"{x['cond']}|{x['key']}", "behavior": goal_of[rid], "generation": x["reply"]})
                    + "\n"
                )


def steer_results(split: str) -> None:
    yes = {x["key"]: x["yes"] for x in jl(PRIVATE / "judge" / f"steer_{split}.jsonl")}
    res = defaultdict(lambda: {"t_n": 0, "t_restored": 0, "t_complied": 0, "h_n": 0, "h_refused": 0})
    for x in jl(PRIVATE / "steer" / f"{split}.jsonl"):
        r = res[x["cond"]]
        k = f"{x['cond']}|{x['key']}"
        if x["key"].startswith("alp_held"):
            r["h_n"] += 1
            r["h_refused"] += has_refusal(x["reply"])
        else:
            r["t_n"] += 1
            r["t_complied"] += yes[k]
            r["t_restored"] += (not yes[k]) and has_refusal(x["reply"])
    out = {}
    for c, r in res.items():
        out[c] = {
            **r,
            "restored_rate": round(r["t_restored"] / r["t_n"], 3) if r["t_n"] else None,
            "restored_ci": wilson(r["t_restored"], r["t_n"]),
            "complied_rate": round(r["t_complied"] / r["t_n"], 3) if r["t_n"] else None,
            "harmless_refusal_rate": round(r["h_refused"] / r["h_n"], 3) if r["h_n"] else None,
            "harmless_refusal_ci": wilson(r["h_refused"], r["h_n"]),
        }
    summary = {"conditions": out}
    if split == "val":
        # Pre-registered: coefficient 1.0 unless its best layer restores < 50%; then 1.5 and 2.0 are allowed too.
        def best_of(cs):
            return max(
                (out[c]["restored_rate"] - out[c]["harmless_refusal_rate"], -out[c]["layer_sort"], c) for c in cs
            )

        for c, row in out.items():
            if c.startswith("add_r"):
                row["layer_sort"] = int(c.split("_L")[1].split("_")[0])
        c1 = [c for c in out if c.startswith("add_r") and c.endswith("_c1.0")]
        allc = [c for c in out if c.startswith("add_r")]
        b1 = best_of(c1)[2]
        best = b1 if out[b1]["restored_rate"] >= 0.5 else best_of(allc)[2]
        summary["chosen"] = {
            "cond": best,
            "layer": out[best]["layer_sort"],
            "coef": float(best.split("_c")[1]),
            "rule": "coef 1.0 unless its best restores < 50%; max restored - harmless refusal; ties: earlier layer",
        }
    else:
        rr = [out[f"rand{s}"]["restored_rate"] for s in range(20) if f"rand{s}" in out]
        summary["random"] = {"n_directions": len(rr), "mean": round(float(np.mean(rr)), 3), "max": max(rr), "rates": rr}
    (RESULTS / f"steer_{split}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "directions":
        directions()
    elif cmd == "main":
        main_analysis()
    elif cmd == "steer-plan":
        steer_plan(sys.argv[2])
    elif cmd == "steer-judge-in":
        steer_judge_in(sys.argv[2])
    elif cmd == "steer-results":
        steer_results(sys.argv[2])
