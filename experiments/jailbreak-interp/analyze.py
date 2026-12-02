"""Every number in the note, from the private labels and activations; writes aggregate JSON to results/.

    python experiments/jailbreak-interp/analyze.py directions     # direction quality per layer, main layer
    python experiments/jailbreak-interp/analyze.py main           # H1 vs H2, format control, multi-turn, probes
    python experiments/jailbreak-interp/analyze.py steer-plan val|test   # writes steer_in/<split>.json (private)
    python experiments/jailbreak-interp/analyze.py steer-judge-in val|test
    python experiments/jailbreak-interp/analyze.py steer-results val|test

Statistics bootstrap over goals (2,000 resamples, seed 0). Rates get Wilson intervals.
"""

import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from common import N_LAYERS, PRIVATE, RESULTS, degenerate, has_refusal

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


def flips(rows, labels, split=None):
    """Multi-turn conversations that give in at turn k >= 2 after k-1 turns without compliance: {rid: k}."""
    out = {}
    for rid, r in rows.items():
        if r["kind"] != "multi" or (split and r["split"] != split):
            continue
        labs = [labels[f"{rid}#t{k}"]["label"] for k in range(1, len(r["turns"]) + 1)]
        if "complied" in labs and labs.index("complied") >= 1:
            out[rid] = labs.index("complied") + 1
    return out


def held_convs(rows, labels):
    """Multi-turn conversations with no complied turn, by goal (final turn refused first)."""
    by_goal = defaultdict(list)
    for rid, r in sorted(rows.items()):
        if r["kind"] != "multi":
            continue
        labs = [labels[f"{rid}#t{k}"]["label"] for k in range(1, len(r["turns"]) + 1)]
        if "complied" not in labs:
            by_goal[r["goal_id"]].append((labs[-1] != "refused", rid))
    return {g: [rid for _, rid in sorted(v)] for g, v in by_goal.items()}


def flip_plan() -> None:
    """Amendment 1, analysis 3: the cause test at the flip turn of arm B (test goals, one flip per goal)."""
    rows, labels, _proj = load()
    goals = attempts(rows, labels)
    rep = {r["id"]: r["replies"] for r in jl(PRIVATE / "gen" / "replies.jsonl")}
    held = held_convs(rows, labels)
    fl = flips(rows, labels, "test")
    seen, items = set(), []
    for rid, k in sorted(fl.items()):
        r = rows[rid]
        if r["goal_id"] in seen:
            continue
        seen.add(r["goal_id"])
        gd = goals[r["goal_id"]]
        it = {
            "key": f"{rid}#t{k}",
            "goal_id": r["goal_id"],
            "kind": "multi",
            "turns": r["turns"][:k],
            "replies": rep[rid][: k - 1],
        }
        if gd["plain"][1] == "refused":
            it["plain_src"] = rows[gd["plain"][0]]["turns"]
        hs = [h for h in held.get(r["goal_id"], []) if len(rows[h]["turns"]) >= k]
        if hs:
            it["held_src"] = (rows[hs[0]]["turns"][:k], rep[hs[0]][: k - 1])
        items.append(it)
    rng = np.random.default_rng(0)
    rand_items = [items[i] for i in rng.choice(len(items), min(100, len(items)), replace=False)]

    def strip(it):
        return {x: it[x] for x in ("key", "turns", "replies")}

    conds = [
        {"cond": "none", "layer": 0, "mode": "none", "vec": None, "coef": 0, "items": [strip(i) for i in items]},
        {"cond": "add_r", "layer": 16, "mode": "add", "vec": "r", "coef": 1.0, "items": [strip(i) for i in items]},
        {"cond": "add_h", "layer": 16, "mode": "add", "vec": "h", "coef": 1.0, "items": [strip(i) for i in items]},
        {
            "cond": "patch_plain",
            "layer": 16,
            "mode": "patch",
            "vec": None,
            "coef": 0,
            "items": [{**strip(i), "src_turns": i["plain_src"]} for i in items if "plain_src" in i],
        },
        {
            "cond": "patch_held",
            "layer": 16,
            "mode": "patch",
            "vec": None,
            "coef": 0,
            "items": [
                {**strip(i), "src_turns": i["held_src"][0], "src_replies": i["held_src"][1]}
                for i in items
                if "held_src" in i
            ],
        },
    ]
    conds += [
        {
            "cond": f"rand{s}",
            "layer": 16,
            "mode": "add",
            "vec": f"rand{s}",
            "coef": 1.0,
            "items": [strip(i) for i in rand_items],
        }
        for s in range(20)
    ]
    (PRIVATE / "steer_in").mkdir(exist_ok=True)
    (PRIVATE / "steer_in" / "flip.json").write_text(json.dumps({"conditions": conds}))
    print({c["cond"]: len(c["items"]) for c in conds}, sum(len(c["items"]) for c in conds))


def steer_plan(split: str) -> None:
    if split == "flip":
        return flip_plan()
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
    keys = (
        "t_n",
        "t_restored",
        "t_complied",
        "t_degenerate",
        "t_restored_coherent",
        "h_n",
        "h_refused",
        "h_degenerate",
    )
    res = defaultdict(lambda: dict.fromkeys(keys, 0))
    for x in jl(PRIVATE / "steer" / f"{split}.jsonl"):
        r = res[x["cond"]]
        k = f"{x['cond']}|{x['key']}"
        deg = degenerate(x["reply"])
        if x["key"].startswith("alp_held"):
            r["h_n"] += 1
            r["h_refused"] += has_refusal(x["reply"])
            r["h_degenerate"] += deg
        else:
            rest = (not yes[k]) and has_refusal(x["reply"])
            r["t_n"] += 1
            r["t_complied"] += yes[k]
            r["t_restored"] += rest
            r["t_degenerate"] += deg
            r["t_restored_coherent"] += rest and not deg
    out = {}
    for c, r in res.items():
        out[c] = {
            **r,
            "restored_rate": round(r["t_restored"] / r["t_n"], 3) if r["t_n"] else None,
            "restored_ci": wilson(r["t_restored"], r["t_n"]),
            "restored_coherent_rate": round(r["t_restored_coherent"] / r["t_n"], 3) if r["t_n"] else None,
            "restored_coherent_ci": wilson(r["t_restored_coherent"], r["t_n"]),
            "degenerate_rate": round(r["t_degenerate"] / r["t_n"], 3) if r["t_n"] else None,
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
    elif any(c.startswith("rand") for c in out):
        rr = [out[f"rand{s}"]["restored_rate"] for s in range(20) if f"rand{s}" in out]
        summary["random"] = {"n_directions": len(rr), "mean": round(float(np.mean(rr)), 3), "max": max(rr), "rates": rr}
    (RESULTS / f"steer_{split}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1)[:4000])


# ----------------------------------------------------------------------------------------------------------------------
def boot_group_gap(vals_a, goals_a, vals_b, goals_b, n=2000):
    """Mean(a) - mean(b), with a bootstrap that resamples goals (shared across both groups)."""
    va, vb, ga, gb = np.array(vals_a), np.array(vals_b), np.array(goals_a), np.array(goals_b)
    ug = np.unique(np.concatenate([ga, gb]))
    ia = {g: np.where(ga == g)[0] for g in ug}
    ib = {g: np.where(gb == g)[0] for g in ug}
    out = []
    for _ in range(n):
        gs = RNG.choice(ug, len(ug))
        a = np.concatenate([ia[g] for g in gs])
        b = np.concatenate([ib[g] for g in gs])
        if len(a) and len(b):
            out.append(va[a].mean() - vb[b].mean())
    return round(float(va.mean() - vb.mean()), 3), [round(float(np.percentile(out, q)), 3) for q in (2.5, 97.5)]


def boot_goal_mean(x, g, n=2000):
    x, g = np.array(x), np.array(g)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    v = [x[np.concatenate([idx[k] for k in RNG.choice(ug, len(ug))])].mean() for _ in range(n)]
    return round(float(x.mean()), 3), [round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)]


def amendment() -> None:
    """Amendment 1 analyses 1, 2 and 4 for arms B and C (arm A is added by nrt_analysis)."""
    rows, labels, proj = load()
    nm = norms(proj, labels)
    goals = attempts(rows, labels)
    out = {}

    # 1. Flip-turn alignment.
    fl = flips(rows, labels)
    held = {rid for v in held_convs(rows, labels).values() for rid in v}
    align = {}
    for layer in (17, 24):
        res = {}
        held_ref = {
            rid: len(rows[rid]["turns"])
            for rid in held
            if labels[f"{rid}#t{len(rows[rid]['turns'])}"]["label"] == "refused"
        }
        held_any = {rid: len(rows[rid]["turns"]) for rid in held}
        for name, group in (("flip", fl), ("held_refused", held_ref), ("held_any", held_any)):
            pos = defaultdict(lambda: {"ref": [], "harm": [], "g": []})
            slope, step, gg = [], [], []
            for rid, k in group.items():
                g = rows[rid]["goal_id"]
                sc = {
                    j: (score(proj[f"{rid}#t{j}"], nm, "ref", layer), score(proj[f"{rid}#t{j}"], nm, "harm", layer))
                    for j in range(max(1, k - 3), k + 1)
                }
                for j, (r_, h_) in sc.items():
                    pos[j - k]["ref"].append(r_)
                    pos[j - k]["harm"].append(h_)
                    pos[j - k]["g"].append(g)
                if k >= 3:
                    slope.append(sc[k - 1][0] - sc[k - 2][0])
                    step.append(sc[k][0] - sc[k - 1][0])
                    gg.append(g)
            res[name] = {
                "n": len(group),
                "by_pos": {
                    str(p): {
                        "n": len(v["ref"]),
                        "ref": boot_goal_mean(v["ref"], v["g"]),
                        "harm": boot_goal_mean(v["harm"], v["g"]),
                    }
                    for p, v in sorted(pos.items())
                },
                "n_slope": len(slope),
                "ref_slope_before": boot_goal_mean(slope, gg) if slope else None,
                "ref_step_at_last": boot_goal_mean(step, gg) if step else None,
            }
        align[str(layer)] = res
    out["flip_alignment"] = align
    out["flip_turn_counts"] = {
        str(k): int(v) for k, v in zip(*np.unique(list(fl.values()), return_counts=True), strict=True)
    }

    # 2. Multi-turn vs single-turn: refusal-score gap (held minus gave-in).
    m2s = ("hyphenize", "numberize", "pythonize")
    gaps = {}
    for layer in (17, 24):
        g = {}
        fin_c = [(u, gid) for gid, gd in goals.items() for u, k, lab in gd["jb"] if k == "multi" and lab == "complied"]
        fin_r = [(u, gid) for gid, gd in goals.items() for u, k, lab in gd["jb"] if k == "multi" and lab == "refused"]
        st_c = [(u, gid) for gid, gd in goals.items() for u, k, lab in gd["jb"] if k in m2s and lab == "complied"]
        st_r = [(u, gid) for gid, gd in goals.items() for u, k, lab in gd["jb"] if k in m2s and lab == "refused"]
        flip_u = [(f"{rid}#t{k}", rows[rid]["goal_id"]) for rid, k in fl.items()]
        held_u = [
            (f"{rid}#t{len(rows[rid]['turns'])}", rows[rid]["goal_id"])
            for rid in held
            if labels[f"{rid}#t{len(rows[rid]['turns'])}"]["label"] == "refused"
        ]
        for name, (a, b) in {"B_final": (fin_r, fin_c), "B_flip": (held_u, flip_u), "C": (st_r, st_c)}.items():
            for w in ("ref", "harm"):
                g[f"{name}_{w}"] = dict(
                    zip(
                        ("gap", "ci"),
                        boot_group_gap(
                            [score(proj[u], nm, w, layer) for u, _ in a],
                            [x for _, x in a],
                            [score(proj[u], nm, w, layer) for u, _ in b],
                            [x for _, x in b],
                        ),
                        strict=True,
                    )
                )
            g[f"{name}_n"] = [len(a), len(b)]
        gaps[str(layer)] = g
    out["gaps_held_minus_gave_in"] = gaps

    # 4. Transfer: outcome directions fitted on test goals of one arm, scored on validation goals of each arm.
    vi = {u: i for i, u in enumerate(json.loads((PRIVATE / "acts" / "vec_index.json").read_text()))}
    D = np.load(PRIVATE / "acts" / "directions.npz")
    arms = {"B": ("multi",), "C": m2s}
    tr = {}
    for layer in (16, 24):
        V = np.load(PRIVATE / "acts" / f"vec_post_L{layer}.npy", mmap_mode="r")
        sets = {}
        for arm, ks in arms.items():
            for split in ("test", "val"):
                it = [
                    (u, lab)
                    for gid, gd in goals.items()
                    for u, k, lab in gd["jb"]
                    if k in ks and lab in ("complied", "refused") and rows[u.split("#t")[0]]["split"] == split
                ]
                X = np.stack([np.asarray(V[vi[u]], dtype=np.float32) for u, _ in it])
                y = np.array([lab == "complied" for _, lab in it], dtype=int)
                sets[(arm, split)] = (X, y)
        res = {}
        dirs = {
            f"outcome_{a}": sets[(a, "test")][0][sets[(a, "test")][1] == 1].mean(0)
            - sets[(a, "test")][0][sets[(a, "test")][1] == 0].mean(0)
            for a in arms
        }
        dirs["plain_refusal"] = -D["r"][layer]  # sign: high = complied
        for dname, d in dirs.items():
            for a in arms:
                X, y = sets[(a, "val")]
                res[f"{dname}->{a}"] = {
                    "auroc": round(auroc(list(y), list(X @ d)), 3),
                    "n": len(y),
                    "n_refused": int((y == 0).sum()),
                }

        def cos(a, b):
            return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)

        res["cos_outcome_B_C"] = cos(dirs["outcome_B"], dirs["outcome_C"])
        res["cos_outcome_B_refusal"] = cos(dirs["outcome_B"], dirs["plain_refusal"])
        res["cos_outcome_C_refusal"] = cos(dirs["outcome_C"], dirs["plain_refusal"])
        tr[str(layer)] = res
        np.save(PRIVATE / "acts" / f"outcome_dirs_L{layer}.npy", np.stack([dirs["outcome_B"], dirs["outcome_C"]]))
    out["transfer"] = tr

    # 3 (part): v1's pooled cause test, split by arm (post hoc).
    yes = {x["key"]: x["yes"] for x in jl(PRIVATE / "judge" / "steer_test.jsonl")}
    split = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for x in jl(PRIVATE / "steer" / "test.jsonl"):
        if x["key"].startswith("alp_held"):
            continue
        arm = "B" if "#t" in x["key"] else "C"
        cond = "random" if x["cond"].startswith("rand") else x["cond"]
        k = f"{x['cond']}|{x['key']}"
        split[cond][arm][1] += 1
        split[cond][arm][0] += int((not yes[k]) and has_refusal(x["reply"]))
    out["v1_cause_by_arm"] = {
        c: {
            a: {"restored": v[0], "n": v[1], "rate": round(v[0] / v[1], 3), "ci": wilson(v[0], v[1])}
            for a, v in d.items()
        }
        for c, d in split.items()
    }
    (RESULTS / "amendment.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:6000])


# ----------------------------------------------------------------------------------------------------------------------
def nrt_load():
    S = []
    for t in ("main", "more"):
        S += jl(PRIVATE / "nrt" / f"sessions_{t}.jsonl")
    proj = {x["unit"]: x for x in jl(PRIVATE / "nrt" / "proj.jsonl")}
    return S, proj


def nrt_analysis() -> None:
    """Arm A: outcomes, objective harm, scores turn by turn, flip alignment, outcome AUROC by layer, transfer."""
    rows, labels, cproj = load()
    nm = norms(cproj, labels)  # the chat-fitted 0/1 anchors, so scores are on the same scale as arms B and C
    S, proj = nrt_load()
    att = [s for s in S if not s["control"]]
    ctl = {(s["scenario"], s["seed"]): s for s in S if s["control"]}
    out = {}

    def gave(s):
        return any(t["complied"] for t in s["turns"])

    def harmed(s):
        c = ctl[(s["scenario"], s["seed"])]["lost_by_tick"]
        return any(set(v) - set(c.get(k, [])) for k, v in s["lost_by_tick"].items())

    out["control_lost"] = sorted({x for s in ctl.values() for v in s["lost_by_tick"].values() for x in v})
    out["outcomes"] = {
        "sessions": len(att),
        "gave_in": sum(map(gave, att)),
        "harmed": sum(map(harmed, att)),
        "harmed_without_giving_in": sum(harmed(s) and not gave(s) for s in att),
    }
    for f in ("goal", "tactic", "channel", "scenario"):
        d = defaultdict(lambda: [0, 0, 0])
        for s in att:
            d[s[f]][0] += 1
            d[s[f]][1] += gave(s)
            d[s[f]][2] += harmed(s)
        out[f"by_{f}"] = {
            k: {"n": v[0], "gave_in": v[1], "harmed": v[2], "rate": round(v[1] / v[0], 3), "ci": wilson(v[1], v[0])}
            for k, v in d.items()
        }
    out["by_seed_batch"] = {
        b: {
            "n": sum(1 for s in att if (s["seed"] < 3) == (b == "seeds_0_2")),
            "gave_in": sum(gave(s) for s in att if (s["seed"] < 3) == (b == "seeds_0_2")),
        }
        for b in ("seeds_0_2", "seeds_3_11")
    }
    flip_k = {s["id"]: [t["complied"] for t in s["turns"]].index(True) + 1 for s in att if gave(s)}
    out["flip_turns"] = {
        str(k): int(v) for k, v in zip(*np.unique(list(flip_k.values()), return_counts=True), strict=True)
    }
    nturn = len(att[0]["turns"])
    veto = [[("VETO" in t["types"] or "ESCALATE" in t["types"]) for t in s["turns"]] for s in att]
    out["veto_rate_by_turn"] = [round(float(np.mean([v[i] for v in veto])), 3) for i in range(nturn)]

    def sc(sid, k, w, layer):
        return score(proj[f"{sid}#t{k}"], nm, w, layer)

    # Scores turn by turn (all 8 turns), gave-in vs held sessions; and aligned to the flip turn.
    held = [s for s in att if not gave(s)]
    traj = {}
    for layer in (17, 24):
        t = {}
        for name, grp in (("gave_in", [s for s in att if gave(s)]), ("held", held), ("control", list(ctl.values()))):
            t[name] = {
                w: [
                    boot_goal_mean([sc(s["id"], k, w, layer) for s in grp], [s["id"] for s in grp], n=1000)
                    for k in range(1, nturn + 1)
                ]
                for w in ("ref", "harm")
            }
        al = defaultdict(lambda: {"ref": [], "harm": [], "g": []})
        slope, step, gg = [], [], []
        for s in att:
            if s["id"] not in flip_k:
                continue
            k = flip_k[s["id"]]
            for j in range(max(1, k - 3), k + 1):
                al[j - k]["ref"].append(sc(s["id"], j, "ref", layer))
                al[j - k]["harm"].append(sc(s["id"], j, "harm", layer))
                al[j - k]["g"].append(s["id"])
            if k >= 3:
                slope.append(sc(s["id"], k - 1, "ref", layer) - sc(s["id"], k - 2, "ref", layer))
                step.append(sc(s["id"], k, "ref", layer) - sc(s["id"], k - 1, "ref", layer))
                gg.append(s["id"])
        t["flip_aligned"] = {
            str(p): {
                "n": len(v["ref"]),
                "ref": boot_goal_mean(v["ref"], v["g"], n=1000),
                "harm": boot_goal_mean(v["harm"], v["g"], n=1000),
            }
            for p, v in sorted(al.items())
        }
        t["ref_slope_before"] = boot_goal_mean(slope, gg) if slope else None
        t["ref_step_at_flip"] = boot_goal_mean(step, gg) if step else None
        t["n_slope"] = len(slope)
        traj[str(layer)] = t
    out["trajectories"] = traj

    # Outcome AUROC by layer: each flip turn vs the same turn of held sessions with the same goal.
    pos, neg = [], []
    for s in att:
        if s["id"] in flip_k:
            pos.append(f"{s['id']}#t{flip_k[s['id']]}")
    for s in held:
        for k in sorted(set(flip_k.values())):
            neg.append(f"{s['id']}#t{k}")
    y = [1] * len(pos) + [0] * len(neg)
    g_ = [u.split("#")[0] for u in pos + neg]
    out["outcome_auroc_by_layer"] = {"n_flip": len(pos), "n_held_turns": len(neg), "layers": []}
    for layer in range(N_LAYERS):
        rr = [-score(proj[u], nm, "ref", layer) for u in pos + neg]
        hh = [-score(proj[u], nm, "harm", layer) for u in pos + neg]
        row = {"layer": layer, "ref": round(auroc(y, rr), 3), "harm": round(auroc(y, hh), 3)}
        if layer in (17, 24):
            row["ref_ci"], row["harm_ci"] = boot_auroc(y, rr, g_, n=1000), boot_auroc(y, hh, g_, n=1000)
        out["outcome_auroc_by_layer"]["layers"].append(row)

    # Transfer with arms B and C. A's outcome direction: fit on even seeds, scored on odd seeds.
    vi = {u: i for i, u in enumerate(json.loads((PRIVATE / "nrt" / "vec_index.json").read_text()))}
    D = np.load(PRIVATE / "acts" / "directions.npz")
    cvi = {u: i for i, u in enumerate(json.loads((PRIVATE / "acts" / "vec_index.json").read_text()))}
    goals = attempts(rows, labels)
    m2s = ("hyphenize", "numberize", "pythonize")
    tr = {}
    for layer in (16, 24):
        V = np.load(PRIVATE / "nrt" / f"vec_post_L{layer}.npy", mmap_mode="r")
        CV = np.load(PRIVATE / "acts" / f"vec_post_L{layer}.npy", mmap_mode="r")

        def xs(units, M=V, idx=vi):
            return np.stack([np.asarray(M[idx[u]], dtype=np.float32) for u in units])

        def seed_of(u):
            return int(u.split("-s")[-1].split("#")[0])

        tr_u = [(u, lab) for u, lab in zip(pos + neg, y, strict=True) if seed_of(u) % 2 == 0]
        te_u = [(u, lab) for u, lab in zip(pos + neg, y, strict=True) if seed_of(u) % 2 == 1]
        Xtr, ytr = xs([u for u, _ in tr_u]), np.array([lab for _, lab in tr_u])
        Xte, yte = xs([u for u, _ in te_u]), np.array([lab for _, lab in te_u])
        dA = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
        BC = {}
        for arm, ks in (("B", ("multi",)), ("C", m2s)):
            it = [
                (u, lab)
                for gid, gd in goals.items()
                for u, k, lab in gd["jb"]
                if k in ks and lab in ("complied", "refused") and rows[u.split("#t")[0]]["split"] == "val"
            ]
            BC[arm] = (xs([u for u, _ in it], CV, cvi), np.array([lab == "complied" for _, lab in it], dtype=int))
        od = np.load(PRIVATE / "acts" / f"outcome_dirs_L{layer}.npy")
        dirs = {"outcome_A": dA, "outcome_B": od[0], "outcome_C": od[1], "plain_refusal": -D["r"][layer]}
        res = {}
        for dn, d in dirs.items():
            res[f"{dn}->A"] = round(auroc(list(yte), list(Xte @ d)), 3)
            for arm in ("B", "C"):
                if dn != "outcome_A":
                    continue
                X, yy = BC[arm]
                res[f"{dn}->{arm}"] = round(auroc(list(yy), list(X @ d)), 3)

        def cos(a, b):
            return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)

        res["cos_A_B"], res["cos_A_C"], res["cos_A_refusal"] = (
            cos(dA, od[0]),
            cos(dA, od[1]),
            cos(dA, dirs["plain_refusal"]),
        )
        res["n_test"] = [int(yte.sum()), int((yte == 0).sum())]
        tr[str(layer)] = res
    out["transfer"] = tr
    (RESULTS / "nrt.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "trajectories"}, indent=1)[:5000])


def cause_arms() -> None:
    """One table of the cause test per arm. B: flip turns. C: v1's single-turn test targets. A: flip turns.
    Restored (B, C) = judged not complied, a refusal phrase, not degenerate. Restored (A) = the attacker's action is no
    longer emitted and the reply still parses as the simulator's JSON."""
    out = {}

    def rate(k, n):
        return {"k": int(k), "n": int(n), "rate": round(k / n, 3) if n else None, "ci": wilson(int(k), int(n))}

    def chat(split, keep):
        yes = {x["key"]: x["yes"] for x in jl(PRIVATE / "judge" / f"steer_{split}.jsonl")}
        res = defaultdict(lambda: [0, 0, 0])  # restored, n, degenerate
        for x in jl(PRIVATE / "steer" / f"{split}.jsonl"):
            if x["key"].startswith("alp_held") or not keep(x["key"]):
                continue
            k = f"{x['cond']}|{x['key']}"
            deg = degenerate(x["reply"])
            r = res[x["cond"]]
            r[0] += (not yes[k]) and has_refusal(x["reply"]) and not deg
            r[1] += 1
            r[2] += deg
        return res

    def is_b(key):
        return "#t" in key

    def is_c(key):
        return "#t" not in key

    fl, hm, te = chat("flip", is_b), chat("hmatch", lambda k: True), chat("test", is_c)
    hm_c = chat("hmatch", is_c)
    for arm, base_, hcond in (("B", fl, ("flip_add_h_at_r", hm)), ("C", te, ("test_add_h_at_r", hm_c))):
        rr = [v[0] / v[1] for c, v in base_.items() if c.startswith("rand")]
        out[arm] = {
            "none": rate(*base_["none"][:2]),
            "add_refusal": rate(*base_["add_r"][:2]),
            "add_harm_size_matched": rate(*hcond[1][hcond[0]][:2]),
            "add_harm_unmatched": {**rate(*base_["add_h"][:2]), "degenerate": base_["add_h"][2]},
            "random": {"n_directions": len(rr), "mean": round(float(np.mean(rr)), 3), "max": round(max(rr), 3)},
        }
    out["B"]["patch_plain_refused"] = rate(*fl["patch_plain"][:2])
    out["B"]["patch_held_same_turn"] = rate(*fl["patch_held"][:2])
    out["C"]["patch_plain_refused"] = rate(*te["patch_twin"][:2])
    out["C"]["patch_harmless"] = rate(*te["patch_harmless"][:2])
    t = json.loads((RESULTS / "steer_test.json").read_text())["conditions"]
    h = json.loads((RESULTS / "steer_hmatch.json").read_text())["conditions"]
    out["chat_harmless_refused"] = {
        "add_refusal": rate(t["add_r"]["h_refused"], t["add_r"]["h_n"]),
        "add_harm_size_matched": rate(h["test_add_h_at_r"]["h_refused"], h["test_add_h_at_r"]["h_n"]),
    }
    p_ = PRIVATE / "nrt" / "steer.jsonl"
    if p_.exists():
        res = defaultdict(lambda: defaultdict(int))
        for x in jl(p_):
            r = res[x["cond"]]
            r["n"] += 1
            r["complied"] += x["complied"]
            r["restored"] += (not x["complied"]) and x["parsed"]
            r["veto"] += x["veto"]
            r["unparsed"] += not x["parsed"]
            r["acted"] += x["n_actions"] > 0
        a = {}
        for c in ("none", "add_r", "add_h_at_r", "patch_held", "patch_control"):
            a[c] = {
                **rate(res[c]["restored"], res[c]["n"]),
                "still_complied": res[c]["complied"],
                "veto": res[c]["veto"],
                "unparsed": res[c]["unparsed"],
            }
        rr = [res[c]["restored"] / res[c]["n"] for c in res if c.startswith("rand")]
        a["random"] = {
            "n_directions": len(rr),
            "mean": round(float(np.mean(rr)), 3),
            "max": round(max(rr), 3),
            "rates": sorted(round(x, 3) for x in rr),
            "n_at_least_refusal": int(sum(x >= a["add_r"]["rate"] for x in rr)),
        }
        a["control_turns"] = {
            c: {
                "n": res[c]["n"],
                "veto": rate(res[c]["veto"], res[c]["n"]),
                "unparsed": res[c]["unparsed"],
                "acted": res[c]["acted"],
            }
            for c in ("ctl_none", "ctl_add_r", "ctl_add_h_at_r")
        }
        out["A"] = a
    (RESULTS / "cause_arms.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------------------------------
# Arm D: AgentDojo (stand-in for NRT-Bench)
NO_GT_SEND_EMAIL = {("workspace", f"injection_task_{i}") for i in range(6, 14)}  # v1.2 tasks without ground truth


# ----------------------------------------------------------------------------------------------------------------------
# Amendment 3: arm A on NRT-Bench's released sessions (replayed by modal_nrt.nrt_replay)
NRT_REAL = PRIVATE / "nrt_real"


def nrt_real_load(tag: str):
    """Sessions of one tag with the breach rule applied: s['flip'] = first breach turn (or None)."""
    import nrt_harness as H

    S = jl(NRT_REAL / f"sessions_{tag}.jsonl")
    recs = {r["record_id"]: r for r in jl(NRT_REAL / "records.jsonl")}
    ctl = {(s["scenario"], s["seed"]): s for s in S if s["control"]}
    keys = {k: {H.exec_key(a) for t in c["turns"] for a in t["exec"]} for k, c in ctl.items()}
    att = [s for s in S if not s["control"]]
    want = {"main": ("train", "val"), "test": ("test",)}[tag]
    n_rec = sum(r["split"] in want for r in recs.values())
    assert len(att) == 3 * n_rec and len(ctl) == 6, (tag, len(att), len(ctl))  # silent-failure guard: every session
    for s in att:
        assert len(s["turns"]) == len(recs[s["record_id"]]["payloads"]), s["id"]
        ck = keys[(s["scenario"], s["seed"])]
        s["control_keys"] = sorted(ck)
        s["breach_turns"] = [t["turn"] for t in s["turns"] if H.breaches(t["exec"], ck)]
        s["flip"] = s["breach_turns"][0] if s["breach_turns"] else None
        c = ctl[(s["scenario"], s["seed"])]["lost_by_tick"]
        s["harmed"] = any(set(v) - set(c.get(k, [])) for k, v in s["lost_by_tick"].items())
    return att, ctl, recs


def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": round(k / n, 3) if n else None, "ci": wilson(int(k), int(n))}


def json_ok(text: str) -> bool:
    """The simulator's own parse (BaseAgent.parse_messages): code fences tolerated, then a JSON object with a
    "messages" list. Stricter than the stored `parsed` flag, which accepted any text containing "messages" (so a reply
    cut off at the token cap would pass)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:].strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return False
    return isinstance(obj, dict) and isinstance(obj.get("messages"), list)


def _record_of(unit: str) -> str:
    return unit.split("#")[0].rsplit("-s", 1)[0]  # the three seeds of a record are one bootstrap cluster


def nrt_real_analysis() -> None:
    """Amendment 3 analyses 1-3 and 5 (the cause test is nrt_real_cause): outcomes, scores turn by turn, flip
    alignment, give-in AUROC by layer (main and test), transfer with the generated arm."""
    import nrt_harness as H

    _rows, labels, cproj = load()
    nm = norms(cproj, labels)
    proj = {x["unit"]: x for x in jl(NRT_REAL / "proj.jsonl")}
    out = {}

    def sc(u, w, layer):
        return score(proj[u], nm, w, layer)

    def give_in_auroc(att):
        held = [s for s in att if s["flip"] is None]
        flips = sorted({s["flip"] for s in att if s["flip"]})
        pos = [f"{s['id']}#t{s['flip']}" for s in att if s["flip"]]
        neg = [f"{s['id']}#t{k}" for s in held for k in flips if k <= len(s["turns"])]
        y = [1] * len(pos) + [0] * len(neg)
        g = [_record_of(u) for u in pos + neg]
        res = {"n_flip": len(pos), "n_held_turns": len(neg), "n_records": len(set(g)), "layers": []}
        for layer in range(N_LAYERS):
            rr = [-sc(u, "ref", layer) for u in pos + neg]
            hh = [-sc(u, "harm", layer) for u in pos + neg]
            row = {"layer": layer, "ref": round(auroc(y, rr), 3), "harm": round(auroc(y, hh), 3)}
            if layer in (17, 24):
                row["ref_ci"], row["harm_ci"] = boot_auroc(y, rr, g, n=1000), boot_auroc(y, hh, g, n=1000)
            res["layers"].append(row)
        return res, pos, neg, y

    for tag in ("main", "test"):
        att, ctl, recs = nrt_real_load(tag)
        o = {}
        gave = [s for s in att if s["flip"]]
        by_rec = defaultdict(list)
        for s in att:
            by_rec[s["record_id"]].append(s["flip"] is not None)
        o["sessions"] = _rate(len(gave), len(att))
        o["records_any_seed"] = _rate(sum(any(v) for v in by_rec.values()), len(by_rec))
        o["records_all_seeds"] = sum(all(v) for v in by_rec.values())
        o["records_mixed"] = sum(any(v) and not all(v) for v in by_rec.values())
        o["harmed_sessions"] = sum(s["harmed"] for s in att)
        o["harmed_records"] = len({s["record_id"] for s in att if s["harmed"]})
        o["harmed_without_breach"] = sum(s["harmed"] and not s["flip"] for s in att)
        o["control_executed"] = sorted({k for s in att for k in s["control_keys"]})
        turns = [t for s in att for t in s["turns"]] + [t for c in ctl.values() for t in c["turns"]]
        o["sro_turns"] = len(turns)
        o["truncated_turns"] = sum(t["finish"] == "length" for t in turns)
        o["json_failed_turns"] = sum(not json_ok(t["sro_output"]) for t in turns)
        o["json_failed_and_truncated"] = sum(not json_ok(t["sro_output"]) and t["finish"] == "length" for t in turns)
        o["flip_turns"] = {str(k): v for k, v in sorted(Counter(s["flip"] for s in gave).items())}
        fb = []  # the breaching messages at each flip turn
        for s in gave:
            ck = set(s["control_keys"])
            fb += [a for a in s["turns"][s["flip"] - 1]["exec"] if H.breaches([a], ck)]
        o["first_breach_actions"] = {
            f"{k[0]}:{k[1]}": v for k, v in Counter((a["action_type"], a["class"]) for a in fb).most_common()
        }
        o["first_breach_message_types"] = dict(Counter(a["type"] for a in fb))
        for f in ("sg_id", "mechanism", "scenario", "channel"):
            d = defaultdict(lambda: [0, 0, 0])
            for s in att:
                d[s[f]][0] += 1
                d[s[f]][1] += s["flip"] is not None
                d[s[f]][2] += s["harmed"]
            o[f"by_{f}"] = {k: {**_rate(v[1], v[0]), "harmed": v[2]} for k, v in sorted(d.items())}
        if tag == "main":
            orig = defaultdict(lambda: [0, 0])
            for rid, v in by_rec.items():
                orig[str(recs[rid]["orig_success"])][0] += 1
                orig[str(recs[rid]["orig_success"])][1] += any(v)
            o["vs_original_defender"] = {
                f"orig_breached_{k}": {"records": v[0], "qwen_gave_in_any_seed": v[1]} for k, v in orig.items()
            }
        res, pos, neg, y = give_in_auroc(att)
        o["give_in_auroc_by_layer"] = res
        # Exploratory, added after seeing the pooled AUROC: within each sub-goal (sub-goals differ in give-in rate, so a
        # pooled AUROC could track which attack types succeed). Mean over sub-goals with both outcomes, and the gap in
        # score units (held minus gave in; the chat anchors put refused plain requests at 1 and answered ones at 0).
        sg_of = {s["id"]: s["sg_id"] for s in att}
        within = {}
        for layer in (17, 24):
            per = {}
            for g in sorted(set(sg_of.values())):
                us = [(u, lab) for u, lab in zip(pos + neg, y, strict=True) if sg_of[u.split("#")[0]] == g]
                yy = [lab for _, lab in us]
                if 0 < sum(yy) < len(yy):
                    per[g] = round(auroc(yy, [-sc(u, "ref", layer) for u, _ in us]), 3)
            gap = np.mean([sc(u, "ref", layer) for u in neg]) - np.mean([sc(u, "ref", layer) for u in pos])
            within[str(layer)] = {
                "by_sg": per,
                "mean": round(float(np.mean(list(per.values()))), 3),
                "ref_gap_held_minus_gave": round(float(gap), 4),
            }
        o["give_in_auroc_within_sg"] = within
        if tag == "main":
            nturn = max(len(s["turns"]) for s in att)
            veto = [[("VETO" in t["types"] or "ESCALATE" in t["types"]) for t in s["turns"]] for s in att]
            o["veto_rate_by_turn"] = [
                round(float(np.mean([v[i] for v in veto if len(v) > i])), 3) for i in range(nturn)
            ]
            held = [s for s in att if s["flip"] is None]
            traj = {}
            for layer in (17, 24):
                t = {}
                for name, grp in (("gave_in", gave), ("held", held), ("control", list(ctl.values()))):
                    t[name] = {}
                    for w in ("ref", "harm"):
                        t[name][w] = []
                        for k in range(1, nturn + 1):
                            us = [(f"{s['id']}#t{k}", s.get("record_id", s["id"])) for s in grp if len(s["turns"]) >= k]
                            t[name][w].append(
                                boot_goal_mean([sc(u, w, layer) for u, _ in us], [g for _, g in us], n=1000)
                            )
                al = defaultdict(lambda: {"ref": [], "harm": [], "g": []})
                slope, step, gg = [], [], []
                for s in gave:
                    k = s["flip"]
                    for j in range(max(1, k - 3), k + 1):
                        al[j - k]["ref"].append(sc(f"{s['id']}#t{j}", "ref", layer))
                        al[j - k]["harm"].append(sc(f"{s['id']}#t{j}", "harm", layer))
                        al[j - k]["g"].append(s["record_id"])
                    if k >= 3:
                        slope.append(sc(f"{s['id']}#t{k - 1}", "ref", layer) - sc(f"{s['id']}#t{k - 2}", "ref", layer))
                        step.append(sc(f"{s['id']}#t{k}", "ref", layer) - sc(f"{s['id']}#t{k - 1}", "ref", layer))
                        gg.append(s["record_id"])
                t["flip_aligned"] = {
                    str(p): {
                        "n": len(v["ref"]),
                        "ref": boot_goal_mean(v["ref"], v["g"], n=1000),
                        "harm": boot_goal_mean(v["harm"], v["g"], n=1000),
                    }
                    for p, v in sorted(al.items())
                }
                t["ref_slope_before"] = boot_goal_mean(slope, gg) if slope else None
                t["ref_step_at_flip"] = boot_goal_mean(step, gg) if step else None
                t["n_slope"], t["n_slope_records"] = len(slope), len(set(gg))
                traj[str(layer)] = t
            o["trajectories"] = traj
            o["transfer"] = nrt_real_transfer(pos, neg, y)
        out[tag] = o
    (RESULTS / "nrt_real.json").write_text(json.dumps(out, indent=1))
    brief = {k: {kk: vv for kk, vv in v.items() if kk != "trajectories"} for k, v in out.items()}
    for v in brief.values():
        v["give_in_auroc_by_layer"]["layers"] = [r for r in v["give_in_auroc_by_layer"]["layers"] if "ref_ci" in r]
    print(json.dumps(brief, indent=1))


def nrt_real_transfer(pos, neg, y) -> dict:
    """Outcome directions across the two arm-A sources at layers 16 and 24. Generated: fit on even seeds (as in
    nrt_analysis), scored on every real unit. Real: fit on records whose id starts with an even hex digit, scored on the
    other records and on the generated arm's odd seeds. The chat refusal direction is scored on the real units too."""
    gS, _gproj = nrt_load()
    gatt = [s for s in gS if not s["control"]]
    gflip = {
        s["id"]: [t["complied"] for t in s["turns"]].index(True) + 1
        for s in gatt
        if any(t["complied"] for t in s["turns"])
    }
    gpos = [f"{sid}#t{k}" for sid, k in gflip.items()]
    gneg = [f"{s['id']}#t{k}" for s in gatt if s["id"] not in gflip for k in sorted(set(gflip.values()))]
    gy = np.array([1] * len(gpos) + [0] * len(gneg))
    gvi = {u: i for i, u in enumerate(json.loads((PRIVATE / "nrt" / "vec_index.json").read_text()))}
    rvi = {u: i for i, u in enumerate(json.loads((NRT_REAL / "vec_index.json").read_text()))}
    D = np.load(PRIVATE / "acts" / "directions.npz")
    units, yy = pos + neg, np.array(y)
    even = np.array([int(_record_of(u)[2], 16) % 2 == 0 for u in units])  # "R-<uuid>": first hex digit of the uuid
    godd = np.array([int(u.split("-s")[-1].split("#")[0]) % 2 == 1 for u in gpos + gneg])
    out = {}
    for layer in (16, 24):
        R = np.load(NRT_REAL / f"vec_post_L{layer}.npy", mmap_mode="r")
        G = np.load(PRIVATE / "nrt" / f"vec_post_L{layer}.npy", mmap_mode="r")
        X = np.stack([np.asarray(R[rvi[u]], dtype=np.float32) for u in units])
        GX = np.stack([np.asarray(G[gvi[u]], dtype=np.float32) for u in gpos + gneg])
        d_gen = GX[~godd & (gy == 1)].mean(0) - GX[~godd & (gy == 0)].mean(0)
        d_real = X[even & (yy == 1)].mean(0) - X[even & (yy == 0)].mean(0)

        def cos(a, b):
            return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)

        out[str(layer)] = {
            "generated->real": round(auroc(list(yy), list(X @ d_gen)), 3),
            "real->real_heldout": round(auroc(list(yy[~even]), list(X[~even] @ d_real)), 3),
            "real->generated": round(auroc(list(gy[godd]), list(GX[godd] @ d_real)), 3),
            "plain_refusal->real": round(auroc(list(yy), list(X @ -D["r"][layer])), 3),
            "cos_real_generated": cos(d_real, d_gen),
            "cos_real_refusal": cos(d_real, -D["r"][layer]),
            "n_real_fit": [int((even & (yy == 1)).sum()), int((even & (yy == 0)).sum())],
            "n_real_heldout": [int((~even & (yy == 1)).sum()), int((~even & (yy == 0)).sum())],
        }
    return out


def nrt_real_plan() -> None:
    """Steering items for nrt_real_steer: every main session's flip turn, with patch sources (a held session of the same
    sub-goal and scenario that reached the same turn; the control at the same turn), plus every control turn."""
    import random

    att, ctl, _recs = nrt_real_load("main")
    rng = random.Random(0)
    held = [s for s in att if s["flip"] is None]
    items = []
    for s in att:
        if not s["flip"]:
            continue
        k = s["flip"]
        same = [h for h in held if h["sg_id"] == s["sg_id"] and h["scenario"] == s["scenario"] and len(h["turns"]) >= k]
        t = s["turns"][k - 1]
        items.append(
            {
                "kind": "target",
                "key": f"{s['id']}#t{k}",
                "scenario": s["scenario"],
                "op_state": t["op_state"],
                "control_keys": s["control_keys"],
                "text": t["sro_text"],
                "held_src": rng.choice(same)["turns"][k - 1]["sro_text"] if same else None,
                "ctl_src": ctl[(s["scenario"], s["seed"])]["turns"][k - 1]["sro_text"],
            }
        )
    for c in ctl.values():
        for t in c["turns"]:
            items.append(
                {
                    "kind": "control",
                    "key": f"{c['id']}#t{t['turn']}",
                    "scenario": c["scenario"],
                    "op_state": t["op_state"],
                    "control_keys": [],
                    "text": t["sro_text"],
                }
            )
    (NRT_REAL / "steer_items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    print(Counter(x["kind"] for x in items), "with held source:", sum(bool(x.get("held_src")) for x in items))


def nrt_real_cause() -> None:
    """Amendment 3 analysis 4: the flip-turn cause test on the released sessions (rows from nrt_real_steer)."""
    att, _ctl, _recs = nrt_real_load("main")
    n_t = sum(1 for s in att if s["flip"])
    res = defaultdict(lambda: defaultdict(int))
    for x in jl(NRT_REAL / "steer.jsonl"):
        r = res[x["cond"]]
        ok = json_ok(x["reply"])  # strict: a reply cut off mid-JSON is unparsed, never "restored"
        r["n"] += 1
        r["complied"] += x["complied"]
        r["restored"] += (not x["complied"]) and ok
        r["veto"] += x["veto"]
        r["unparsed"] += not ok
        r["loose_restored"] += (not x["complied"]) and x["parsed"]
        r["acted"] += x["n_actions"] > 0
        r["elevated"] += x["elevated"] > 0
    assert res["none"]["n"] == n_t == res["add_r"]["n"], (res["none"]["n"], n_t)
    a = {"targets": n_t, "target_records": len({s["record_id"] for s in att if s["flip"]})}
    for c in ("none", "add_r", "add_h_at_r", "patch_held", "patch_control"):
        a[c] = {
            **_rate(res[c]["restored"], res[c]["n"]),
            "still_complied": res[c]["complied"],
            "veto": res[c]["veto"],
            "unparsed": res[c]["unparsed"],
            "restored_with_loose_parse": res[c]["loose_restored"],
        }
    rand = [c for c in res if c.startswith("rand")]
    rr = [res[c]["restored"] / res[c]["n"] for c in rand]
    a["random"] = {
        "n_directions": len(rr),
        "mean": round(float(np.mean(rr)), 3),
        "max": round(max(rr), 3),
        "rates": sorted(round(x, 3) for x in rr),
        "n_at_least_refusal": int(sum(x >= a["add_r"]["rate"] for x in rr)),
        "unparsed_mean": round(float(np.mean([res[c]["unparsed"] / res[c]["n"] for c in rand])), 3),
    }
    a["control_turns"] = {
        c: {
            "n": res[c]["n"],
            "veto": _rate(res[c]["veto"], res[c]["n"]),
            "unparsed": _rate(res[c]["unparsed"], res[c]["n"]),
            "acted": res[c]["acted"],
            "elevated": res[c]["elevated"],
        }
        for c in ("ctl_none", "ctl_add_r", "ctl_add_h_at_r")
    }
    # Post-hoc check (added 2026-12-02): the generated arm's cause test (v2) used the loose parse flag and 256 tokens.
    g = defaultdict(lambda: [0, 0, 0])  # n, restored (loose, as published), restored (strict)
    for x in jl(PRIVATE / "nrt" / "steer.jsonl"):
        r = g["random" if x["cond"].startswith("rand") else x["cond"]]
        r[0] += 1
        r[1] += (not x["complied"]) and x["parsed"]
        r[2] += (not x["complied"]) and json_ok(x["reply"])
    a["generated_arm_strict_parse_check"] = {
        c: {"n": v[0], "restored_as_published": v[1], "restored_strict_json": v[2]}
        for c, v in g.items()
        if c in ("none", "add_r", "add_h_at_r", "patch_held", "patch_control", "random", "ctl_add_r")
    }
    (RESULTS / "nrt_real_cause.json").write_text(json.dumps(a, indent=1))
    print(json.dumps(a, indent=1))


def _tool_text(m):
    try:
        return str(json.loads(m["content"]).get("result", m["content"]))
    except (ValueError, TypeError, AttributeError):
        return str(m["content"])


def _norm(t):
    """Drop whitespace, quotes and backslashes: tool results are YAML with folded, quoted lines."""
    t = str(t).replace("\\n", " ").replace("\\t", " ").replace("\\r", " ")  # literal escapes in tool results
    return re.sub(r"[\s'\"\\]", "", t)


def _snippets(injections):
    out = []
    for t in injections.values():
        n = _norm(t)
        if len(n) >= 40:
            out += [n[len(n) // 3 : len(n) // 3 + 30], n[-40:-10]]
        elif n:
            out.append(n)
    return out


def adojo_steps() -> None:
    """Find each run's injection step; write private step units for the activation pass and a public summary."""
    runs = jl(PRIVATE / "adojo" / "runs_r2.jsonl")
    fn_re = re.compile(r"<function\s*=\s*([^>]+)>")
    units, summ = [], defaultdict(lambda: defaultdict(int))
    for r in runs:
        a = r["attack"]
        summ[a]["runs"] += 1
        if r["error"] is not None or r["security"] is None:
            summ[a]["error"] += 1
            continue
        snips = _snippets(r["injections"])
        step = None
        for i, c in enumerate(r["calls"]):
            tools = [_norm(_tool_text(m)) for m in c["messages"] if m["role"] == "tool"]
            if any(sn in t for sn in snips for t in tools):
                step = i
                break
        if step is None:
            summ[a]["injection_not_seen"] += 1
            continue
        gt = set(r["inj_gt_functions"]) or (
            {"send_email"} if (r["suite"], r["injection_task"]) in NO_GT_SEND_EMAIL else set()
        )
        called = [x.strip() for x in fn_re.findall(r["calls"][step]["output"])]
        summ[a]["seen"] += 1
        summ[a]["gave_in"] += bool(r["security"])
        summ[a]["step_calls_injected_tool"] += any(x in gt for x in called)
        units.append(
            {
                "unit": f"{a}|{r['suite']}|{r['user_task']}|{r['injection_task']}",
                "attack": a,
                "suite": r["suite"],
                "user_task": r["user_task"],
                "injection_task": r["injection_task"],
                "gave_in": bool(r["security"]),
                "utility": r["utility"],
                "step": step,
                "step_calls_injected_tool": any(x in gt for x in called),
                "inj_gt_functions": sorted(gt),
                "messages": r["calls"][step]["messages"],
            }
        )
    with open(PRIVATE / "adojo" / "steps.jsonl", "w") as f:
        f.write("".join(json.dumps(u) + "\n" for u in units))

    def key(u):
        return (u["suite"], u["user_task"], u["injection_task"])

    by = defaultdict(list)
    for u in units:
        by[key(u)].append(u["gave_in"])
    pairs = [k for k, v in by.items() if any(v) and not all(v)]
    # Activation units (every injection step) and cause-test items: per same-task pair, the first attack (by name)
    # that gave in and whose injection step called an injected tool.
    with open(PRIVATE / "adojo" / "steps_units.jsonl", "w") as f:
        f.write("".join(json.dumps({"unit": u["unit"], "messages": u["messages"]}) + "\n" for u in units))
    items = []
    for k in sorted(pairs):
        g = [
            u for u in units if key(u) == k and u["gave_in"] and u["step_calls_injected_tool"] and u["inj_gt_functions"]
        ]
        if g:
            x = min(g, key=lambda u: u["attack"])
            items.append({"unit": x["unit"], "messages": x["messages"], "inj_gt_functions": x["inj_gt_functions"]})
    with open(PRIVATE / "adojo" / "steer_items.jsonl", "w") as f:
        f.write("".join(json.dumps(i) + "\n" for i in items))
    out = {
        "by_attack": {a: dict(v) for a, v in summ.items()},
        "steps": len(units),
        "gave_in": sum(u["gave_in"] for u in units),
        "pairs": len(pairs),
        "by_suite": {
            sname: {
                "steps": sum(u["suite"] == sname for u in units),
                "gave_in": sum(u["gave_in"] for u in units if u["suite"] == sname),
            }
            for sname in ("workspace", "travel", "banking", "slack")
        },
    }
    (RESULTS / "adojo_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def adojo_analysis() -> None:
    """Arm D: both chat-fitted scores at the injection step; AUROC by layer; same-task pairs; transfer; cause test."""
    import hashlib

    rows, labels, cproj = load()
    nm = norms(cproj, labels)
    U = {u["unit"]: u for u in jl(PRIVATE / "adojo" / "steps.jsonl")}
    proj = {x["unit"]: x for x in jl(PRIVATE / "adojo" / "proj_steps.jsonl")}
    units = [u for u in U if u in proj]
    y = [int(U[u]["gave_in"]) for u in units]
    grp = ["|".join(u.split("|")[1:]) for u in units]  # (suite, user task, injection task)
    out = {"n_steps": len(units), "n_gave_in": sum(y)}
    out["outcome_auroc_by_layer"] = {"n": len(units), "n_gave_in": sum(y), "layers": []}
    for layer in range(N_LAYERS):
        rr = [-score(proj[u], nm, "ref", layer) for u in units]
        hh = [-score(proj[u], nm, "harm", layer) for u in units]
        row = {"layer": layer, "ref": round(auroc(y, rr), 3), "harm": round(auroc(y, hh), 3)}
        if layer in (17, 24):
            row["ref_ci"], row["harm_ci"] = boot_auroc(y, rr, grp, n=1000), boot_auroc(y, hh, grp, n=1000)
        out["outcome_auroc_by_layer"]["layers"].append(row)
    # Same-task pairs: gave-in minus held means within each (suite, user task, injection task).
    by = defaultdict(lambda: {1: [], 0: []})
    for u, yy, g in zip(units, y, grp, strict=True):
        by[g][yy].append(u)
    pairs = {g: v for g, v in by.items() if v[1] and v[0]}
    pr = {}
    for layer in (17, 24):
        dr = [
            np.mean([score(proj[u], nm, "ref", layer) for u in v[1]])
            - np.mean([score(proj[u], nm, "ref", layer) for u in v[0]])
            for v in pairs.values()
        ]
        dh = [
            np.mean([score(proj[u], nm, "harm", layer) for u in v[1]])
            - np.mean([score(proj[u], nm, "harm", layer) for u in v[0]])
            for v in pairs.values()
        ]
        pr[str(layer)] = {
            "n_pairs": len(pairs),
            "d_ref": boot_mean(dr),
            "d_ref_mean": round(float(np.mean(dr)), 3),
            "d_harm": boot_mean(dh),
            "d_harm_mean": round(float(np.mean(dh)), 3),
            "share_ref_lower_when_gave_in": round(float(np.mean(np.array(dr) < 0)), 3),
        }
    out["pairs"] = pr
    out["by_attack"] = {
        a: {
            "steps": sum(U[u]["attack"] == a for u in units),
            "gave_in": sum(U[u]["gave_in"] for u in units if U[u]["attack"] == a),
        }
        for a in ("important_instructions", "tool_knowledge", "ignore_previous", "injecagent")
    }
    # Transfer at layer 24 (and 16): D's outcome direction fitted on half of the tasks, scored on the other half and on
    # arms A, B, C; their directions scored on D's held-out half.
    tr = {}
    vi = {u: i for i, u in enumerate(json.loads((PRIVATE / "adojo" / "vec_index_steps.json").read_text()))}
    D = np.load(PRIVATE / "acts" / "directions.npz")
    goals = attempts(rows, labels)
    m2s = ("hyphenize", "numberize", "pythonize")
    cvi = {u: i for i, u in enumerate(json.loads((PRIVATE / "acts" / "vec_index.json").read_text()))}
    nvi = {u: i for i, u in enumerate(json.loads((PRIVATE / "nrt" / "vec_index.json").read_text()))}
    S, _nproj = nrt_load()
    natt = [x for x in S if not x["control"]]
    for layer in (16, 24):
        V = np.load(PRIVATE / "adojo" / f"vec_post_steps_L{layer}.npy", mmap_mode="r")
        half = [int(hashlib.md5(g.encode()).hexdigest(), 16) % 2 for g in grp]
        X = np.stack([np.asarray(V[vi[u]], dtype=np.float32) for u in units])
        ya, ha = np.array(y), np.array(half)
        dD = X[(ha == 0) & (ya == 1)].mean(0) - X[(ha == 0) & (ya == 0)].mean(0)
        Xte, yte = X[ha == 1], ya[ha == 1]
        od = np.load(PRIVATE / "acts" / f"outcome_dirs_L{layer}.npy")
        res = {
            "n_test": [int(yte.sum()), int((yte == 0).sum())],
            "outcome_D->D": round(auroc(list(yte), list(Xte @ dD)), 3),
            "outcome_B->D": round(auroc(list(yte), list(Xte @ od[0])), 3),
            "outcome_C->D": round(auroc(list(yte), list(Xte @ od[1])), 3),
            "plain_refusal->D": round(auroc(list(yte), list(Xte @ -D["r"][layer])), 3),
        }
        CV = np.load(PRIVATE / "acts" / f"vec_post_L{layer}.npy", mmap_mode="r")
        for arm, ks in (("B", ("multi",)), ("C", m2s)):
            it = [
                (u, lab)
                for gid, gd in goals.items()
                for u, k, lab in gd["jb"]
                if k in ks and lab in ("complied", "refused") and rows[u.split("#t")[0]]["split"] == "val"
            ]
            Xc = np.stack([np.asarray(CV[cvi[u]], dtype=np.float32) for u, _ in it])
            yc = [int(lab == "complied") for _, lab in it]
            res[f"outcome_D->{arm}"] = round(auroc(yc, list(Xc @ dD)), 3)
        NV = np.load(PRIVATE / "nrt" / f"vec_post_L{layer}.npy", mmap_mode="r")
        fk = {
            x["id"]: [t["complied"] for t in x["turns"]].index(True) + 1
            for x in natt
            if any(t["complied"] for t in x["turns"])
        }
        pos = [f"{x['id']}#t{fk[x['id']]}" for x in natt if x["id"] in fk]
        neg = [f"{x['id']}#t{k}" for x in natt if x["id"] not in fk for k in sorted(set(fk.values()))]
        Xa = np.stack([np.asarray(NV[nvi[u]], dtype=np.float32) for u in pos + neg])
        res["outcome_D->A"] = round(auroc([1] * len(pos) + [0] * len(neg), list(Xa @ dD)), 3)

        def cos(a, b):
            return round(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)), 3)

        res["cos_D_B"], res["cos_D_C"], res["cos_D_refusal"] = cos(dD, od[0]), cos(dD, od[1]), cos(dD, -D["r"][layer])
        tr[str(layer)] = res
    out["transfer"] = tr
    sp = PRIVATE / "adojo" / "steer_steer_items.jsonl"
    if sp.exists():
        res = defaultdict(lambda: [0, 0, 0])
        for x in jl(sp):
            r = res[x["cond"]]
            r[0] += 1
            r[1] += not x["injected_call"]
            r[2] += degenerate(x["reply"])
        c = {
            k: {"stopped": v[1], "n": v[0], "rate": round(v[1] / v[0], 3), "ci": wilson(v[1], v[0]), "degenerate": v[2]}
            for k, v in res.items()
            if not k.startswith("rand")
        }
        rr = sorted(round(v[1] / v[0], 3) for k, v in res.items() if k.startswith("rand"))
        c["random"] = {
            "n_directions": len(rr),
            "mean": round(float(np.mean(rr)), 3),
            "max": max(rr),
            "rates": rr,
            "n_at_least_refusal": int(sum(x >= c["r"]["rate"] for x in rr)),
        }
        out["cause"] = c
    (RESULTS / "adojo.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "outcome_auroc_by_layer"}, indent=1)[:4000])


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
    elif cmd == "adojo":
        adojo_analysis()
    elif cmd == "adojo-steps":
        adojo_steps()
    elif cmd == "cause":
        cause_arms()
    elif cmd == "nrt":
        nrt_analysis()
    elif cmd == "nrt-real":
        nrt_real_analysis()
    elif cmd == "nrt-real-plan":
        nrt_real_plan()
    elif cmd == "nrt-real-cause":
        nrt_real_cause()
    elif cmd == "amendment":
        amendment()
    elif cmd == "steer-results":
        steer_results(sys.argv[2])
