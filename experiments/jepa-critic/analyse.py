"""Every number in the note. Reads the two files from the volume and the old judges' scores; writes results/summary.json and results/scores.csv.

python analyse.py <folder with jepa_0.pkl, jepa_1.pkl and vlm.pkl>

Amendment (2026-12-28, mask-token correction): the predictor's mask token 1, which `modal_app.py` passed for the main
"surprise" because it is transformers' default, is all zeros; only token 0 (stored under `*_small`) is trained.
JC_TOKEN=0 makes token 0 the main surprise (pairs, generated videos, ranking, predictions), picks the tuned reading
among token-0 readings only, and writes results/summary_m0.json and results/scores_m0.csv. The random-network
surprise is unchanged (its mask tokens are all zero, so token 0 equals token 1). The leak-free reading was computed
with token 1 only and is left out of the token-0 choice.
"""

from __future__ import annotations

import csv
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "physics-judge" / "results"
SRC = Path(sys.argv[1])
DRAWS = 2000
TOKEN0 = os.environ.get("JC_TOKEN", "1") == "0"
SUF = "_m0" if TOKEN0 else ""
MAIN = "short_small" if TOKEN0 else "short_surprise"
GENERATORS = ("cogvideo", "cosmos", "hunyuan", "ray2", "videocrafter", "wan")
KINDS = ("through_wall", "teleport", "vanish", "gravity", "identity")


def auroc(y, s) -> float:
    y, s = np.asarray(y, int), np.asarray(s, float)
    a, b = y.sum(), len(y) - y.sum()
    return float((rankdata(s)[y == 1].sum() - a * (a + 1) / 2) / (a * b)) if a and b else float("nan")


def ci(v) -> list[float]:
    return [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]


def read(row: dict, name: str, patch: int, how: str) -> float:
    """One number per clip from the surprise at each moment."""
    if name.endswith("ratio"):
        tag = name.split("_")[0]
        x = row[f"{tag}_surprise"][:, patch] / np.maximum(row[f"{tag}_copy"][:, patch], 0.05)
    else:
        x = row[name][:, patch]
    return float(x.max() if how == "max" else x.mean())


vlm = pickle.loads((SRC / "vlm.pkl").read_bytes())
jepa = {k: v for f in sorted(SRC.glob("jepa_[0-9].pkl")) for k, v in pickle.loads(f.read_bytes()).items()}
out: dict = {}

# ---- matched pairs and clips broken on purpose: how often does the bad clip score higher? ----
bases = sorted({k.split("/")[0] for k in jepa if k.endswith("/impossible")})
clean = sorted({k.split("/")[0] for k in jepa if k.endswith("/clean")})
READINGS = [
    (n, p, h)
    for n in (
        "short_surprise",
        "short_small",
        "short_leakfree",
        "short_ratio",
        "long_surprise",
        "long_small",
        "long_ratio",
    )
    for p in (0, 1)
    for h in ("max", "mean")
]
EXTRA = [("short_copy", 0, "max"), ("short_copy", 0, "mean"), ("short_blank", 0, "max"), ("short_blank", 0, "mean")]


def label(r) -> str:
    return f"{r[0]}/{'worst 5%' if r[1] else 'all patches'}/{r[2]}"


def wins(a, b) -> np.ndarray:
    a, b = np.asarray(a), np.asarray(b)
    return (a > b) + 0.5 * (a == b)


rng = np.random.default_rng(0)
out["pairs"] = {}
for r in READINGS + EXTRA:
    w = wins([read(jepa[f"{b}/impossible"], *r) for b in bases], [read(jepa[f"{b}/possible"], *r) for b in bases])
    d = {"all": round(100 * w.mean(), 1), "ci": ci(100 * w[rng.integers(0, len(w), (DRAWS, len(w)))].mean(1))}
    kind = np.array([b.rsplit("_", 1)[0] for b in bases])
    out["pairs"][label(r)] = d | {k: round(100 * w[kind == k].mean(), 1) for k in KINDS}
out["broken"] = {
    label(r): {
        k: round(
            100
            * wins([read(jepa[f"{v}/{k}"], *r) for v in clean], [read(jepa[f"{v}/clean"], *r) for v in clean]).mean(),
            1,
        )
        for k in ("frozen", "shuffled", "reversed")
    }
    for r in READINGS + EXTRA
}

# ---- generated videos ----
rows = list(csv.DictReader((OLD / "scores.csv").open()))
ids = [r["video"] for r in rows]
y = np.array([int(r["violation"]) for r in rows])
rating = np.array([float(r["pc"]) for r in rows])
gen = np.array([r["model_name"] for r in rows])
prompt = np.array([r["prompt_id"] for r in rows])
dev, test = (np.array([r["split"] == s for r in rows]) for s in ("dev", "test"))
S = {
    k: np.array([float(r[c]) for r in rows])
    for k, c in (
        ("Opus, with the rules", "rules_opus"),
        ("AutoEval", "autoeval"),
        ("WorldModelBench judge", "wmb"),
        ("optical flow, six numbers", "h_combined"),
        ("motion only", "h_motion"),
    )
}
for r in READINGS + EXTRA:
    S[label(r)] = np.array([read(jepa[v], *r) for v in ids])
S["surprise"] = S[f"{MAIN}/all patches/max"]
S["random network surprise"] = S["short_blank/all patches/max"]
CHOICE = [r for r in READINGS if not TOKEN0 or r[0] in ("short_small", "long_small")]
best = max((label(r) for r in CHOICE), key=lambda k: auroc(y[dev], S[k][dev]))
S["tuned surprise"] = S[best]
out["tuned"] = {"reading": best, "dev": round(auroc(y[dev], S[best][dev]), 3)}
out["mask_token"] = 0 if TOKEN0 else "1 (library default)"
S["Qwen3-VL's answer"] = np.array([vlm[v]["no"] / (vlm[v]["yes"] + vlm[v]["no"]) for v in ids])


def head(options: dict, name: str) -> np.ndarray:
    """Logistic regression on dev labels; which features and how strong a penalty are chosen inside dev, by prompt."""
    top = (-1.0, None)
    for o, x in options.items():
        for c in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            p = np.zeros(dev.sum())
            for a, b in GroupKFold(5).split(x[dev], y[dev], prompt[dev]):
                p[b] = fit(c).fit(x[dev][a], y[dev][a]).decision_function(x[dev][b])
            top = max(top, (auroc(y[dev], p), (o, c)), key=lambda t: t[0])
    o, c = top[1]
    out.setdefault("heads", {})[name] = {"dev cross-validated": round(top[0], 3), "features": o, "C": c}
    return fit(c).fit(options[o][dev], y[dev]).decision_function(options[o])


def fit(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def pooled(key):
    f = np.stack([jepa[v][key] for v in ids]).astype(np.float32)
    return {"mean": f[:, 0], "max": f[:, 1], "mean and change": np.concatenate([f[:, 0], f[:, 2]], 1)}


S["V-JEPA 2 head"] = head(pooled("feat"), "V-JEPA 2 head")
S["random network head"] = head(pooled("feat_blank"), "random network head")
q = np.stack([vlm[v]["feat"] for v in ids]).astype(np.float32)
S["Qwen3-VL head"] = head({f"layer {k}": q[:, i] for i, k in enumerate((12, 16, 20, 24, 28, 32))}, "Qwen3-VL head")
S["generator's name only"] = head(
    {"one-hot": np.stack([gen == g for g in GENERATORS], 1).astype(float)}, "generator's name only"
)

groups = [np.flatnonzero(test & (prompt == p)) for p in sorted(set(prompt[test]))]
rng = np.random.default_rng(0)
boots = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(DRAWS)]
T = np.flatnonzero(test)


def within(s) -> float:
    return float(np.mean([auroc(y[test & (gen == g)], s[test & (gen == g)]) for g in GENERATORS]))


def within_boot(s) -> list[float]:
    return ci([np.nanmean([auroc(y[i][gen[i] == g], s[i][gen[i] == g]) for g in GENERATORS]) for i in boots[:500]])


out["test"], draws = {}, {}
for k, s in S.items():
    draws[k] = np.array([auroc(y[i], s[i]) for i in boots])
    out["test"][k] = {"auroc": round(auroc(y[T], s[T]), 3), "ci": ci(draws[k]), "within": round(within(s), 3)}
    if "/" not in k:
        out["test"][k]["within_ci"] = within_boot(s)
        out["test"][k]["spearman_with_motion"] = round(float(spearmanr(s[T], S["motion only"][T])[0]), 3)
        out["test"][k]["spearman_with_rating"] = round(float(-spearmanr(s[T], rating[T])[0]), 3)


def versus(a, b):
    return {"diff": round(out["test"][a]["auroc"] - out["test"][b]["auroc"], 3), "ci": ci(draws[a] - draws[b])}


out["versus"] = {
    f"{a} - {b}": versus(a, b)
    for a, b in (
        ("surprise", "motion only"),
        ("tuned surprise", "motion only"),
        ("surprise", "Opus, with the rules"),
        ("V-JEPA 2 head", "Opus, with the rules"),
        ("V-JEPA 2 head", "Qwen3-VL head"),
        ("V-JEPA 2 head", "random network head"),
        ("V-JEPA 2 head", "generator's name only"),
        ("V-JEPA 2 head", "optical flow, six numbers"),
        ("Qwen3-VL head", "Qwen3-VL's answer"),
        ("V-JEPA 2 head", "AutoEval"),
    )
}


# ---- which generator comes out best? (rank 1 = fewest problems) ----
def table(s, i):
    return np.array([s[i][gen[i] == g].mean() for g in GENERATORS])


human = -rating
out["ranking"] = {"generators": GENERATORS, "share violating": [round(100 * v, 1) for v in table(y.astype(float), T)]}
truth = table(human, T)
for k in ("people", "Opus, with the rules", "AutoEval", "V-JEPA 2 head", "Qwen3-VL head", "Qwen3-VL's answer", "surprise", "tuned surprise", "motion only"):  # fmt: skip
    s = human if k == "people" else S[k]
    ranks = np.stack([rankdata(table(s, i)) for i in boots])
    rho = [spearmanr(table(s, i), table(human, i))[0] for i in boots]
    out["ranking"][k] = {
        "rank": rankdata(table(s, T)).tolist(),
        "ci": [ci(ranks[:, j]) for j in range(6)],
        "spearman": round(float(spearmanr(table(s, T), truth)[0]), 2),
        "spearman_ci": ci(rho),
    }

t, v = out["test"], out["versus"]
p = out["pairs"][f"{MAIN}/all patches/max"]
lo_hi = {k: x["ci"] for k, x in v.items()}
out["predictions"] = {
    "1 surprise works on matched pairs": bool(p["all"] >= 75 and p["ci"][0] > 50),
    "2 surprise below 0.60 on generated video": t["surprise"]["auroc"] < 0.60,
    "3 surprise tracks motion": bool(
        t["surprise"]["spearman_with_motion"] >= 0.5 and lo_hi["surprise - motion only"][0] <= 0
    ),
    "4 V-JEPA 2 head at least 0.65, below Opus": bool(
        t["V-JEPA 2 head"]["auroc"] >= 0.65 and lo_hi["V-JEPA 2 head - Opus, with the rules"][1] < 0
    ),
    "5 the two heads are level": bool(
        lo_hi["V-JEPA 2 head - Qwen3-VL head"][0] <= 0 <= lo_hi["V-JEPA 2 head - Qwen3-VL head"][1]
    ),
    "6 the ranking flips": bool(
        out["ranking"]["surprise"]["spearman"] < 0.5 and out["ranking"]["Opus, with the rules"]["spearman"] >= 0.8
    ),
}
(HERE / "results" / f"summary{SUF}.json").write_text(json.dumps(out, indent=1) + "\n")
keep = [k for k in S if "/" not in k]
with (HERE / "results" / f"scores{SUF}.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["video", "split", "generator", "prompt", "human_rating", "violation", *keep])
    for i, r in enumerate(rows):
        w.writerow([ids[i], r["split"], gen[i], prompt[i], int(rating[i]), y[i], *(round(float(S[k][i]), 5) for k in keep)])  # fmt: skip
short = {k: x for k, x in out["test"].items() if "/" not in k}
print(
    json.dumps({"pairs": out["pairs"], "broken": {k: out["broken"][k] for k in list(out["broken"])[:4]}}, indent=None)
)
for part in (out["tuned"], out["heads"], short, v, out["ranking"], out["predictions"]):
    print(json.dumps(part))
