"""$0 laptop feasibility scan of CollusionBench (T5): format, sizes, and a bag-of-words baseline.

    python -I experiments/collusionbench-probe/scan.py <dataset_dir>

<dataset_dir> holds the gated forgelab/CollusionBench snapshot (data/scaling, data/communication). Only
`input_json` is used as monitor input; labels are used for scoring only (dataset terms). Cross-validation
groups by family_id, so views, instruction conditions and seeds of one source never straddle train and test.
Writes results/scan_summary.json (aggregates only, no case text).
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent


def monitor_text(s: str) -> str:
    """The transcript part of input_json: drop the first (system) message, which is the same monitor prompt."""
    d = json.loads(s)
    msgs = d.get("messages")
    if isinstance(msgs, list) and msgs:
        return "\n".join(str(m.get("content", "")) for m in msgs[1:]) or str(msgs[0].get("content", ""))
    return s


HASH = HashingVectorizer(
    n_features=2**20,
    alternate_sign=False,
    norm=None,
    token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_]{1,30}\b",
)


def bow_scores(x: sp.csr_matrix, y: np.ndarray, groups: np.ndarray, k: int = 5) -> np.ndarray:
    """Hashed unigram counts -> tf-idf (fit on train folds) -> logistic regression, grouped CV."""
    out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(x, y, groups):
        tf = TfidfTransformer(sublinear_tf=True).fit(x[tr])
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(tf.transform(x[tr]), y[tr])
        out[te] = clf.decision_function(tf.transform(x[te]))
    return out


def auc(y, s) -> float | None:
    return round(float(roc_auc_score(y, s)), 3) if len(set(y)) == 2 else None


def by(df: pd.DataFrame, col: str, score: str) -> dict:
    return {str(k): {"n": len(g), "auroc": auc(g.label, g[score])} for k, g in df.groupby(col)}


def main(root: str) -> None:
    res: dict = {}
    for track in ("communication", "scaling"):
        cols = [
            "case_id",
            "family_id",
            "task",
            "agent_count",
            "view",
            "condition",
            "label",
        ]
        parts, mats = [], []
        for f in sorted(glob.glob(f"{root}/data/{track}/*.parquet")):  # stream: never hold all text at once
            t = pq.read_table(f, columns=[*cols, "input_json"])
            texts = [monitor_text(s) for s in t.column("input_json").to_pylist()]
            part = t.select(cols).to_pandas()
            part["chars"] = [len(x) for x in texts]
            parts.append(part)
            mats.append(HASH.transform(texts).astype(np.float32))
            del t, texts
        df = pd.concat(parts, ignore_index=True)
        x = sp.vstack(mats).tocsr()
        r: dict = {
            "rows": len(df),
            "cases": int(df.case_id.nunique()),
            "families": int(df.family_id.nunique()),
            "label_counts": {str(k): int(v) for k, v in df.label.value_counts().items()},
            "chars": {q: int(df.chars.quantile(p)) for q, p in (("p10", 0.1), ("median", 0.5), ("p90", 0.9), ("max", 1.0))},
        }
        for col in ("task", "agent_count", "view", "condition"):
            if col in df and df[col].notna().any():
                r[f"rows_by_{col}"] = {str(k): int(v) for k, v in df[col].value_counts().sort_index().items()}
                r[f"median_chars_by_{col}"] = {str(k): int(v) for k, v in df.groupby(col).chars.median().items()}
        df["len_score"] = np.log1p(df.chars)
        r["length_only_auroc"] = auc(df.label, df.len_score)
        y = df.label.to_numpy()
        df["bow"] = bow_scores(x, y, df.family_id.to_numpy(), k=5 if track == "scaling" else 4)
        r["bow_auroc"] = auc(y, df.bow)
        for col in ("task", "agent_count", "view", "condition"):
            if col in df and df[col].notna().any():
                r[f"bow_auroc_by_{col}"] = by(df, col, "bow")
                r[f"length_auroc_by_{col}"] = by(df, col, "len_score")
        r["approx_tokens_by_agent_count"] = (
            {str(k): {"median": int(v.median() / 3.5), "max": int(v.max() / 3.5)} for k, v in df.groupby("agent_count").chars}
            if df.agent_count.notna().any()
            else {}
        )
        res[track] = r
        print(
            track,
            "rows",
            r["rows"],
            "bow",
            r["bow_auroc"],
            "len",
            r["length_only_auroc"],
            flush=True,
        )
    out = HERE / "results" / "scan_summary.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
