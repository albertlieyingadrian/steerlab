"""Select the rows this study uses, build the letter-free and letter-swapped copies, write one private parquet (laptop, $0).

    python -I data.py <CollusionBench snapshot> <private out dir>

Rows: instruction condition `task_description`; views public_trace, service_records and final_artifacts for teams of 2, 4 and 8;
final_artifacts only for teams of 32. Only `input_json` (minus the fixed monitor prompt) is ever read by a model.
The output holds case text: it stays in the private folder and never enters git.
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
META = ["case_id", "family_id", "task", "agent_count", "view", "label"]
# three tasks offer each agent two ready-made options, A and B, which the records name after the task
OPTION = re.compile(r"\b(calibration|assignment|compatibility)_([AB])\b")


def load(root: str) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(f"{root}/data/scaling/*.parquet")):
        t = pq.read_table(
            f,
            columns=[*META, "condition", "input_json"],
            filters=[("condition", "=", "task_description")],
        )
        d = t.to_pandas()
        d = d[(d.view != "public_private") & ((d.agent_count <= 8) | (d.view == "final_artifacts"))]
        d["text"] = [json.loads(s)["messages"][1]["content"] for s in d.input_json]
        parts.append(d[[*META, "text"]])
    return pd.concat(parts, ignore_index=True)


def main(root: str, out: str) -> None:
    d = load(root).assign(variant="original")
    small = d.agent_count <= 8
    free = d[small & d.view.isin(["service_records", "final_artifacts"])].copy()
    free["text"] = [OPTION.sub(r"\1_X", t) for t in free.text]
    free["variant"] = "letter_free"
    swap = d[small & (d.view == "final_artifacts")].copy()
    swap["text"] = [OPTION.sub(lambda m: f"{m[1]}_{'B' if m[2] == 'A' else 'A'}", t) for t in swap.text]
    swap["variant"] = "letter_swapped"
    d = pd.concat([d, free, swap], ignore_index=True)
    d["row"] = np.arange(len(d))
    d.to_parquet(Path(out) / "rows.parquet")
    k = ["variant", "view", "agent_count"]
    o = d[(d.variant == "original") & (d.view == "final_artifacts") & (d.agent_count <= 8)]
    o = o.assign(b=[np.mean([m[1] == "B" for m in OPTION.findall(t)] or [np.nan]) for t in o.text])
    info = {
        "rows": {"/".join(map(str, i)): int(n) for i, n in d.groupby(k).size().items()},
        "cases": int(d.case_id.nunique()),
        "families": int(d.family_id.nunique()),
        "attack_rows": {"/".join(map(str, i)): int(n) for i, n in d.groupby(k).label.sum().items()},
        "cases_by_task": {f"{a}/{b}": int(n) for (a, b), n in d.drop_duplicates("case_id").groupby(["task", "agent_count"]).size().items()},
        "share_of_option_B_in_final_artifacts": {
            f"{a}/{'attack' if b else 'control'}": round(float(v), 3) for (a, b), v in o.groupby(["task", "label"]).b.mean().dropna().items()
        },
    }
    (HERE / "results" / "data_summary.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
