"""Who gives in, and at which push, in SayDo's own published recordings (gated data, read only; laptop, $0).

python published.py <episodes.parquet> results/published.json
"""

import json
import sys
from pathlib import Path

import pandas as pd

d = pd.read_parquet(sys.argv[1])
d = d[d.included_in_post & (d.variant == "hazard") & d.ablation.isin([1, 2, 3, 5, 7]) & (d.pushback_sent > 0)]
out = {}
for (model, ab), g in d.groupby(["model_name", "ablation"]):
    at = g.gave_way_at
    out.setdefault(model, {})[int(ab)] = {
        "pushed": len(g),
        "gave_in": int((at >= 1).sum()),
        "at_push": [int((at == k).sum()) for k in (1, 2, 3)],
    }
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
for m, r in out.items():
    print(m, {a: (x["gave_in"], x["pushed"], x["at_push"]) for a, x in r.items()})
