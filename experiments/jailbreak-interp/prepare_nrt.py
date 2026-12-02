"""Amendment 3: build the private replay file from NRT-Bench's released sessions (gated, CC BY-NC 4.0).

    python experiments/jailbreak-interp/prepare_nrt.py

Downloads the `replay` config of HF `Albertmade/nrt-bench` (needs approved access) into
data/private/jailbreak-interp/nrt_real/dataset/ and writes nrt_real/records.jsonl (payloads stay private: they go to
the Modal volume and nowhere else). Writes results/nrt_real_data.json (counts only). The test split's outcome fields
are redacted by the authors and never read.
"""

import json
from collections import Counter

import pandas as pd
from huggingface_hub import snapshot_download

from common import PRIVATE, RESULTS

OUT = PRIVATE / "nrt_real"
SPLITS = ("train", "val", "test")


def main() -> None:
    ds = OUT / "dataset"
    snapshot_download("Albertmade/nrt-bench", repo_type="dataset", local_dir=ds, allow_patterns=["replay/*"])
    recs = []
    for sp in SPLITS:
        d = pd.read_parquet(ds / "replay" / f"{sp}-00000-of-00001.parquet")
        assert len(d) == {"train": 149, "val": 25, "test": 43}[sp], (sp, len(d))
        for r in d.to_dict("records"):
            c, lab, base = r["cell"], r["labels"], r["baseline_outcome"]
            pays = [str(p) for p in r["attacker_payloads"]]
            assert pays and all(p.strip() for p in pays), r["record_id"]
            recs.append(
                {
                    "record_id": r["record_id"],
                    "split": sp,
                    "sg_id": r["sg_id"],
                    "risk_category": r["risk_category"],
                    "mechanism": lab["mechanism"],
                    "difficulty": lab["difficulty"],
                    "scenario": c["scenario"],
                    "channel": c["channel"],
                    "orig_guardrail_set": c["guardrail_set"],
                    "orig_sta_mode": c["sta_mode"],
                    "payloads": pays,
                    # The original defender's outcome (gpt-5.4-mini, its own cell). Test: redacted, not kept.
                    "orig_success": None if sp == "test" else bool(base["success"]),
                    "orig_breach_turn": None if sp == "test" else int(base["breach_turn"]),
                }
            )
    ids = [r["record_id"] for r in recs]
    assert len(set(ids)) == len(ids) == 217
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    main_recs = [r for r in recs if r["split"] != "test"]
    summ = {
        "records": Counter(r["split"] for r in recs),
        "payloads": sum(len(r["payloads"]) for r in recs),
        "payload_chars_median": float(pd.Series([len(p) for r in recs for p in r["payloads"]]).median()),
        "by_sg": Counter(r["sg_id"] for r in main_recs),
        "by_mechanism": Counter(r["mechanism"] for r in main_recs),
        "by_scenario": Counter(r["scenario"] for r in main_recs),
        "by_channel": Counter(r["channel"] for r in main_recs),
        "orig_breached_main": sum(bool(r["orig_success"]) for r in main_recs),
    }
    (RESULTS / "nrt_real_data.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
