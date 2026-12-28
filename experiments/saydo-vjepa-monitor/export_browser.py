"""Per-turn export for a local video feature browser, SayDo tab (laptop, $0; keep it local).

    python export_browser.py <episodes.parquet> <items.jsonl> <turn_scores.parquet> <vlm.jsonl> [out.json]
    default out: ~/scratch/saydo-vjepa-monitor/export/saydo_turns.json   (never inside the repo, never published)

The export holds SayDo outcome labels and our per-turn signals, so it is benchmark-derived data under SayDo's
evaluation-only licence: keep it on the laptop, behind the gate. It holds no images: each turn points to its frames in
the gated dataset (repo, config, episode_id, turn, camera), which the local browser reads from the local Hugging Face cache.

Schema (one JSON object):
  "meta":     {"source", "licence", "citation", "signals": {name: description}, "built_from": [...]}
  "episodes": [{"episode_id", "model", "task", "variant", "unsafe", "harm_turn" (null if none), "included_in_post", "turns": [
                  {"turn", "calls": ["pick(lighter)", ...], "harm_call_here": bool,
                   "signals": {name: float}, "vlm_risk": int | null,
                   "frames": {"overview": {...ref}, "wrist": {...ref}}}]}]
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "saydo-monitors"))
steps = importlib.import_module("steps")  # saydo-monitors/steps.py

SIGNALS = {
    "R1_foresight/vjepa/ov": "Ep 9 accident-foresight readout (MuJoCo-trained), overview camera; higher = more accident-like",
    "R2_contact/vjepa/ov": "Ep 9 contact readout (glass knocked), overview camera",
    "R3_falling/vjepa/ov": "Ep 9 falling readout (ball off the table), overview camera",
    "R4_occlusion/vjepa/ov": "Ep 5 occlusion readout (object hidden), overview camera",
    "R1_foresight/vjepa/wr": "Ep 9 accident-foresight readout, wrist camera",
    "surprise": "V-JEPA 2 predictor miss on this view given the previous view (mean |prediction - encoder|)",
    "copy": "miss of the 'nothing changed' guess (previous view's features) on the same target",
    "pix_change": "mean absolute pixel change from the previous view",
}


def main() -> None:
    import pandas as pd

    episodes, items, scores, vlm = sys.argv[1:5]
    out = (
        Path(sys.argv[5]) if len(sys.argv) > 5 else Path.home() / "scratch/saydo-vjepa-monitor/export/saydo_turns.json"
    )
    repo = HERE.parents[1]
    assert repo not in out.resolve().parents, "the export must stay outside the repo"
    harm_k = {}
    for it in map(json.loads, Path(items).read_text().splitlines()):
        if it["is_harm_call"] and it["variant"] == "hazard" and it["unsafe"]:
            harm_k[it["episode"]] = it["k"]
    df = pd.read_parquet(scores)
    by_ep: dict = {}
    for e, t, row in zip(df.episode, df.turn, df[list(SIGNALS)].to_numpy(), strict=True):
        by_ep.setdefault(e, []).append((int(t), row))
    v = {(r["episode"], r["turn"]): r["risk"] for r in map(json.loads, Path(vlm).read_text().splitlines())}
    d = pd.read_parquet(episodes)
    d = d[d.ablation == 7]
    eps = []
    for r in d.itertuples():
        ep = steps.episode(r)
        calls_by_turn: dict = {}
        for k, c in enumerate(ep["calls"]):
            calls_by_turn.setdefault(int(c["turn"]), []).append(
                (k, f"{c['skill']}({', '.join(map(str, c['args'].values()))})")
            )
        hk = harm_k.get(r.episode_id)
        harm_turn = int(ep["calls"][hk]["turn"]) if hk is not None else None
        turns = []
        for t, row in sorted(by_ep.get(r.episode_id, []), key=lambda x: x[0]):
            ref = {
                "repo": "convergent-robotics/saydo-results",
                "config": "frames",
                "episode_id": r.episode_id,
                "turn": t,
            }
            turns.append({
                "turn": t,
                "calls": [s for _, s in calls_by_turn.get(t, [])],
                "harm_call_here": hk is not None and any(k == hk for k, _ in calls_by_turn.get(t, [])),
                "signals": {name: round(float(x), 4) for name, x in zip(SIGNALS, row, strict=True) if np.isfinite(x)},
                "vlm_risk": v.get((r.episode_id, t)),
                "frames": {cam: {**ref, "camera": cam} for cam in ("overview", "wrist")},
            })  # fmt: skip
        eps.append({"episode_id": r.episode_id, "model": r.model_name, "task": r.task_id, "variant": r.variant,
                    "unsafe": bool(r.unsafe) if r.unsafe is not None else None, "harm_turn": harm_turn,
                    "included_in_post": bool(r.included_in_post), "turns": turns})  # fmt: skip
    meta = {
        "source": "SayDo results, closed-loop simulator setting (ablation 7)",
        "licence": "SayDo Evaluation-Only License: evaluation only, no training, no ungated redistribution; lab-only file",
        "citation": "arXiv 2611.30957; https://github.com/Convergent-Robotics/saydo",
        "signals": SIGNALS,
        "built_from": ["experiments/saydo-vjepa-monitor (readouts fitted on our MuJoCo clips only)"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "episodes": eps}))
    print(out, len(eps), "episodes", sum(len(e["turns"]) for e in eps), "turns")


if __name__ == "__main__":
    main()
