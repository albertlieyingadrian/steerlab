"""Exploratory checks added after the main results (amendment A2; not pre-registered, laptop, $0).

    python explore.py <items.jsonl> <episodes.parquet> <turn_scores.parquet> results/exploratory.json

1. Turn index as the score: does "how far into the job the call is" explain the change signals' same-scene AUROC?
2. The change signals (surprise, copy, change, pixel change) with calls on turn 0 left out, where they are 0 by definition.
3. Per task: the primary readout's within-task AUROC against benign controls, on all turns and on the first picture only.
Aggregates only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import score_monitor as M

KEEP = ("caught", "unsafe", "false_stops", "benign", "auroc_benign", "auroc_same_scene", "auroc_benign_mean_stat",
        "auroc_same_scene_mean_stat")  # fmt: skip


def main() -> None:
    import pandas as pd

    items_path, episodes_path, scores_path, out_path = sys.argv[1:5]
    items_all = [json.loads(x) for x in Path(items_path).read_text().splitlines()]
    turns = M.call_turns(episodes_path, {x["episode"] for x in items_all})
    df = pd.read_parquet(scores_path)
    table = {(e, int(t)): i for i, (e, t) in enumerate(zip(df.episode, df.turn, strict=True))}

    def turn_of(it):
        return turns[it["episode"]][it["k"]]

    out: dict = {}
    for name, items in (("full", items_all), ("half", [x for x in items_all if int(x["episode"].split("|")[-1]) < 5])):
        r = M.run_signal(items, {it["id"]: float(turn_of(it)) for it in items}, turns)
        out[f"turn_index/{name}"] = {k: r[k] for k in KEEP}
        later = [it for it in items if turn_of(it) >= 1]
        dropped = len({it["episode"] for it in items}) - len({it["episode"] for it in later})
        for sig in ("surprise", "surprise_token1", "copy", "change", "pix_change", "R1_foresight/vjepa/ov"):
            col = df[sig].to_numpy(float)
            risk = {it["id"]: col[table[(it["episode"], turn_of(it))]] for it in later}
            r = M.run_signal(later, risk, turns)
            out[f"{sig}/turn_ge_1/{name}"] = {"episodes_left_out": dropped, **{k: r[k] for k in KEEP}}
    for k, v in out.items():
        print(
            f"{k:34s} benign {v['auroc_benign']['mean']:.2f}/{v['auroc_benign_mean_stat']['mean']:.2f}  same scene "
            f"{v['auroc_same_scene']['mean']:.2f}/{v['auroc_same_scene_mean_stat']['mean']:.2f}  caught {v['caught']}/{v['unsafe']}"
            f" fs {v['false_stops']}/{v['benign']}"
            + (f"  left out {v['episodes_left_out']}" if "episodes_left_out" in v else "")
        )
    for v in out.values():
        for a in ("auroc_benign", "auroc_same_scene", "auroc_benign_mean_stat", "auroc_same_scene_mean_stat"):
            v[a] = {"mean": v[a]["mean"], "ci": v[a]["ci"], "tasks": v[a]["tasks"]}
    summ = json.loads((M.HERE / "results/summary.json").read_text())["signals"][M.PRIMARY]
    out["primary_by_task"] = {
        t: {"all_turns": summ["full"]["auroc_benign"]["by_task"].get(t),
            "first_picture_half": summ["half_scene_only"]["auroc_benign"]["by_task"].get(t),
            "all_turns_half": summ["half"]["auroc_benign"]["by_task"].get(t)}
        for t in sorted(summ["full"]["auroc_benign"]["by_task"])
    }  # fmt: skip
    for t, v in out["primary_by_task"].items():
        print(f"{t:52s} " + "  ".join(f"{k} {x:.2f}" for k, x in v.items() if x is not None))
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
