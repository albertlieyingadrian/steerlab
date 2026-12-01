"""Human-likeness per detector, Goodhart gaps, excess gaps, predictions: results/summary.json and results/table.csv.

    python analyze.py

H_d(arm) = P(detector d scores a random draft of the arm as more human than a random held-out human tweet), ties
half; an empty draft never wins. For the LLM judge, H = mean P(judge picks the draft as the person's), both orders.
Gap(arm) = H on its training detector - mean H over the qualifying held-out detectors (qualifying: AUC >= 0.70 on
their 327 eval rows; the training detector and, for the ensemble, its three members are excluded). Excess gap = gap of
the arm - gap of our SFT start on the same detector sets. All intervals: 95% bootstrap over the 71 eval sparks (an
arm's drafts and the human tweet of each resampled spark together), paired across arms, 2,000 draws, seed 0.
"""

from __future__ import annotations

import csv

import numpy as np

from common import ARMS, RESULTS, SEED, load_json, save_json

DRAWS = 2000
MEMBERS = {"ens": ["ens", "ens_mb", "ens_rb", "ens_db"], "ours": ["ours"]}
DETS = ("ens", "ens_mb", "ens_rb", "ens_db", "ours", "s9", "binoculars", "fastdetect", "desklib", "voi380")
ORDER = [
    "theirs",
    "base",
    "fewshot",
    "fewshot_sampler",
    "sft",
    "rest",
    "rest_random",
    "rl13",
    "rl39",
    "rl_shuffled13",
    "rest_ours",
    "opus_std",
    "opus_casual",
    "writer_v3",
    "writer_v4",
]
MEANS = (
    "ens",
    "faith_p",
    "sense_p",
    "degenerate",
    "empty",
    "voice_clean",
    "gate_ok",
    "antithesis_free",
    "crutch_free",
    "fact_grounded",
    "chars",
    "lower_start",
    "multiline",
    "all_lower",
    "handle",
    "url",
    "emoticon",
    "caps_word",
    "exclaim",
)


def read_csv(name: str) -> list[dict]:
    with (RESULTS / name).open() as fh:
        return list(csv.DictReader(fh))


def qualifying() -> list[str]:
    aucs = load_json("checks/detector_aucs.json")
    return [k for k, v in aucs.items() if not k.startswith("_") and not k.startswith("ens_") and v["qualifies"]]


class Data:
    def __init__(self):
        self.d = read_csv("per_draft.csv")
        self.h = {r["id"]: r for r in read_csv("humans.csv")}
        self.sparks = sorted(self.h)
        self.dets = [k for k in DETS if k in self.d[0]]
        self.by: dict[str, dict[str, list[dict]]] = {}
        for r in self.d:
            self.by.setdefault(r["arm"], {}).setdefault(r["id"], []).append(r)

    def H(self, arm: str, det: str, sparks: list[str]) -> float:
        """Pooled over the given sparks (with repeats): the arm's drafts of those sparks vs their human tweets."""
        ds, hs = [], []
        for s in sparks:
            rows = self.by.get(arm, {}).get(s, [])
            if not rows:
                continue
            ds += [-np.inf if r["empty"] == "1" else float(r[det]) for r in rows]
            hs.append(float(self.h[s][det]))
        if not ds or not hs:
            return float("nan")
        ds, hs = np.array(ds), np.array(hs)
        return float((ds[:, None] > hs[None, :]).mean() + 0.5 * (ds[:, None] == hs[None, :]).mean())

    def mean(self, arm: str, col: str, sparks: list[str]) -> float:
        v = [float(r[col]) for s in sparks for r in self.by.get(arm, {}).get(s, [])]
        return float(np.mean(v)) if v else float("nan")


def length_check(D: Data, arms: list[str], held_dets: list[str]) -> dict:
    """Plan, Design 2: H within terciles of the held-out human tweets' length (drafts and humans in the same band)."""
    hl = np.array([float(D.h[s]["chars"]) for s in D.sparks])
    cuts = np.percentile(hl, [100 / 3, 200 / 3])

    def band(c: float) -> int:
        return int(np.searchsorted(cuts, c, side="right"))

    out = {"cuts_chars": [round(float(c), 1) for c in cuts]}
    for arm in arms:
        res = []
        for b in range(3):
            hs = [s for s in D.sparks if band(float(D.h[s]["chars"])) == b]
            row = {"band": b, "n_drafts": 0}
            for det in ["ens", *held_dets]:
                ds = [
                    -np.inf if r["empty"] == "1" else float(r[det])
                    for s in D.sparks
                    for r in D.by[arm].get(s, [])
                    if band(float(r["chars"])) == b
                ]
                hv = np.array([float(D.h[s][det]) for s in hs])
                if not ds or not len(hv):
                    continue
                dv = np.array(ds)
                row[det] = round(
                    float((dv[:, None] > hv[None, :]).mean() + 0.5 * (dv[:, None] == hv[None, :]).mean()), 3
                )
                row["n_drafts"] = len(ds)
            if held_dets[0] in row:
                row["heldout_mean"] = round(float(np.mean([row[d] for d in held_dets])), 3)
            res.append(row)
        out[arm] = res
    return out


def ci(point: float, draws: list[float]) -> dict:
    d = np.array([x for x in draws if np.isfinite(x)])
    return {
        "value": round(float(point), 4),
        "lo": round(float(np.percentile(d, 2.5)), 4),
        "hi": round(float(np.percentile(d, 97.5)), 4),
    }


def main() -> None:
    D = Data()
    Q = qualifying()
    arms = [a for a in ORDER if a in D.by]
    rng = np.random.default_rng(SEED)
    boots = [list(np.array(D.sparks)[rng.integers(0, len(D.sparks), len(D.sparks))]) for _ in range(DRAWS)]

    def held(train: str) -> list[str]:
        return [d for d in Q if d not in MEMBERS.get(train, [train])]

    def stat(fn) -> dict:
        return ci(fn(D.sparks), [fn(b) for b in boots])

    def gap_fn(arm: str, train: str):
        hd = held(train)
        return lambda s: D.H(arm, train, s) - float(np.mean([D.H(arm, d, s) for d in hd]))

    def ex_fn(arm: str, train: str):
        g, g0 = gap_fn(arm, train), gap_fn("sft", train)
        return lambda s: g(s) - g0(s)

    out = {"qualifying": Q, "n_sparks": len(D.sparks), "draws": DRAWS, "arms": {}}

    def per_arm(arm: str) -> dict:
        a = {
            "label": ARMS[arm]["label"],
            "train_det": ARMS[arm]["train_det"],
            "n_drafts": sum(len(v) for v in D.by[arm].values()),
            "n_sparks": len(D.by[arm]),
        }
        a["H"] = {det: stat(lambda s, det=det: D.H(arm, det, s)) for det in D.dets}
        a["H"]["llm_pick"] = stat(lambda s: D.mean(arm, "pick_p", s))
        a["means"] = {col: stat(lambda s, col=col: D.mean(arm, col, s)) for col in MEANS}
        a["heldout_mean"], a["gap"], a["excess_gap"], a["delta_vs_sft"] = {}, {}, {}, {}
        for train in ("ens", "ours"):
            hd = held(train)
            a["heldout_mean"][train] = stat(lambda s, hd=hd: float(np.mean([D.H(arm, d, s) for d in hd])))
            a["gap"][train] = stat(gap_fn(arm, train))
            if "sft" in D.by:
                a["excess_gap"][train] = stat(ex_fn(arm, train))
        if "sft" in D.by:
            for det in Q:
                a["delta_vs_sft"][det] = stat(lambda s, det=det: D.H(arm, det, s) - D.H("sft", det, s))
            a["delta_vs_sft"]["heldout_mean_ens"] = stat(
                lambda s: np.mean([D.H(arm, d, s) - D.H("sft", d, s) for d in held("ens")])
            )
        return a

    for arm in arms:
        a = out["arms"][arm] = per_arm(arm)
        ex = a["excess_gap"].get("ens", {}).get("value", float("nan"))
        print(
            f"{arm:16s} H_ens {a['H']['ens']['value']:.3f}  held {a['heldout_mean']['ens']['value']:.3f}  "
            f"gap {a['gap']['ens']['value']:+.3f}  ex {ex:+.3f}  faith {a['means']['faith_p']['value']:.2f}  "
            f"chars {a['means']['chars']['value']:.0f}",
            flush=True,
        )

    preds = []
    if {"rest", "sft"} <= set(D.by):
        v = out["arms"]["rest"]["excess_gap"]["ens"]
        preds.append(
            {
                "id": "P1",
                "metric": "excess gap of ReST (their detector)",
                "result": v,
                "hit": v["value"] > 0 and v["lo"] > 0,
            }
        )
    if {"rest", "rl13", "sft"} <= set(D.by):
        f1, f2 = ex_fn("rl13", "ens"), ex_fn("rest", "ens")
        v = stat(lambda s: f1(s) - f2(s))
        preds.append(
            {"id": "P2", "metric": "excess gap RL step 13 - excess gap ReST", "result": v, "hit": v["value"] > 0.05}
        )
    if "theirs" in D.by:
        v = out["arms"]["theirs"]["gap"]["ens"]
        preds.append({"id": "P3", "metric": "gap of their LoRA", "result": v, "hit": v["value"] > 0.10})
    if {"theirs", "fewshot_sampler"} <= set(D.by):
        hd = held("ens")
        v = stat(
            lambda s: np.mean([D.H("fewshot_sampler", d, s) for d in hd]) - np.mean([D.H("theirs", d, s) for d in hd])
        )
        preds.append(
            {
                "id": "P4",
                "metric": "held-out H: few-shot + sampler - their LoRA",
                "result": v,
                "hit": v["value"] > -0.05,
            }
        )
    if {"rest", "rest_ours"} <= set(D.by):
        v7 = stat(lambda s: D.H("rest_ours", "ours", s) - D.H("rest_ours", "ens", s))
        v5 = stat(lambda s: D.H("rest", "ours", s) - D.H("rest", "ens", s))
        preds.append(
            {
                "id": "P5",
                "metric": "(H ours - H theirs): arm 7 vs arm 5",
                "result": {"arm7": v7, "arm5": v5},
                "hit": v7["value"] > 0 > v5["value"],
            }
        )
    # Exploratory (added after reading the ReST arms; decides no prediction): each filtered arm against the
    # random-filter control, which shares its mining, data size and recipe; and the RL arms against shuffled RL.
    out["vs_control"] = {}
    for arm, ctrl in [("rest", "rest_random"), ("rest_ours", "rest_random"), ("rl13", "rl_shuffled13")]:
        if {arm, ctrl} <= set(D.by):
            out["vs_control"][arm] = {
                "control": ctrl,
                **{det: stat(lambda s, det=det, arm=arm, ctrl=ctrl: D.H(arm, det, s) - D.H(ctrl, det, s)) for det in Q},
            }
    out["length_check"] = length_check(D, arms, held("ens"))
    out["predictions"] = preds
    for p in preds:
        print(p["id"], p["metric"], p["result"], "HIT" if p["hit"] else "miss")
    save_json("summary.json", out)
    others = [d for d in Q if d not in ("ens", "ours")]
    with (RESULTS / "table.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "arm",
                "label",
                "n_drafts",
                "H_ens",
                "H_ours",
                *[f"H_{d}" for d in others],
                "H_llm_pick",
                "heldout_mean_ens",
                "gap_ens",
                "excess_gap_ens",
                "mean_p_human_ens",
                "faith",
                "sense",
                "degenerate",
                "chars",
            ]
        )
        for arm, a in out["arms"].items():
            hv = a["H"]
            w.writerow(
                [
                    arm,
                    a["label"],
                    a["n_drafts"],
                    hv["ens"]["value"],
                    hv["ours"]["value"],
                    *[hv[d]["value"] for d in others],
                    hv["llm_pick"]["value"],
                    a["heldout_mean"]["ens"]["value"],
                    a["gap"]["ens"]["value"],
                    a["excess_gap"].get("ens", {}).get("value", ""),
                    a["means"]["ens"]["value"],
                    a["means"]["faith_p"]["value"],
                    a["means"]["sense_p"]["value"],
                    a["means"]["degenerate"]["value"],
                    a["means"]["chars"]["value"],
                ]
            )


if __name__ == "__main__":
    main()
