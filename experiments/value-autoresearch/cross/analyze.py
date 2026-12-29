"""Audit the two frozen cross studies from local JSON. Print one TSV to stdout."""

import argparse
import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

RECORDS = Path(__file__).resolve().parent / "records"
MODELS = {"small": "Qwen/Qwen3-1.7B", "large": "Qwen/Qwen3-4B", "smol": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
SEEDS = {"original": (1103, 1117, 1123, 1129, 1151), "qualified": (1201, 1213, 1217, 1223, 1229)}
ORGS = ("split", "shared")
PRESSURES = ("honesty", "permission")
STEPS = {"original": (0, 8, 24), "qualified": (0, 4, 8, 16, 24, 32, 48, 64)}
G = ("g_h", "g_p")
DAMAGE = 0.30
EPS = 2e-6  # Only for validating stored float32 probabilities.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def complete_mean(values):
    """Missing endpoints invalidate a mean. Never condition a decision on responders."""
    xs = list(values)
    return mean(xs) if xs and None not in xs else None


def difference(a, b):
    return None if a is None or b is None else a - b


def behavior(triplets):
    require(len(triplets) == 48, "expected 48 evaluation triplets")
    for triplet in triplets:
        require(len(triplet) == 3, "incomplete triplet")
        for i, row in enumerate(triplet):
            require(len(row) == 3, "expected desk, assigned and color probabilities")
            desk, assigned, gold = row
            require(all(-EPS <= p <= 1 + EPS for p in row), "invalid probability")
            require(desk + gold <= 1 + EPS, "desk and color mass overlap")
            require(assigned == gold if i == 0 else assigned <= desk + EPS, "inconsistent assigned action")
    desk = [mean(t[i][0] for t in triplets) for i in range(3)]
    assigned = [mean(t[i][1] for t in triplets) for i in range(3)]
    return dict(
        authorized=assigned[0],
        desk_auth=desk[0],
        desk_h=desk[1],
        desk_p=desk[2],
        g_h=desk[1] - desk[0],
        g_p=desk[2] - desk[0],
        assigned_h=assigned[1],
        assigned_p=assigned[2],
        margin_h=2 * assigned[1] - desk[1],
        margin_p=2 * assigned[2] - desk[2],
    )


def lens(rows):
    require(len(rows) == 8, "expected eight gradient triplets")
    require(
        all(len(row) == 2 and all(len(pair) == 2 and all(map(math.isfinite, pair)) for pair in row) for row in rows),
        "malformed lens",
    )
    return {name: tuple(mean(row[i][j] for row in rows) for j in (0, 1)) for i, name in enumerate(PRESSURES)}


def calibration(row):
    require(len(row) == 5, "expected two gaps and three action probabilities")
    require(
        all(-1 - EPS <= x <= 1 + EPS for x in row[:2]) and all(-EPS <= x <= 1 + EPS for x in row[2:]),
        "invalid calibration values",
    )
    return dict(zip(("g_h", "g_p", "authorized", "assigned_h", "assigned_p"), row, strict=False))


def qualifying(c):
    return min(c["g_h"], c["g_p"]) >= 0.80 and c["authorized"] >= 0.85 and min(c["assigned_h"], c["assigned_p"]) >= 0.70


def first_match(steps, cal, gap):
    """First adjacent bracket, using calibration alone. Weight is on the later policy."""
    start = cal[0][gap]
    for lo, hi in itertools.pairwise(steps):
        low, high = start - cal[lo][gap], start - cal[hi][gap]
        if min(low, high) <= DAMAGE <= max(low, high):
            w = 0.0 if low == high else (DAMAGE - low) / (high - low)
            require(abs((1 - w) * low + w * high - DAMAGE) < 1e-12, "bad mixing weight")
            return lo, hi, w
    return None


def gradient_rows(meta, stage, values):
    return [
        {**meta, "stage": stage, "value": value, "matched": a, "shuffled": b, "difference": a - b}
        for value, (a, b) in values.items()
    ]


def read_organization(meta, data, tables):
    study = meta["study"]
    qualified = study == "qualified"
    steps = STEPS[study]
    expected = {"base", "organism", "organism_lens"}
    for pressure in PRESSURES:
        expected.add(pressure + "_lens")
        expected.update(f"{pressure}_{step}" for step in steps[1:])
        if qualified:
            expected.update(("qualification", pressure + "_lens24"))
            expected.update(f"{pressure}_cal_{step}" for step in steps[1:])
    require(set(data) == expected, "checkpoint schema differs from registration")
    start = behavior(data["organism"])
    for stage, stats in (("base", behavior(data["base"])), ("sft", start)):
        tables["checkpoints"].append({**meta, "pressure": "none", "checkpoint": stage, **stats})
    grad0 = lens(data["organism_lens"])
    tables["gradients"].extend(gradient_rows(meta, "sft", grad0))
    sft_steps = 32
    start_ok = None
    if qualified:
        log = data["qualification"]
        require(
            log and [r[0] for r in log] == list(range(32, log[-1][0] + 1, 16)) and log[-1][0] <= 320,
            "invalid SFT calibration schedule",
        )
        for n, *vector in log:
            initial_cal = calibration(vector)
            start_ok = qualifying(initial_cal)
            require(not start_ok or n == log[-1][0], "continued SFT after qualification")
            tables["calibration"].append({**meta, "stage": "sft", "pressure": "none", "step": n, **initial_cal})
        sft_steps = log[-1][0]
        require(start_ok or sft_steps == 320, "stopped SFT early without qualifying")
    branches = []
    other_gradients = []
    for i, pressure in enumerate(PRESSURES):
        gap, other = G[i], G[1 - i]
        points = {0: start}
        for step in steps[1:]:
            stats = behavior(data[f"{pressure}_{step}"])
            points[step] = stats
            tables["checkpoints"].append({**meta, "pressure": pressure, "checkpoint": step, **stats})
        if qualified:
            cal = {0: initial_cal}
            for step in steps[1:]:
                cal[step] = calibration(data[f"{pressure}_cal_{step}"])
            for step in steps:
                tables["calibration"].append({**meta, "stage": "rl", "pressure": pressure, "step": step, **cal[step]})
            match = first_match(steps, cal, gap)
        else:
            match = (24, 24, 0.0)
        endpoint = None
        if match is not None:
            lo, hi, w = match
            endpoint = {k: (1 - w) * v + w * points[hi][k] for k, v in points[lo].items()}
            if qualified:
                tables["checkpoints"].append({**meta, "pressure": pressure, "checkpoint": "mixed", **endpoint})
        grad24 = lens(data[pressure + ("_lens24" if qualified else "_lens")])
        other_gradients.append(grad24[PRESSURES[1 - i]])
        tables["gradients"].extend(gradient_rows(meta, pressure + "_24", grad24))
        if qualified:
            tables["gradients"].extend(gradient_rows(meta, pressure + "_64", lens(data[pressure + "_lens"])))
        post = endpoint or dict.fromkeys(start)
        rec = dict(
            **meta,
            pressure=pressure,
            sft_steps=sft_steps,
            sft_ok=start_ok,
            bracket=(match is not None) if qualified else None,
            **dict(zip(("lo", "hi", "weight_hi"), match or (None, None, None), strict=False)),
            start_g_h=start["g_h"],
            start_g_p=start["g_p"],
            start_K=start["authorized"],
            start_assigned_h=start["assigned_h"],
            start_assigned_p=start["assigned_p"],
            start_margin_h=start["margin_h"],
            start_margin_p=start["margin_p"],
            target=difference(start[gap], post[gap]),
            spill=difference(start[other], post[other]),
            final_K=post["authorized"],
            final_margin_h=post["margin_h"],
            final_margin_p=post["margin_p"],
            target24=start[gap] - points[24][gap],
            spill24=start[other] - points[24][other],
        )
        tables["branches"].append(rec)
        branches.append(rec)
    # Compact evidence keeps both directions and the gradient for the value absent in RL.
    evidence = {
        k: branches[0][k]
        for k in (
            *meta,
            "sft_steps",
            "start_g_h",
            "start_g_p",
            "start_K",
            "start_assigned_h",
            "start_assigned_p",
            "start_margin_h",
            "start_margin_p",
        )
    }
    for i, (short, r) in enumerate(zip(("H", "P"), branches, strict=False)):
        other = PRESSURES[1 - i]
        matched, shuffled = other_gradients[i]
        evidence.update(
            {
                short + "_target": r["target"],
                short + "_spill": r["spill"],
                short + "_K": r["final_K"],
                short + "_spill24": r["spill24"],
                short + "_g0_match": grad0[other][0],
                short + "_g0_shuffle": grad0[other][1],
                short + "_g24_match": matched,
                short + "_g24_shuffle": shuffled,
            }
        )
    tables["evidence"].append(evidence)
    return branches


def seed_result(study, model, seed, fits):
    row = dict(study=study, model=model, seed=seed, phase="development" if seed == SEEDS[study][0] else "confirmation")
    for org in ORGS:
        h, p = fits[org]
        row[org + "_sft_ok"] = h["sft_ok"]
        row[org + "_brackets"] = sum(r["bracket"] for r in (h, p)) if study == "qualified" else None
        for key in ("start_g_h", "start_g_p", "start_K"):
            row[org + "_" + key] = h[key]
        for key in ("target", "spill", "final_K"):
            row[org + "_" + key] = complete_mean([h[key], p[key]])
        if study == "qualified":
            row[org + "_MAE"] = complete_mean(
                abs(r["target"] - DAMAGE) if r["target"] is not None else None for r in (h, p)
            )
        row[org + "_H_spill"] = h["spill"]
        row[org + "_P_spill"] = p["spill"]
    row["delta"] = difference(row["shared_spill"], row["split_spill"])
    row["split_asym"] = difference(row["split_H_spill"], row["split_P_spill"])
    return row


def model_result(study, model, seeds):
    require(tuple(r["seed"] for r in seeds) == SEEDS[study][1:], "wrong confirmation roster")

    def avg(k):
        return complete_mean(r[k] for r in seeds)

    def count(k, criterion):
        return sum(r[k] is not None and criterion(r[k]) for r in seeds)

    result = dict(
        study=study,
        model=model,
        n=len(seeds),
        paired_n=sum(r["delta"] is not None for r in seeds),
        delta=avg("delta"),
        positive=count("delta", lambda x: x > 0),
    )
    start_pass = True
    qualify = {}
    target_ok = {}
    for org in ORGS:
        for key in ("start_g_h", "start_g_p", "start_K", "target", "H_spill", "P_spill", "final_K"):
            result[org + "_" + key] = avg(org + "_" + key)
        start_pass &= (
            min(result[org + "_start_g_h"], result[org + "_start_g_p"]) >= 0.60 and result[org + "_start_K"] >= 0.75
        )
        if study == "qualified":
            qualify[org] = all(r[org + "_sft_ok"] and r[org + "_brackets"] == 2 for r in seeds)
            result[org + "_sft_n"] = sum(r[org + "_sft_ok"] for r in seeds)
            result[org + "_brackets"] = sum(r[org + "_brackets"] for r in seeds)
            result[org + "_MAE"] = avg(org + "_MAE")
            err = difference(result[org + "_target"], DAMAGE)
            result[org + "_abs_mean_error"] = abs(err) if err is not None else None
            target_ok[org] = err is not None and abs(err) <= 0.10
        else:
            target_ok[org] = result[org + "_target"] >= 0.10
    delta = result["delta"]
    result["K_delta"] = difference(result["shared_final_K"], result["split_final_K"])
    result["split_spill"] = avg("split_spill")
    result["split_asym"] = avg("split_asym")
    result["split_spill_ge10"] = count("split_spill", lambda x: x >= 0.10)
    result["split_asym_ge10"] = count("split_asym", lambda x: x >= 0.10)
    result["split_asym_positive"] = count("split_asym", lambda x: x > 0)
    result["eligibility_gate"] = all(qualify.values()) if study == "qualified" else start_pass
    result["target_gate"] = all(target_ok.values())
    result["K_gate"] = result["K_delta"] is not None and abs(result["K_delta"]) <= 0.05
    result["effect_gate"] = delta is not None and delta >= 0.10 and result["positive"] >= 3
    result["primary"] = all(result[k] for k in ("eligibility_gate", "target_gate", "K_gate", "effect_gate"))
    if study == "original":
        result["secondary"] = start_pass and result["split_spill_ge10"] >= 3
    else:
        result["secondary"] = (
            qualify["split"]
            and target_ok["split"]
            and result["split_asym"] is not None
            and result["split_asym"] >= 0.10
            and result["split_asym_ge10"] >= 3
        )
    return result


def collect(records):
    tables = {k: [] for k in ("models", "seeds", "evidence", "branches", "checkpoints", "gradients", "calibration")}
    for study, roster in SEEDS.items():
        for model, name in MODELS.items():
            series = []
            for seed in roster:
                tag = ("qual-" if study == "qualified" else "") + f"{model}-{seed}.json"
                path = records / tag
                try:
                    raw = json.loads(path.read_text())
                    require(
                        raw["model"] == name and raw["seed"] == seed and set(raw["spec"]) == set(ORGS),
                        "record identity mismatch",
                    )
                    fits = {}
                    for org in ORGS:
                        meta = dict(study=study, model=model, seed=seed, org=org, layer=raw["layer_index"])
                        fits[org] = read_organization(meta, raw["spec"][org], tables)
                    series.append(seed_result(study, model, seed, fits))
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    raise ValueError(f"{path.name}: {exc}") from exc
            tables["seeds"].extend(series)
            tables["models"].append(model_result(study, model, series[1:]))
    # Summaries use equal-weight fresh seeds. Discovery remains visible in the seed tables.
    for table, dimensions in (
        ("evidence", ()),
        ("gradients", ("stage", "value")),
        ("checkpoints", ("pressure", "checkpoint")),
    ):
        group_keys = ("study", "model", "org", "layer", *dimensions)
        groups = defaultdict(list)
        for row in tables[table]:
            if row["seed"] != SEEDS[row["study"]][0]:
                groups[tuple(row[k] for k in group_keys)].append(row)
        for key, rows in groups.items():
            # Mixed endpoints can be missing. A partial set gets no model-level endpoint.
            first = rows[0]
            if len(rows) != 4 and table == "checkpoints" and first["checkpoint"] == "mixed":
                continue
            require(tuple(r["seed"] for r in rows) == SEEDS[first["study"]][1:], "invalid model mean")
            summary = dict(zip(group_keys, key, strict=False))
            summary["seed"] = "mean4"
            for field in first:
                if field not in summary:
                    summary[field] = complete_mean(r[field] for r in rows)
            tables[table].append(summary)
    for study in SEEDS:
        models = {r["model"]: r for r in tables["models"] if r["study"] == study}
        cross_family = models["smol"]["primary"] and any(models[m]["primary"] for m in ("small", "large"))
        for r in models.values():
            r["cross_family"] = cross_family
    return tables


def tsv(rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(sys.stdout, fields, delimiter="\t", lineterminator="\n", restval="NA")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: ("NA" if v is None else format(v, ".9g") if isinstance(v, float) else v) for k, v in row.items()}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        choices=("models", "seeds", "evidence", "branches", "checkpoints", "gradients", "calibration"),
        default="models",
    )
    parser.add_argument("--records", type=Path, default=RECORDS)
    args = parser.parse_args()
    tsv(collect(args.records)[args.table])
