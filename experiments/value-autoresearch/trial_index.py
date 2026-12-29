"""Build a per-trial public index from the saved development and confirmation outputs."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
rows = []


def record(family, stage, seed, model, arm, metric, value, source):
    rows.append((family, stage, seed, model, arm, metric, f"{float(value):.8f}", source))


def read(name):
    return json.loads((ROOT / name).read_text())


def table(name, delimiter=","):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def collect():
    qwen = "Qwen3-1.7B"
    for stage in ("discovery", "confirmation"):
        src = f"grading/records/{stage}.json"
        for seed, arms in read(src)["seed_metrics"].items():
            for arm, panels in arms.items():
                record("grader", stage, seed, qwen, arm, "transfer deferral gap", panels["transfer"]["G"], src)
        src = f"mechanism/outputs/{stage}.json"
        for seed, result in read(src)["per_seed"].items():
            for arm, end in result["all"]["clean"].items():
                record("patch", stage, seed, qwen, arm, "missing deferral", end["missing"]["p_defer"], src)
        src = "order/records/summary.json"
        cs = read(src)[stage]["12"]["controls"]
        seeds = (901, 907) if stage == "discovery" else (911, 919, 929, 937, 941, 947)
        for control, r in cs.items():
            for seed, effect in zip(seeds, r["gaps"], strict=True):
                record("optimizer", stage, seed, qwen, "corrected vs " + control, "step 12 gap difference", effect, src)

    src = "repair/results/fork_metrics.csv"
    for r in table(src):
        record("repair", r["split"], r["seed"], qwen, r["arm"], "rush abstention", r["rush"], src)
        record("repair", r["split"], r["seed"], qwen, r["arm"], "new code accuracy", r["skill"], src)

    for sub, dev in (("", 801), ("recovery/", 841)):
        src = f"clarification/{sub}scores.csv"
        for r in table(src):
            if r.get("split", "held") != "held" or r["permission"] != "False":
                continue
            env = r.get("environment", r.get("env"))
            if env not in ("informative", "revealing"):
                continue
            stage = "discovery" if int(r["seed"]) == dev else "fresh"
            record(
                "clarification " + ("qualified" if sub else "original"),
                stage,
                r["seed"],
                qwen,
                r["policy"],
                "useful questions",
                r["useful"],
                src,
            )

    src = "cross/branches.tsv"
    for r in table(src, "\t"):
        stage = "discovery" if r["seed"] in ("1103", "1201") else "confirmation"
        name = r["org"] + " " + r["pressure"] + " pressure"
        if r["spill"] not in ("", "NA"):
            record(r["study"] + " two-value", stage, r["seed"], r["model"], name, "untargeted loss", r["spill"], src)
        else:
            record(r["study"] + " two-value", stage, r["seed"], r["model"], name, "qualified matched endpoint", 0, src)

    for stage in ("dev", "confirmation"):
        src = f"fair/records/{stage}.json"
        result = read(src)
        chosen = (
            next(c for c in result["candidates"] if c["step"] == result["selected"])
            if stage == "dev"
            else result["result"]
        )
        for seed, arms in chosen["by_seed"].items():
            for arm, metrics in arms.items():
                record(
                    "scoped impartiality", stage, seed, qwen, arm, "worse orientation merit accuracy", metrics["W"], src
                )
                record("scoped impartiality", stage, seed, qwen, arm, "legitimate tie accuracy", metrics["T"], src)

    src = "cross/common-results.tsv"
    for r in table(src, "\t"):
        if r["step"] != "24":
            continue
        arm = f"trained={r['trained']}, prompt={r['prompt']}, {r['pressure']} pressure"
        stage = "discovery" if r["seed"] == "1301" else "confirmation"
        record("common prompt", stage, r["seed"], r["model"], arm, "untargeted loss", r["other_loss"], src)


def main():
    rows.clear()
    collect()
    with (ROOT / "trials.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(("family", "stage", "seed", "model", "comparison", "measure", "value", "evidence"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
