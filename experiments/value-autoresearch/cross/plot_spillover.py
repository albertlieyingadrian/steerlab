"""Plot independent training seeds and calibration transfer from saved TSV files."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def table(name):
    with (ROOT / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def main():
    models = {"small": "Qwen3-1.7B", "smol": "SmolLM2-1.7B"}
    colors = ["#185f68", "#8f482d"]
    data = table("seeds.tsv")
    summary = table("models.tsv")
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for index, key in enumerate(models):
        seeds = [r for r in data if r["study"] == "qualified" and r["model"] == key and r["phase"] != "development"]
        model = next(r for r in summary if r["study"] == "qualified" and r["model"] == key)
        for y, row in zip((-0.14, -0.05, 0.05, 0.14), seeds, strict=True):
            left.scatter(
                100 * float(row["delta"]), index + y, s=30, facecolor="white", edgecolor=colors[index], zorder=2
            )
        left.scatter(100 * float(model["delta"]), index, s=92, marker="D", color=colors[index], zorder=3)
        for offset, org in ((-0.17, "split"), (0.17, "shared")):
            right.bar(
                index + offset,
                100 * float(model[org + "_target"]),
                width=0.30,
                color=colors[index],
                alpha=0.35 if org == "split" else 1,
                label=org.title() + " desk" if index == 0 else None,
            )
    left.axvline(0, color="#555", lw=0.9)
    left.set_yticks([0, 1], models.values())
    left.set_ylim(-0.48, 1.48)
    left.set_xlabel("Extra loss with a shared desk (points)")
    left.set_title("Loss on the other rule", loc="left", weight="bold")
    right.axhline(30, color="#555", lw=1, linestyle="--", label="Calibration target")
    right.set_xticks([0, 1], models.values())
    right.set_ylim(0, 49)
    right.set_ylabel("Targeted loss on held-out records (points)")
    right.set_title("How closely did damage match?", loc="left", weight="bold")
    right.legend(frameon=False, fontsize=8, ncols=2, loc="upper center")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    figure.savefig(ROOT / "spillover.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
