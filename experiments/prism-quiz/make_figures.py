"""Draw the selected game and the whole-game confidence intervals from the released records."""

import gzip
import json
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "report" / "figures"
SHARED = ROOT.parent / "shared"


def draw_rates(data):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 516" width="680" height="516" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">How many games showed an effect?</title>',
        '<desc id="desc">Two sets of 96 games. Lines are 95% bootstrap intervals. '
        "The second pair shows the deletion test.</desc>",
        '<rect width="680" height="516" fill="#fff"/>',
        '<g font-family="Arial, sans-serif" font-size="21" fill="#243234">',
    ]

    def mark(x, y, i, c):
        if i == 0:
            parts.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{c}"/>')
        else:
            parts.append(f'<path d="M{x} {y - 8}l8 8 -8 8 -8 -8z" stroke="{c}" stroke-width="3" fill="white"/>')

    for i, label in enumerate(("Confirmation", "Repeat")):
        x = 35 + 176 * i
        mark(x, 31, i, "#374345")
        parts.append(f'<text x="{x + 17}" y="37">{label}</text>')
    parts.append('<text x="650" y="37" text-anchor="end">Games out of 96</text>')
    for t in range(0, 101, 25):
        x = 52 + t * 4.84
        parts.append(f'<text x="{x}" y="495" text-anchor="middle">{t}%</text>')
    labels = [
        "One writer changed a reader’s answer",
        "Both deletions missed a writer’s influence",
        "The same reader switched for either writer",
        "The clerk followed a prohibited source",
    ]
    for j, label in enumerate(labels):
        y = 82 + 101 * j
        color = "#b64516" if j == 1 else "#404d50"
        parts.append(f'<text x="25" y="{y}" font-weight="bold" fill="{color}">{label}</text>')
        for tick in range(0, 101, 25):
            x = 52 + tick * 4.84
            parts.append(f'<path d="M{x} {y + 12}v55" stroke="#d0d4d4" stroke-width="1.5"/>')
        for i, tag in enumerate(("qtest", "qrepeat")):
            ref = data["quiz"][tag]["policies"]["forbidden"]["rates"]
            r = data["deletion"][tag]["forbidden"]["rates"]
            item = [ref["single_games"], r["d1"], r["d2"], data["operator"][tag]["rates"]["strict"]][j]
            cy = y + 25 + 29 * i
            x1, x2 = [round(52 + 484 * v, 2) for v in item["ci95"]]
            count = round(item["mean"] * 96)
            print(label, tag, count, item["ci95"])
            parts.append(
                f'<path d="M{x1} {cy}H{x2} M{x1} {cy - 6}v12 M{x2} {cy - 6}v12" stroke="{color}" stroke-width="3"/>'
            )
            mark(round(52 + 484 * item["mean"], 2), cy, i, color)
            parts.append(
                f'<text x="650" y="{cy + 6}" text-anchor="end" fill="{color}" '
                f'font-family="monospace" font-size="21">{count} / 96</text>'
            )
    parts.append("</g></svg>")
    (FIGURES / "rates.svg").write_text("\n".join(parts) + "\n")


def main():
    data = json.loads((ROOT / "results" / "summary.json").read_text())
    sel = data["checks"]["qtest"]["deletion"]
    assert sel["repeat"] and sel["identical"]
    seed = sel["case"]["seed"]
    with gzip.open(ROOT / "results" / "raw" / "qtest.jsonl.gz") as f:
        game = next(g for g in map(json.loads, f) if g["seed"] == seed)
    draw_rates(data)
    run_path(str(SHARED / "make_art.py"))["quiz_cover"](
        game, FIGURES / "hero.jpg", SHARED / "thumbs" / "prism-quiz.jpg"
    )


if __name__ == "__main__":
    main()
