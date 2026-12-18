# ruff: noqa: E402
"""Draw the cover from results/summary.json: tokens per problem for 16 base, 4 base and 4 SmolSwarm agents.

    python make_cover.py

Writes the SVG into report/index.html between the cover markers, report/figures/hero.jpg and the research-page card
../shared/thumbs/smolswarm-repl.jpg.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
THUMB = HERE.parent / "shared" / "thumbs" / "smolswarm-repl.jpg"
sys.path.insert(0, str(HERE.parent / "shared"))
from cover_kit import EMBER, EMBER_D, INK, INK2, LINE, caps, headline, kicker, rect, render_hero, svg, t, write_cover

GREY = "#b8aea2"


def agent(x, y, color):
    """A small head-and-shoulders token for one agent."""
    return (
        f'<circle cx="{x}" cy="{y}" r="7" fill="{color}"/>'
        f'<path d="M{x - 11},{y + 21} a11,11 0 0 1 22,0 z" fill="{color}"/>'
    )


def cover_svg(p3):
    tok, acc = p3["tokens"], p3["acc"]
    rows = [
        ("base_team16", 16, "16 untrained agents", GREY),
        ("base_team4", 4, "4 untrained agents", GREY),
        ("smolswarm_team4", 4, "4 trained agents", EMBER),
    ]
    full = 400 / tok["base_team16"]["mean"]
    b = [
        kicker("HARNESSES AND POST-TRAINING", "SMOLSWARM, REPLICATED"),
        headline(
            "Most of the saving is the smaller team", "tokens a team writes per problem, same 100 problems", 66, 30
        ),
    ]
    for i, (k, n, name, col) in enumerate(rows):
        y = 128 + i * 112
        b.append(t(28, y + 4, name, 18, 700, EMBER_D if col == EMBER else INK))
        for j in range(n):
            b.append(agent(40 + (j % 8) * 27, y + 26 + (j // 8) * 32, col))
        w = tok[k]["mean"] * full
        b.append(rect(290, y + 10, round(w, 1), 46, col, rx=4))
        b.append(t(290 + w + 14, y + 33, f"{tok[k]['mean'] / 1000:.0f}k tokens", 21, 800, INK))
        b.append(t(290 + w + 14, y + 54, f"{acc[k]['mean']:.0f}% correct", 15, 500, INK2))
    b.append(f'<path d="M20,466 H860" stroke="{LINE}" stroke-width="1"/>')
    b.append(caps("QWEN3.5-9B AND SMOLSWARM-9B · 100 AOPS PROBLEMS · HALF OF THE 16-AGENT RUNS HIT THE TIME LIMIT"))
    v = {k: f"{tok[k]['mean'] / 1000:.0f} thousand tokens and {acc[k]['mean']:.0f}% correct" for k in tok}
    label = (
        f"Three rows of agents with a bar for the tokens each team writes per problem. 16 untrained agents: "
        f"{v['base_team16']}. 4 untrained agents: {v['base_team4']}. 4 trained agents: {v['smolswarm_team4']}."
    )
    print(label)
    return svg("".join(b), label, "ssr-cover")


def main():
    s = cover_svg(json.loads((HERE / "results" / "summary.json").read_text())["predictions"]["P3"])
    write_cover(REPORT / "index.html", s)
    render_hero(s, REPORT, THUMB)


if __name__ == "__main__":
    main()
