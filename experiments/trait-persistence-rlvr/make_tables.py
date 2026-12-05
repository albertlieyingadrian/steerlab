"""Writes the note's predictions table from results/summary.json, between the markers in report/index.html.

.venv/bin/python experiments/trait-persistence-rlvr/make_tables.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
PAGE = HERE / "report" / "index.html"
ROWS = [
    (
        "P1",
        "Plain RL erodes at least one habit on maths replies (55%)",
        "lowest maths retention, GRPO, mean of 2 seeds < 70%",
    ),
    ("P2", "Erosion is larger on maths than on chat (60%)", "chat − maths retention, mean over habits > 10 points"),
    (
        "P3",
        "Replay keeps the habits at little task cost (50%)",
        "replay − GRPO maths retention > 15 points and accuracy cost < 3 points",
    ),
    (
        "P4",
        "The task signal does the eroding, not the optimiser (50%)",
        "random-reward − GRPO maths retention > 10 points",
    ),
    ("P5", "SFT on the same task erodes more than RL (65%)", "GRPO − gold-SFT maths retention > 20 points"),
]


def fmt(p):
    v = p["value"]
    if v is None:
        return "not tested"
    if isinstance(v, list):
        return f"+{v[0]:.0f} points; cost {v[1]:+.1f}"
    if p["id"] == "P1":
        return f"{v:.0f}%"
    return f"{v:+.0f} points"


def main():
    body = ['  <div class="table-wrap" tabindex="0" role="region" aria-label="Predictions"><table>',
            ('    <thead><tr><th>#</th><th>Prediction (confidence)</th><th>Threshold</th>'
            '<th class="num">Standard RL</th><th>Verdict</th>'
            '<th class="num">Strong RL</th><th>Verdict</th></tr></thead>'),
            "    <tbody>"]  # fmt: skip
    for pid, text, thr in ROWS:
        std = next(p for p in S["predictions"]["standard"] if p["id"] == pid)
        strong = next(p for p in S["predictions"]["strong"] if p["id"] == pid)
        body.append(f'      <tr><td>{pid}</td><td>{text}</td><td>{thr}</td><td class="num">{fmt(std)}</td>'
                    f'<td>{std["verdict"]}</td><td class="num">{fmt(strong)}</td>'
                    f'<td>{strong["verdict"]}</td></tr>')  # fmt: skip
        print(pid, std["verdict"], fmt(std), "|", strong["verdict"], fmt(strong))
    body += ["    </tbody>", "  </table></div>"]
    html = PAGE.read_text()
    a, b = html.index("<!-- predictions:start -->"), html.index("<!-- predictions:end -->")
    PAGE.write_text(html[: a + len("<!-- predictions:start -->")] + "\n" + "\n".join(body) + "\n" + html[b:])


if __name__ == "__main__":
    main()
