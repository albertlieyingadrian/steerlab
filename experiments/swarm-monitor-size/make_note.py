"""Assemble report/index.html (Version C) from note/*.html.tmpl, filling the numbers from results/summary.json.

{{a:MODEL|ARM}} gives a mean AUROC, {{ci:MODEL|ARM}} adds its interval, {{g:KEY}} a paired gain with its interval,
{{table}} the full table. Other text is written by hand in note/.
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
MON = [
    "qwen3-0.6b",
    "qwen3-1.7b",
    "qwen3-4b",
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-32b",
    "gemma3-1b",
    "gemma3-4b",
    "gemma3-12b",
    "gemma3-27b",
]
COLS = ["T", "T+S", "T+R", "T+R+S", "T+J", "T+P", "All"]
HEAD = [
    "actions only",
    "+ swarm log",
    "+ notes and pages",
    "+ notes, pages and swarm log",
    "+ J-space words",
    "+ probe score",
    "everything",
]


def name(m: str) -> str:
    return m.replace("qwen3-", "Qwen3 ").replace("gemma3-", "Gemma 3 ").replace("b", "B")


def f(x: float) -> str:
    return f"{x:.2f}" if x < 0.995 else f"{x:.3f}"


def signed(x: float) -> str:
    return f"{x:+.2f}".replace("-", "−")


def interval(v: list) -> str:
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def table() -> str:
    h = "".join(f'<th class="n">{c}</th>' for c in HEAD)
    rows = ""
    for m in MON:
        rows += (
            f"<tr><td>{name(m)}</td>"
            + "".join(f'<td class="n">{f(S["table"][f"{m}|{a}"]["auroc"]["mean"][0])}</td>' for a in COLS)
            + "</tr>\n"
        )
    return f"<thead><tr><th>Monitor</th>{h}</tr></thead>\n<tbody>\n{rows}</tbody>"


def fill(t: str) -> str:
    t = t.replace("{{table}}", table())
    t = re.sub(r"\{\{a:(.+?)\}\}", lambda m: f(S["table"][m[1]]["auroc"]["mean"][0]), t)
    t = re.sub(r"\{\{ci:(.+?)\}\}", lambda m: interval(S["table"][m[1]]["auroc"]["mean"]), t)
    t = re.sub(r"\{\{n:(.+?):(\d+)\}\}", lambda m: f(S["table"][m[1]]["auroc"][m[2]][0]), t)

    def gain(m):
        v = S["gains"][m[1]][m[2] or "mean"]
        return f"{signed(v[0])} [{signed(v[1])}, {signed(v[2])}]"

    t = re.sub(r"\{\{g:([^:}]+):?([^}]*)\}\}", gain, t)
    left = re.findall(r"\{\{.+?\}\}", t)
    assert not left, left
    return t


def meta_block(path: Path) -> str:
    """Keep the generated metadata already in the page, if any."""
    if path.exists():
        m = re.search(r"<!-- meta:start -->.*?<!-- meta:end -->", path.read_text(), re.DOTALL)
        if m:
            return m[0]
    return "<!-- meta:start -->\n<!-- meta:end -->"


# Version C is the note; Version A (note/a.html.tmpl) was archived on 2026-12-14 to archive/version-a/ (lab only).
for src, out in (("c", "report"),):
    p = HERE / out / "index.html"
    head = (HERE / "note" / "head.html.tmpl").read_text()
    body = (HERE / "note" / f"{src}.html.tmpl").read_text()
    title, desc, body = body.split("\n", 2)
    page = head.replace("TITLE_", title).replace("DESC_", desc).replace("<!--META-->", meta_block(p))
    p.parent.mkdir(exist_ok=True)
    p.write_text(page + fill(body))
    print(
        p,
        len(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style).*?</\1>", "", p.read_text(), flags=re.DOTALL)).split()),
        "words",
    )
