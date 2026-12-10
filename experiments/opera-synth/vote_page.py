"""A local page for the note author's own blind votes on 100 real-arm test pairs, and the reader for its results.

    T=data/venv-tinker/bin/python
    $T vote_page.py build     # -> data/real/user_vote/index.html and key.json (gitignored: real thread text)
    $T vote_page.py read data/real/user_vote/votes.json   # -> results/real/user_vote.json (aggregates only)

Pairs: 50 x (trained on the main judge vs untrained Inkling) and 50 x (trained on the main judge vs the real
comment), on 100 random test questions, sides shuffled. The page shows the situation, the thread, the author's
role and the two candidates; it never shows which is which. Votes are kept in the browser (localStorage) and
downloaded as votes.json with the button at the top. The page works offline and sends nothing anywhere.
"""

# ruff: noqa: E501  (the page's inline CSS and JavaScript are kept on long lines)
from __future__ import annotations

import argparse
import html
import json
import random

import arm_data
from common import DATA, RESULTS, mean_ci

OUT = DATA / "real" / "user_vote"
RUN = "inkling_s2-rm"


def cmd_build() -> None:
    A = arm_data.load("real")
    qs = sorted(A.questions("test"), key=lambda q: q["qid"])
    rng = random.Random(2026)
    picked = rng.sample(qs, 100)
    pairs = []
    for i, q in enumerate(picked):
        other = "inkling_base" if i < 50 else "real"
        a, b = (RUN, other) if rng.random() < 0.5 else (other, RUN)
        pairs.append({"id": f"p{i:03d}", "qid": q["qid"], "A": a, "B": b})
    rng.shuffle(pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(pairs, indent=1))
    cards = []
    for n, p in enumerate(pairs, 1):
        q = A.question(p["qid"])
        thread = "".join(
            f"<div class='m'><b>{html.escape(m['speaker'])}</b> {html.escape(m['text'][:900])}</div>"
            for m in q["thread"][-6:]
        )
        cards.append(f"""<section class="card" id="{p["id"]}"><h2>{n} / {len(pairs)}</h2>
<p class="sit"><b>Situation.</b> {html.escape(q["situation"])}</p>
<p class="who">Next comment by the author, a {html.escape(q["author_role"])} of {html.escape(q["repo"])}.</p>
<details><summary>Thread (last messages)</summary>{thread}</details>
<div class="pair"><div class="opt"><h3>A</h3><pre>{html.escape(A.text(p["A"], p["qid"]))}</pre></div>
<div class="opt"><h3>B</h3><pre>{html.escape(A.text(p["B"], p["qid"]))}</pre></div></div>
<p class="btns"><button data-v="A">A is the better next comment</button><button data-v="B">B is better</button>
<button data-v="tie">Can't tell</button></p></section>""")
    style = """body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px;background:#fff;color:#1d272a}
.card{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:16px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:640px){.pair{grid-template-columns:1fr}}
pre{white-space:pre-wrap;font:14px/1.45 system-ui,sans-serif;background:#f6f6f4;padding:8px;border-radius:6px}
.m{margin:6px 0;font-size:13px}button{font:inherit;padding:6px 12px;margin-right:8px;border-radius:6px;border:1px solid #888;background:#fff;cursor:pointer}
button.on{background:#c9561c;color:#fff;border-color:#c9561c}#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}"""
    script = """const K="opera-user-vote";let v={};try{v=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function paint(){document.querySelectorAll(".card").forEach(c=>{c.querySelectorAll("button").forEach(b=>b.classList.toggle("on",v[c.id]===b.dataset.v))});document.getElementById("n").textContent=Object.keys(v).length}
document.querySelectorAll(".card button").forEach(b=>b.onclick=()=>{v[b.closest(".card").id]=b.dataset.v;try{localStorage.setItem(K,JSON.stringify(v))}catch(e){}paint()});
document.getElementById("dl").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,1)],{type:"application/json"}));a.download="votes.json";a.click()};
paint();"""
    page = (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>Blind vote: next comment</title>'
        f'<style>{style}</style></head><body><div id="bar">Voted <span id="n">0</span> / {len(pairs)} · '
        f'<button id="dl">Download my votes</button></div>'
        "<p>Each card is a real moment in a public open-source discussion. Two candidate next comments are shown, "
        "in random order. Pick the one you would rather see from a good colleague in that thread. Your choices "
        "stay in this browser until you download them.</p>"
        f"{''.join(cards)}<script>{script}</script></body></html>"
    )
    (OUT / "index.html").write_text(page)
    print(f"wrote {OUT / 'index.html'} ({len(pairs)} pairs)")


def cmd_read(path: str) -> None:
    key = {p["id"]: p for p in json.loads((OUT / "key.json").read_text())}
    with open(path) as fh:
        votes = json.load(fh)
    res = {}
    for other in ("inkling_base", "real"):
        wins = []
        for pid, choice in votes.items():
            p = key.get(pid)
            if not p or other not in (p["A"], p["B"]) or choice == "tie":
                continue
            wins.append(1.0 if p[choice] == RUN else 0.0)
        if wins:
            m, lo, hi = mean_ci(wins)
            res[f"{RUN}>{other}"] = {"n": len(wins), "p": m, "lo": lo, "hi": hi}
    res["ties"] = sum(1 for c in votes.values() if c == "tie")
    res["voted"] = len(votes)
    out = RESULTS / "real" / "user_vote.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "read"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build()
    else:
        cmd_read(a.path)


if __name__ == "__main__":
    main()
