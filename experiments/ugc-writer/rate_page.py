# ruff: noqa: E501  (HTML template lines)
"""The blind human rating page (local only: it shows real creators' scripts) and the reader for its answers.

    ../../.venv/bin/python rate_page.py build   # freeze the pairs -> data/rate/{index.html, pairs.js, key.json}
    ../../.venv/bin/python rate_page.py read    # data/rate/ratings.json (downloaded from the page) -> results/human_ratings.json

Each screen shows a test brief (their brief style) and two scripts written for it, in random order; the rater answers
two questions: which would you more likely watch to the end, and which makes you want the product more (A, B or
can't tell). The selected (best-of-8) draft of each arm is used. Comparisons (60 pairs, briefs drawn with seed 0):
our round-3 writer vs the real script (15), vs GPT-5.5 (15), vs Qwen3.8-27B (10), vs untrained Inkling (10); GPT-5.5 vs
the real script (10). Plus 6 repeats of earlier pairs with sides swapped, to measure the rater's consistency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np
from common import DATA, SEED, briefs, read_jsonl, save_json, scripts, select

RATE = DATA / "rate"
KIND = "theirs"
PLAN = [
    ("r3_theirs", "real", 15),
    ("r3_theirs", "gpt55", 15),
    ("r3_theirs", "qwen38", 10),
    ("r3_theirs", "base", 10),
    ("gpt55", "real", 10),
]
REPEATS = 6


def selected(arm: str) -> dict[str, str]:
    stem = f"{arm}_{KIND}"
    drafts = {(d["id"], d["k"]): d["text"] for d in read_jsonl(DATA / "drafts" / f"{stem}.jsonl")}
    return {rid: drafts[(rid, s["best"])] for rid, s in select(read_jsonl(DATA / "scored" / f"{stem}.jsonl")).items()}


def build() -> None:
    rng = random.Random(SEED)
    b = briefs(KIND)
    texts = {"real": {s["id"]: s["script"] for s in scripts()}}
    for arm in sorted({x for p in PLAN for x in p[:2]} - {"real"}):
        texts[arm] = selected(arm)
    base = []
    for left, right, n in PLAN:
        pool = sorted(set(texts[left]) & set(texts[right]) & set(b))
        for rid in rng.sample(pool, min(n, len(pool))):
            base.append({"left": left, "right": right, "rid": rid, "left_a": rng.random() < 0.5})
    rng.shuffle(base)
    order = [dict(p, rep=None) for p in base]
    for i in sorted(rng.sample(range(len(base) // 2), REPEATS)):
        order.insert(
            rng.randint(len(base) // 2 + 1, len(order)),
            dict(base[i], left_a=not base[i]["left_a"], rep=i),
        )
    first_id = {}
    for n, p in enumerate(order, 1):
        if p["rep"] is None:
            first_id[(p["left"], p["right"], p["rid"])] = f"p{n:03d}"
    out, key = [], {}
    for n, p in enumerate(order, 1):
        pid = f"p{n:03d}"
        lt, rt = texts[p["left"]][p["rid"]], texts[p["right"]][p["rid"]]
        a, bb = (lt, rt) if p["left_a"] else (rt, lt)
        out.append({"id": pid, "brief": b[p["rid"]], "a": a, "b": bb})
        key[pid] = {
            "left": p["left"],
            "right": p["right"],
            "brief_id": p["rid"],
            "left_is": "A" if p["left_a"] else "B",
            "repeat_of": None if p["rep"] is None else first_id[(p["left"], p["right"], p["rid"])],
        }
    set_hash = hashlib.sha1(json.dumps(out, sort_keys=True).encode()).hexdigest()[:12]
    RATE.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"hash": set_hash, "pairs": out}, ensure_ascii=False)
    (RATE / "pairs.js").write_text(f"const SET = {payload};\n")
    (RATE / "key.json").write_text(json.dumps({"hash": set_hash, "key": key}, indent=1))
    (RATE / "index.html").write_text(PAGE)
    save_json(
        "rating_set.json",
        {
            "hash": set_hash,
            "n_pairs": len(out),
            "plan": PLAN,
            "repeats": REPEATS,
            "status": "frozen, not yet rated",
        },
    )
    print(f"{len(out)} pairs frozen (hash {set_hash}): {RATE / 'index.html'}")


def read() -> None:
    k = json.loads((RATE / "key.json").read_text())
    r = json.loads((RATE / "ratings.json").read_text())
    assert r.get("set_hash") == k["hash"], "ratings were made on a different pair set"
    res: dict = {}
    rep = {"watch": [], "want": []}
    for pid, info in k["key"].items():
        ans = r["ratings"].get(pid)
        if not ans:
            continue
        for q in ("watch", "want"):
            a = ans.get(q)
            if a is None:
                continue
            if info["repeat_of"]:
                first = (r["ratings"].get(info["repeat_of"]) or {}).get(q)
                k0 = k["key"][info["repeat_of"]]
                if first and first != "?" and a != "?":
                    rep[q].append((first == k0["left_is"]) == (a == info["left_is"]))
                continue
            win = 0.5 if a == "?" else float(a == info["left_is"])
            res.setdefault(f"{info['left']} vs {info['right']}", {}).setdefault(q, []).append(win)
    rng = np.random.default_rng(SEED)
    out = {
        "set_hash": k["hash"],
        "repeat_consistency": {q: (float(np.mean(v)) if v else None) for q, v in rep.items()},
        "comparisons": {},
    }
    for comp, qs in res.items():
        out["comparisons"][comp] = {}
        for q, v in qs.items():
            a = np.array(v)
            draws = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
            out["comparisons"][comp][q] = {
                "n": len(v),
                "left_win_rate": round(float(a.mean()), 3),
                "lo": round(float(np.percentile(draws, 2.5)), 3),
                "hi": round(float(np.percentile(draws, 97.5)), 3),
            }
    save_json("human_ratings.json", out)
    print(json.dumps(out, indent=1))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which Script Wins</title>
<meta name="robots" content="noindex">
<style>
:root{--bg:#f7f5f1;--panel:#fffdf9;--ink:#1f1d1a;--muted:#6b665e;--line:#e3ddd3;--accent:#c2541b;--accent-ink:#fff;--focus:#2f5d8a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16140f;--panel:#1f1c17;--ink:#ece6dc;--muted:#a39b8e;--line:#36312a;--accent:#e0743a;--accent-ink:#1a120c;--focus:#7fa8d1}}
:root[data-theme="dark"]{--bg:#16140f;--panel:#1f1c17;--ink:#ece6dc;--muted:#a39b8e;--line:#36312a;--accent:#e0743a;--accent-ink:#1a120c;--focus:#7fa8d1}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font:16px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:20px 16px 80px}
h1{font:600 22px/1.2 ui-serif,Georgia,serif;margin:0 0 6px}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--muted)}
.brief{background:var(--panel);border:1px dashed var(--line);border-radius:10px;padding:10px 14px;margin:0 0 12px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:10px 0 16px}.bar>i{display:block;height:100%;background:var(--accent);width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:700px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;white-space:pre-wrap;min-height:120px;max-height:55vh;overflow:auto}
.card h2{margin:0 0 8px;font:600 12px/1 ui-monospace,Menlo,monospace;letter-spacing:.08em;color:var(--muted)}
.q{margin-top:14px}.q b{display:block;margin-bottom:6px}
.btns{display:flex;gap:10px;flex-wrap:wrap}
button{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:10px 16px;cursor:pointer;min-height:44px}
button.on,button.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
button:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
p{max-width:75ch}
</style>
</head>
<body>
<div class="wrap">
  <h1>Which short-video script works better?</h1>
  <p>Each screen shows a brief for a short creator video and two scripts written for it. Some are real creators'
  scripts, some were written by models; you are not told which. Answer both questions (keys <b>1</b>/<b>2</b>/<b>3</b>
  for the first, <b>q</b>/<b>w</b>/<b>e</b> for the second); the page moves on once both are answered. Answers stay in
  this browser; press <b>Download answers</b> and save the file as <span class="mono">data/rate/ratings.json</span>.
  Nothing is sent anywhere.</p>
  <div class="mono" id="count"></div>
  <div class="bar"><i id="prog"></i></div>
  <div class="brief"><span class="mono">BRIEF</span><div id="br"></div></div>
  <div class="grid">
    <div class="card"><h2>SCRIPT A</h2><div id="ta"></div></div>
    <div class="card"><h2>SCRIPT B</h2><div id="tb"></div></div>
  </div>
  <div class="q"><b>Which would you more likely watch to the end?</b>
    <div class="btns"><button data-q="watch" data-v="A">A (1)</button><button data-q="watch" data-v="B">B (2)</button><button data-q="watch" data-v="?">Can't tell (3)</button></div></div>
  <div class="q"><b>Which makes you want the product more?</b>
    <div class="btns"><button data-q="want" data-v="A">A (q)</button><button data-q="want" data-v="B">B (w)</button><button data-q="want" data-v="?">Can't tell (e)</button></div></div>
  <div class="btns" style="margin-top:18px"><button id="back">Back</button><button class="primary" id="dl">Download answers</button></div>
</div>
<script src="pairs.js"></script>
<script>
(function(){
  const P = SET.pairs, KEY = "ugc-rate-" + SET.hash, $ = id => document.getElementById(id);
  let st = {set_hash: SET.hash, pos: 0, ratings: {}};
  try { const s = JSON.parse(localStorage.getItem(KEY) || "null"); if (s && s.set_hash === SET.hash) st = s; } catch (e) {}
  function save(){ try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} }
  function done(id){ const r = st.ratings[id]; return r && r.watch && r.want; }
  function show(){
    const n = P.filter(p => done(p.id)).length;
    $("count").textContent = (st.pos < P.length ? "Pair " + (st.pos + 1) : "Done") + " of " + P.length + " · " + n + " answered";
    $("prog").style.width = (100 * n / P.length) + "%";
    if (st.pos >= P.length){ $("br").textContent = ""; $("ta").textContent = "All pairs answered. Download your answers."; $("tb").textContent = ""; return; }
    const p = P[st.pos], r = st.ratings[p.id] || {};
    $("br").textContent = p.brief; $("ta").textContent = p.a; $("tb").textContent = p.b;
    document.querySelectorAll("button[data-q]").forEach(b => b.classList.toggle("on", r[b.dataset.q] === b.dataset.v));
  }
  function pick(q, v){
    if (st.pos >= P.length) return;
    const id = P[st.pos].id; st.ratings[id] = Object.assign({}, st.ratings[id], {[q]: v});
    if (done(id)) st.pos++;
    save(); show();
  }
  function back(){ st.pos = Math.max(0, st.pos - 1); save(); show(); }
  function download(){
    const blob = new Blob([JSON.stringify(st, null, 1)], {type: "application/json"});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "ratings.json";
    document.body.appendChild(a); a.click(); a.remove();
  }
  document.querySelectorAll("button[data-q]").forEach(b => b.onclick = () => pick(b.dataset.q, b.dataset.v));
  $("back").onclick = back; $("dl").onclick = download;
  const keys = {"1": ["watch","A"], "2": ["watch","B"], "3": ["watch","?"], "q": ["want","A"], "w": ["want","B"], "e": ["want","?"]};
  document.addEventListener("keydown", e => {
    const k = e.key.toLowerCase();
    if (keys[k]) pick(keys[k][0], keys[k][1]);
    else if (k === "backspace") { e.preventDefault(); back(); }
  });
  show();
})();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "read"])
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    else:
        read()


if __name__ == "__main__":
    main()
