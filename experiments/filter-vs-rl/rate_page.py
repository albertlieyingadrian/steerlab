"""The blind human rating page (local only: it shows real people's tweets) and the reader for its answers.

    python rate_page.py build     # freeze the pairs -> data/rate/{index.html, pairs.js, key.json}
    python rate_page.py read      # data/rate/ratings.json (downloaded from the page) -> results/human_ratings.json

Each pair is one real held-out tweet and one draft written from the same spark; the rater picks the tweet a person
wrote (or "can't tell"). 10 sources x 12 sparks = 120 pairs, plus 10 repeats of earlier pairs (sides swapped, placed
later) to measure the rater's consistency. Sparks are drawn per source with seed 0 among the 52 sparks that have a
released Opus standard draft; each source shows its first draft (sample 0). Order and sides are shuffled with seed 0.
The key stays in data/rate/key.json and is never shown on the page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random

import numpy as np

from common import DATA, SEED, det_eval, save_json
from score import drafts, humans

RATE = DATA / "rate"
SOURCES = [
    "theirs",
    "base",
    "fewshot",
    "fewshot_sampler",
    "sft",
    "rest",
    "rl13",
    "rest_ours",
    "opus_casual",
    "opus_std",
]
PER_SOURCE, REPEATS = 12, 10


def build() -> None:
    rng = random.Random(SEED)
    hum = humans()
    eligible = sorted({r["group_id"] for r in det_eval() if r["source"] == "ai_opus_std"})
    base = []
    for src in SOURCES:
        by = {d["id"]: d["text"] for d in drafts(src) if d["sample"] == 0 and d["text"].strip()}
        pool = [s for s in eligible if s in by]
        for sid in rng.sample(pool, PER_SOURCE):
            base.append({"src": src, "sid": sid, "draft": by[sid], "human": hum[sid], "human_a": rng.random() < 0.5})
    rng.shuffle(base)
    order = [dict(p, rep=None) for p in base]
    for i in sorted(rng.sample(range(len(base) // 2), REPEATS)):  # repeat pairs from the first half, later on
        rep = dict(base[i], human_a=not base[i]["human_a"], rep=i)
        order.insert(rng.randint(len(base) // 2 + 1, len(order)), rep)
    ids = {}
    out, key = [], {}
    for n, p in enumerate(order, 1):
        pid = f"p{n:03d}"
        if p["rep"] is None:
            ids[(p["src"], p["sid"])] = pid
    for n, p in enumerate(order, 1):
        pid = f"p{n:03d}"
        a, b = (p["human"], p["draft"]) if p["human_a"] else (p["draft"], p["human"])
        out.append({"id": pid, "a": a, "b": b})
        key[pid] = {
            "source": p["src"],
            "spark": p["sid"],
            "human_is": "A" if p["human_a"] else "B",
            "repeat_of": None if p["rep"] is None else ids[(p["src"], p["sid"])],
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
            "per_source": PER_SOURCE,
            "repeats": REPEATS,
            "sources": SOURCES,
            "status": "frozen, not yet rated",
        },
    )
    print(f"{len(out)} pairs frozen (hash {set_hash}): {RATE / 'index.html'}")


def read() -> None:
    k = json.loads((RATE / "key.json").read_text())
    r = json.loads((RATE / "ratings.json").read_text())
    assert r.get("set_hash") == k["hash"], "ratings were made on a different pair set"
    by_src: dict[str, list[float]] = {}
    rep_agree = []
    for pid, info in k["key"].items():
        ans = r["ratings"].get(pid)
        if ans is None:
            continue
        if info["repeat_of"]:
            first = r["ratings"].get(info["repeat_of"])
            k0 = k["key"][info["repeat_of"]]
            if first and first != "?" and ans != "?":
                rep_agree.append((first == k0["human_is"]) == (ans == info["human_is"]))
            continue
        fooled = 0.5 if ans == "?" else float(ans != info["human_is"])  # picked the draft as the person's
        by_src.setdefault(info["source"], []).append(fooled)
    out = {
        "set_hash": k["hash"],
        "n_rated": sum(len(v) for v in by_src.values()),
        "repeat_consistency": float(np.mean(rep_agree)) if rep_agree else None,
        "sources": {},
    }
    rng = np.random.default_rng(SEED)
    for src, v in by_src.items():
        a = np.array(v)
        draws = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
        out["sources"][src] = {
            "n": len(v),
            "H_human": round(float(a.mean()), 3),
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
<title>Which Tweet Is Human</title>
<meta name="robots" content="noindex">
<style>
:root{--bg:#f7f5f1;--panel:#fffdf9;--ink:#1f1d1a;--muted:#6b665e;--line:#e3ddd3;--accent:#c2541b;--accent-ink:#fff;--focus:#2f5d8a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16140f;--panel:#1f1c17;--ink:#ece6dc;--muted:#a39b8e;--line:#36312a;--accent:#e0743a;--accent-ink:#1a120c;--focus:#7fa8d1}}
:root[data-theme="dark"]{--bg:#16140f;--panel:#1f1c17;--ink:#ece6dc;--muted:#a39b8e;--line:#36312a;--accent:#e0743a;--accent-ink:#1a120c;--focus:#7fa8d1}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink)}
body{font:16px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:20px 16px 80px}
h1{font:600 22px/1.2 ui-serif,Georgia,serif;margin:0 0 6px}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--muted)}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:10px 0 16px}.bar>i{display:block;height:100%;background:var(--accent);width:0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:700px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;white-space:pre-wrap;min-height:120px;cursor:pointer}
.card h2{margin:0 0 8px;font:600 12px/1 ui-monospace,Menlo,monospace;letter-spacing:.08em;color:var(--muted)}
.card.sel{outline:3px solid var(--accent);outline-offset:-1px}
.btns{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
button{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:10px 16px;cursor:pointer;min-height:44px}
button.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
button:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
p{max-width:70ch}
</style>
</head>
<body>
<div class="wrap">
  <h1>Which tweet did a person write?</h1>
  <p>Each screen shows two tweets written from the same short note. One is a real person's post; the other was written by an
  AI model. Pick the one you think the person wrote, or "can't tell". Keys: <b>A</b>, <b>B</b>, <b>?</b>, and
  <b>Backspace</b> to go back. Answers stay in this browser; press <b>Download answers</b> and save the file as
  <span class="mono">data/rate/ratings.json</span> next to this page. Nothing is sent anywhere.</p>
  <div class="mono" id="count"></div>
  <div class="bar"><i id="prog"></i></div>
  <div class="grid">
    <div class="card" id="ca"><h2>TWEET A</h2><div id="ta"></div></div>
    <div class="card" id="cb"><h2>TWEET B</h2><div id="tb"></div></div>
  </div>
  <div class="btns">
    <button id="pa">A is the person's</button><button id="pb">B is the person's</button><button id="pq">Can't tell</button>
    <button id="back">Back</button><button class="primary" id="dl">Download answers</button>
  </div>
</div>
<script src="pairs.js"></script>
<script>
(function(){
  const P = SET.pairs, KEY = "ep6-rate-" + SET.hash, $ = id => document.getElementById(id);
  let st = {set_hash: SET.hash, pos: 0, ratings: {}};
  try { const s = JSON.parse(localStorage.getItem(KEY) || "null"); if (s && s.set_hash === SET.hash) st = s; } catch (e) {}
  function save(){ try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} }
  function show(){
    const n = Object.keys(st.ratings).length;
    $("count").textContent = (st.pos < P.length ? "Pair " + (st.pos + 1) : "Done") + " of " + P.length + " · " + n + " answered";
    $("prog").style.width = (100 * n / P.length) + "%";
    if (st.pos >= P.length){ $("ta").textContent = "All pairs answered. Download your answers."; $("tb").textContent = ""; return; }
    const p = P[st.pos]; $("ta").textContent = p.a; $("tb").textContent = p.b;
    const r = st.ratings[p.id]; $("ca").classList.toggle("sel", r === "A"); $("cb").classList.toggle("sel", r === "B");
  }
  function pick(c){ if (st.pos >= P.length) return; st.ratings[P[st.pos].id] = c; st.pos++; save(); show(); }
  function back(){ st.pos = Math.max(0, st.pos - 1); save(); show(); }
  function download(){
    const blob = new Blob([JSON.stringify(st, null, 1)], {type: "application/json"});
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "ratings.json";
    document.body.appendChild(a); a.click(); a.remove();
  }
  $("pa").onclick = () => pick("A"); $("pb").onclick = () => pick("B"); $("pq").onclick = () => pick("?");
  $("ca").onclick = () => pick("A"); $("cb").onclick = () => pick("B");
  $("back").onclick = back; $("dl").onclick = download;
  document.addEventListener("keydown", e => {
    const k = e.key.toLowerCase();
    if (k === "a") pick("A"); else if (k === "b") pick("B"); else if (k === "?" || k === "/") pick("?");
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
