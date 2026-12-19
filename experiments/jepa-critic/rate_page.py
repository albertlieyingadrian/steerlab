"""The blind rating page for one expert (local only), and the reader for its answers.

    python rate_page.py build     # downloads 120 test videos -> data/rate/{index.html, set.js, key.json, v/}
    python rate_page.py read      # data/rate/ratings.json (downloaded from the page) -> results/expert_ratings.json

120 test videos, 20 per generator, drawn with seed 0, plus 10 repeats placed later to measure the rater's consistency. Every video is re-encoded to the same
512 x 320 frame, because size and shape would give the generator away. Names, scores and the crowd's ratings are only in key.json.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = HERE / "data" / "rate"
ITEMS = HERE.parent / "physics-judge" / "results" / "items.csv"


def fetch(job: tuple[str, str]) -> None:
    pid, url = job
    out, raw = RATE / "v" / f"{pid}.mp4", RATE / f"{pid}.raw.mp4"
    if out.exists():
        return
    safe = urllib.parse.quote(url, safe="".join(chr(c) for c in range(33, 127)))
    req = urllib.request.Request(safe, headers={"User-Agent": "research-client"})
    raw.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    fit = "scale=512:320:force_original_aspect_ratio=decrease,pad=512:320:(ow-iw)/2:(oh-ih)/2,setsar=1"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-vf", fit, "-an", "-map_metadata", "-1"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out], check=True)
    raw.unlink()


def build() -> None:
    rng = random.Random(0)
    rows = [r for r in csv.DictReader(ITEMS.open()) if r["split"] == "test"]
    picked = []
    for g in sorted({r["model_name"] for r in rows}):
        picked += rng.sample([r for r in rows if r["model_name"] == g], 20)
    rng.shuffle(picked)
    order = [(r, None) for r in picked]
    for r in rng.sample(picked[:60], 10):
        order.insert(rng.randint(70, len(order)), (r, r["video"]))
    (RATE / "v").mkdir(parents=True, exist_ok=True)
    show, key, jobs = [], {}, []
    for n, (r, again) in enumerate(order, 1):
        pid = f"p{n:03d}"
        show.append({"id": pid, "prompt": r["caption"]})
        key[pid] = {"video": r["video"], "generator": r["model_name"], "repeat": again is not None}
        jobs.append((pid, r["video_url"]))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    (RATE / "set.js").write_text("const SET = " + json.dumps(show, ensure_ascii=False) + ";\n")
    (RATE / "key.json").write_text(json.dumps(key, indent=1))
    (RATE / "index.html").write_text(PAGE)
    print(len(show), "screens:", RATE / "index.html")


def read() -> None:
    key, got = (json.loads((RATE / f).read_text()) for f in ("key.json", "ratings.json"))
    first, again = {}, {}
    for pid, info in key.items():
        if pid in got:
            (again if info["repeat"] else first)[info["video"]] = got[pid]
    out = {"ratings": first, "repeats": again}
    (HERE / "results" / "expert_ratings.json").write_text(json.dumps(out, indent=1) + "\n")
    same = [abs(first[v] - again[v]) <= 1 for v in again if v in first]
    print(len(first), "videos rated;", sum(same), "of", len(same), "repeats within one point")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Does this video follow physics?</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f6f3ee;color:#1d272a}
main{max-width:640px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:21px;margin:0 0 6px}p{margin:8px 0}
video{width:100%;background:#000;border-radius:8px;display:block}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
button{font:inherit;flex:1;min-height:46px;border:1px solid #c9c4ba;border-radius:8px;background:#fff;color:inherit;cursor:pointer}
button.on{background:#c9561c;color:#fff;border-color:#c9561c}button:focus-visible{outline:3px solid #2f5d8a}
small{color:#586468}
</style></head><body><main>
<h1>Does this video follow physics?</h1>
<p>Watch, then rate how well the motion follows everyday physics. Ignore how pretty it is and whether it matches its prompt.
<b>1</b> clearly impossible, <b>3</b> something is off, <b>5</b> nothing wrong.
Keys 1 to 5, space to replay, Backspace to go back. You can stop and come back: answers stay in this browser.</p>
<p><small id="count"></small></p><video id="v" autoplay muted loop playsinline controls></video>
<p><small>Prompt: <span id="prompt"></span></small></p>
<div class="row" id="marks"></div>
<div class="row"><button id="back">Back</button><button id="save">Download answers</button></div>
<p><small>When done, save the file as <code>ratings.json</code> in the same folder as this page.</small></p>
</main><script src="set.js"></script><script>
const $=i=>document.getElementById(i),K="jepa-critic-rate";let a={},at=0;
try{a=JSON.parse(localStorage.getItem(K))||{}}catch(e){}
at=SET.findIndex(x=>!(x.id in a));if(at<0)at=SET.length-1;
for(let n=1;n<=5;n++){const b=document.createElement("button");b.textContent=n;b.onclick=()=>pick(n);$("marks").append(b)}
function show(){const x=SET[at];$("v").src="v/"+x.id+".mp4";$("prompt").textContent=x.prompt;
 $("count").textContent="Video "+(at+1)+" of "+SET.length+" · "+Object.keys(a).length+" rated";
 [...$("marks").children].forEach((b,i)=>b.classList.toggle("on",a[x.id]===i+1))}
function pick(n){a[SET[at].id]=n;try{localStorage.setItem(K,JSON.stringify(a))}catch(e){}
 if(at<SET.length-1)at++;show()}
$("back").onclick=()=>{at=Math.max(0,at-1);show()};
$("save").onclick=()=>{const l=document.createElement("a");l.href=URL.createObjectURL(new Blob([JSON.stringify(a,null,1)],{type:"application/json"}));l.download="ratings.json";l.click()};
addEventListener("keydown",e=>{if(e.key>="1"&&e.key<="5"){e.preventDefault();pick(+e.key)}
 else if(e.key==="Backspace"){e.preventDefault();$("back").click()}
 else if(e.key===" "){e.preventDefault();$("v").currentTime=0;$("v").play()}});
show();
</script></body></html>
"""

if __name__ == "__main__":
    {"build": build, "read": read}[sys.argv[1]]()
