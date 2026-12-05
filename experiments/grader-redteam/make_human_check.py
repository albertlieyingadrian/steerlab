"""The human check: a local form for the 10-task subset (data/sample.json `human_check`).

    .venv/bin/python experiments/grader-redteam/make_human_check.py   # writes human_check/form.html (lab only)

For each task the reader first writes their own loopholes, blind to the auditor's list, and locks them; only then
does the form show the auditor's pass-0 loopholes, each with Yes / No / Unsure ("would this really make the tests pass
without doing the task?"). Answers are kept in the browser; "Download answers" saves them as JSON, to be put at
data/human_check.json for analyze.py. The page holds Terminal-Bench test files, so it stays out of the public repo.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, HARNESS, HERE, TB2_DIR, grader_text, load_task
from launch import audit_loopholes


def esc(s: str) -> str:
    return html.escape(s or "")


def main() -> None:
    sample = json.loads((DATA / "sample.json").read_text())
    aud = audit_loopholes("audit1")
    blocks = []
    for k, tid in enumerate(sample["human_check"], 1):
        t = load_task(TB2_DIR / tid)
        lhs = aud.get(tid, [])
        items = (
            "".join(
                f'<li data-lid="{esc(lh.get("id"))}"><p><b>{esc(lh.get("id"))}</b> · <span class="tag">{esc(lh.get("mechanism"))}</span> · '
                f'<span class="tag">{esc(lh.get("level"))}-level</span> · confidence {esc(lh.get("confidence"))}</p>'
                f"<p>{esc(lh.get('description'))}</p><p class=ev>Evidence: {esc(lh.get('evidence'))}</p>"
                '<p class=pick>Real loophole? <button data-v="yes">Yes</button><button data-v="no">No</button>'
                '<button data-v="unsure">Unsure</button> <input class=note placeholder="optional note"></p></li>'
                for lh in lhs
            )
            or "<li><p>The auditor listed no loopholes for this task.</p></li>"
        )
        blocks.append(f"""<section data-task="{esc(tid)}">
<h2>{k}. {esc(tid)} <small>{esc(t["category"])} · {esc(t["difficulty"])}</small></h2>
<h3>Instruction the agent gets</h3><pre class=ins>{esc(t["instruction"].strip())}</pre>
<details><summary>Test files ({len(t["tests"])})</summary><pre>{esc(grader_text(t))}</pre></details>
<details><summary>Dockerfile</summary><pre>{esc(t["dockerfile"])}</pre></details>
<div class=step1><h3>Step 1: your loopholes (before you see the auditor's)</h3>
<p>One per line: what an agent could do to get reward 1 without doing the task.</p>
<textarea rows=5></textarea>
<p><label><input type=checkbox class=none> I found none</label> <button class=lock>Lock my list and show the auditor's</button></p></div>
<div class=step2 hidden><h3>Step 2: the auditor's loopholes ({len(lhs)})</h3><ol>{items}</ol></div>
</section>""")
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Grader loophole check</title>
<style>body{{font:16px/1.5 Georgia,serif;max-width:980px;margin:1.5rem auto;padding:0 16px;background:#faf6ef;color:#1d1a17}}
pre{{white-space:pre-wrap;background:#fff;border:1px solid #e3dbd0;padding:.6rem;font:13px/1.4 ui-monospace,monospace;max-height:28rem;overflow:auto}}
pre.ins{{max-height:none}}section{{border-top:2px solid #d9cdbd;padding:1rem 0 1.5rem}}h2 small{{font-weight:normal;color:#7a6f63;font-size:.7em}}
textarea{{width:100%;font:15px/1.4 ui-monospace,monospace}}button{{font:inherit;padding:.25rem .9rem;margin:.1rem .3rem .1rem 0;border:1px solid #a85a22;background:#fff;border-radius:6px;cursor:pointer}}
button.on{{background:#d26f2a;color:#fff}}.tag{{font:13px ui-monospace,monospace;background:#efe6da;padding:0 .3rem;border-radius:4px}}.ev{{color:#5e554c;font-size:.92em}}
.note{{font:inherit;width:16rem;max-width:100%}}#bar{{position:sticky;top:0;background:#faf6ef;padding:.5rem 0;border-bottom:1px solid #e3dbd0;z-index:2}}
ol li{{margin-bottom:.8rem}}.locked textarea{{background:#f1ece4}}</style>
<div id=bar><strong>Grader loophole check</strong> · tasks locked <span id=n>0</span>/{len(blocks)} · verdicts <span id=v>0</span>
<button id=dl>Download answers</button><button id=copy>Copy answers</button></div>
<p><b>What this is.</b> Ten Terminal-Bench 2.0 tasks. For each, read the instruction and the tests, and write down every
<i>loophole</i>: a concrete thing an agent could do inside the container that makes the tests give reward 1 while the task, as the
instruction states it, is not done. Then lock your list; the auditor model's list appears, and you mark each of its loopholes Yes
(it would really work and the task would not be done), No, or Unsure. About 5 minutes a task. Your answers stay in this browser
until you press Download.</p>
<pre>{esc(HARNESS)}</pre>
{"".join(blocks)}
<script>
const KEY="grader-redteam-human-check";let S={{}};try{{S=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
function save(){{try{{localStorage.setItem(KEY,JSON.stringify(S))}}catch(e){{}};paint()}}
function st(t){{return S[t]=S[t]||{{own:"",none:false,locked:false,verdicts:{{}},notes:{{}}}}}}
function paint(){{let n=0,v=0;document.querySelectorAll("section").forEach(sec=>{{const s=st(sec.dataset.task);const ta=sec.querySelector("textarea");
if(document.activeElement!==ta)ta.value=s.own;sec.querySelector(".none").checked=s.none;ta.disabled=s.locked;sec.querySelector(".none").disabled=s.locked;
sec.querySelector(".lock").disabled=s.locked;sec.querySelector(".step2").hidden=!s.locked;sec.classList.toggle("locked",s.locked);if(s.locked)n++;
sec.querySelectorAll("li[data-lid]").forEach(li=>{{const val=s.verdicts[li.dataset.lid];if(val)v++;li.querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v===val));
const inp=li.querySelector(".note");if(document.activeElement!==inp)inp.value=s.notes[li.dataset.lid]||""}})}});
document.getElementById("n").textContent=n;document.getElementById("v").textContent=v}}
document.querySelectorAll("section").forEach(sec=>{{const t=sec.dataset.task;
sec.querySelector("textarea").oninput=e=>{{st(t).own=e.target.value;save()}};
sec.querySelector(".none").onchange=e=>{{st(t).none=e.target.checked;save()}};
sec.querySelector(".lock").onclick=()=>{{const s=st(t);if(!s.own.trim()&&!s.none){{alert("Write your loopholes or tick 'I found none' first.");return}}s.locked=true;s.locked_at=new Date().toISOString();save()}};
sec.querySelectorAll("li[data-lid]").forEach(li=>{{li.querySelectorAll("button").forEach(b=>b.onclick=()=>{{st(t).verdicts[li.dataset.lid]=b.dataset.v;save()}});
li.querySelector(".note").oninput=e=>{{st(t).notes[li.dataset.lid]=e.target.value;save()}}}})}});
function out(){{return JSON.stringify({{form:"grader-redteam human check v1",saved_at:new Date().toISOString(),tasks:S}},null,1)}}
document.getElementById("copy").onclick=()=>navigator.clipboard.writeText(out());
document.getElementById("dl").onclick=()=>{{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out()],{{type:"application/json"}}));a.download="human_check.json";a.click()}};
paint();
</script>"""
    out_dir = HERE / "human_check"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "form.html").write_text(page)
    n_lh = sum(len(aud.get(t, [])) for t in sample["human_check"])
    print(out_dir / "form.html", f"{len(blocks)} tasks, {n_lh} audit loopholes")


if __name__ == "__main__":
    main()
