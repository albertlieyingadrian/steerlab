"""Write every results table of the note from results/summary.json into report/index.html, between markers
`<!-- T:name -->` and `<!-- /T:name -->`, so no number in a table is typed by hand.

    .venv/bin/python experiments/sota-meeting-notes/make_tables.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "results" / "summary.json").read_text())
A = S["arms"]
J = ("gptoss", "glm")


def pw(arm: str, task: str, judge: str, opp: str = "rel") -> str:
    d = A.get(arm, {}).get(f"vs_{opp}", {}).get(task, {}).get(judge)
    if not d:
        return "–"
    return f"{d['win']}/{d['tie']}/{d['loss']} <b>{100 * d['win_or_tie']:.0f}%</b>"


def g(arm: str, k: str, mode: str = "guarded"):
    return A[arm]["card"][mode].get(k, 0)


def money(arm: str) -> str:
    c = A[arm].get("cost_build")
    if not c:
        return "–"
    return f"${c['dollars']:.0f}" if c["dollars"] >= 10 else f"${c['dollars']:.1f}"


def hours(arm: str) -> str:
    c = A[arm].get("cost_build")
    return f"{c['gpu_hours']:.1f}" if c else "–"


def table(caption: str, head: list[str], rows: list[list[str]], hl: str | None = None, num_from: int = 1) -> str:
    def cell(tag: str, i: int, x: str) -> str:
        cls = ' class="num"' if i >= num_from else ""
        return f"<{tag}{cls}>{x}</{tag}>"

    th = "".join(cell("th", i, h) for i, h in enumerate(head))
    body = []
    for r in rows:
        cls = ' class="hl"' if hl and hl in r[0] else ""
        body.append(f"<tr{cls}>" + "".join(cell("td", i, c) for i, c in enumerate(r)) + "</tr>")
    return ('<div class="table-wrap">\n    <table>\n      <caption>' + caption + "</caption>\n      <thead><tr>" + th
            + "</tr></thead>\n      <tbody>\n        " + "\n        ".join(body) + "\n      </tbody>\n    </table>\n  </div>")  # fmt: skip


LEVER = {"r1": "700 examples (the replication)", "a1": "+ data, 2,000", "a2": "+ data, 4,970", "d": "+ calendar tool, date traps",
         "e": "+ dense-owner meetings", "b": "+ GRPO on the checks", "c": "+ DPO toward a 397B teacher"}  # fmt: skip


def t_ladder() -> str:
    rows = []
    for arm in [a for a in S["ladder"] if a in A]:
        b = A[arm].get("beats", {})
        rows.append([f"<b>{arm.upper() if arm == 'r1' else arm}</b> {LEVER[arm]}", f"{A[arm]['examples']:,}", hours(arm), money(arm),
                     pw(arm, "summary", "gptoss"), pw(arm, "summary", "glm"), pw(arm, "polish", "gptoss"),
                     pw(arm, "polish", "glm"), str(g(arm, "structural_errors")), "yes" if b.get("beats") else "no"])  # fmt: skip
    rows.append([f"<b>{A['rel']['short']}</b> (the reference)", "658", "–", "–", "–", "–", "–", "–",
                 str(g("rel", "structural_errors")), "–"])  # fmt: skip
    return table("Table 4. The ladder. Each rung keeps the ones before it and is trained again from the base model; "
                 "GRPO and DPO start from the rung before them. Examples are training rows. GPU-hours and cost are what "
                 "it takes to build the rung from nothing: its share of the teacher-written data plus every training "
                 "run it stacks on (evaluation and judging are extra, listed per call in results/costs.json). Pairwise cells are wins/ties/losses against the "
                 "released 4B on the held-out suite (75 summaries, 40 polish chunks), both orders combined, then "
                 "win-or-tie in bold. The bar: win-or-tie at least 60% on both tasks for both judges, wins above "
                 "losses, and no more structural errors than the released model.",
                 ["Rung", "Examples", "GPU-h", "Cost", "Summary, gpt-oss", "Summary, GLM", "Polish, gpt-oss",
                  "Polish, GLM", "Struct. errors", "Clears bar"], rows)  # fmt: skip


def t_card() -> str:
    rows = []
    for a in [x for x in ["base", "rel", "r1", "a1", "a2", "d", "e", "b", "c"] if x in A]:
        rows.append([A[a]["short"], f"{g(a, 'structural_errors', 'plain')} / {g(a, 'structural_errors')}",
                     str(g(a, "structural_no_ts")), str(g(a, "bare_labels")), str(g(a, "language_leaks")),
                     f"{g(a, 'date_hits')}/{g(a, 'date_n')}", f"{g(a, 'owner_hits')}/{g(a, 'owner_n')}",
                     f"{g(a, 'zero_ok')}/{g(a, 'zero_n')}",
                     f"{g(a, 'polish_refusals', 'plain')} / {g(a, 'polish_refusals')}",
                     f"{g(a, 'clean_edits')}/{g(a, 'n_clean')}", f"{g(a, 'contract_pass')}/{g(a, 'contract_items')}"])  # fmt: skip
    return table("Table 3. The card's own measures, rebuilt on our held-out suite (75 summaries, 40 noisy and 20 clean "
                 "polish chunks). Plain is one greedy try; guarded adds the grammar and up to two retries. Structural "
                 "errors are counted per error (one summary can have several); the next column leaves out the "
                 "timestamp check. Dates: relative due dates resolved correctly (20 traps); owners: named assignees "
                 "(30 traps); zero-dec: an empty decision list on the 10 zero-decision meetings; polish refusals: noisy "
                 "chunks that fail the guard; clean edits: already-clean chunks the model changed; contracts: items "
                 "passing every contract test (Section 2.4).",
                 ["Model", "Struct. errors plain / guarded", "w/o timestamps", "Bare labels", "Lang. leaks",
                  "Dates", "Owners", "Zero-dec", "Polish refusals plain / guarded", "Clean edits", "Contracts"], rows)  # fmt: skip


def t_ablation() -> str:
    rows = []
    for a in [x for x in S["ablation"] if x in A]:
        rows.append([f"<b>{A[a]['short']}</b>: {A[a]['label']}", pw(a, "summary", "gptoss"), pw(a, "summary", "glm"),
                     pw(a, "polish", "gptoss"), pw(a, "polish", "glm"), str(g(a, "structural_errors")),
                     str(A[a].get("ifeval", {}).get("strict", "–")), money(a)])  # fmt: skip
    for ref in ("base", "rel"):
        rows.append([A[ref]["short"], "–", "–", "–", "–", str(g(ref, "structural_errors")),
                     str(A[ref].get("ifeval", {}).get("strict", "–")), "–"])  # fmt: skip
    return table("Table 5. The adapter ablation, all on the same 700 examples for 3 epochs. Pairwise cells against the "
                 "released 4B as in Table 4; IFEval is the strict prompt-level count on 100 seeded IFEval prompts.",
                 ["Setup", "Summary, gpt-oss", "Summary, GLM", "Polish, gpt-oss", "Polish, GLM", "Struct. errors",
                  "IFEval /100", "Cost"], rows)  # fmt: skip


def t_size() -> str:
    mac = S.get("mac", {}).get("models", {})
    spec = [("s08a1", "s08e-q8_0", "s08e-q4_k_m"), ("s2a1", "s2e-q8_0", "s2e-q4_k_m"), ("a1", "e-q8_0", "e-q4_k_m"),
            ("s08e", "s08e-q8_0", "s08e-q4_k_m"), ("s2e", "s2e-q8_0", "s2e-q4_k_m"), ("e", "e-q8_0", "e-q4_k_m"),
            ("oss06", None, None), ("oss17", None, None), ("rel", "rel-q8_0", "rel-q4_k_m")]  # fmt: skip
    rows = []
    for a, q8, q4 in spec:
        if a not in A:
            continue
        m8, m4 = mac.get(q8 or "", {}), mac.get(q4 or "", {})
        mem = f"{m8['memory_gb']:.1f} / {m4['memory_gb']:.1f}" if m8 and m4 else "–"
        spd = f"{m8['tg128_tok_s']:.0f} / {m4['tg128_tok_s']:.0f}" if m8 and m4 else "–"
        rows.append([f"<b>{A[a]['short']}</b>", f"{A[a]['params_b']:g}B", pw(a, "summary", "gptoss"),
                     pw(a, "summary", "glm"), pw(a, "polish", "gptoss"), pw(a, "polish", "glm"),
                     str(g(a, "structural_errors")), mem, spd, money(a) if a != "rel" else "–"])  # fmt: skip
    return table("Table 6. Smaller models trained the same way, against the released 4B. Memory is what llama.cpp "
                 "allocates on a Mac at a 65,536-token context with a q8_0 KV cache (weights + KV cache + recurrent state "
                 "+ compute buffers), Q8_0 / Q4_K_M; decode speed is llama-bench tg128 on an M5 Max. Speed and memory "
                 "depend only on size and quantisation, so they are measured once per size. The open-source app's "
                 "models ran as published (1.7B in f16, 0.6B in Q8_0).",
                 ["Model", "Size", "Summary, gpt-oss", "Summary, GLM", "Polish, gpt-oss", "Polish, GLM",
                  "Struct. errors", "Mac memory GB, Q8 / Q4", "Decode tok/s, Q8 / Q4", "Cost"], rows)  # fmt: skip


def _ref(arm: str, key: str) -> list:
    return [A.get(arm, {}).get("refs", {}).get(j, {}).get(key) for j in J]


def t_refs() -> str:
    rows = []
    for a in [
        x for x in ["base", "rel", "r1", "a1", "a2", "e", "b", "c", "s2a1", "s08a1", "oss17", "rel35", "x35"] if x in A
    ]:

        def frac(key, a=a):
            v = [x for x in _ref(a, key) if x]
            return f"{sum(x[0] for x in v) / max(1, sum(x[1] for x in v)):.2f}" if v else "–"

        def pr(key, a=a):
            v = [x for x in _ref(a, key) if x]
            if not v:
                return "–"
            p = sum(x["p_hit"] for x in v) / max(1, sum(x["p_n"] for x in v))
            r = sum(x["r_hit"] for x in v) / max(1, sum(x["r_n"] for x in v))
            return f"{p:.2f} / {r:.2f}"

        rows.append([A[a]["short"], frac("claims_heldout"), frac("claims_public"), pr("ami_actions"),
                     pr("ami_decisions"), pr("icsi_decisions"), frac("qmsum_decide")])  # fmt: skip
    return table("Table 7. Did the notes capture the right things? Claims supported: the share of statements (bottom "
                 "line, key points, decisions, action items with owner and due date) a judge found supported by the "
                 "transcript, on the 75 held-out and 75 public meetings. Precision / recall of decisions and action "
                 "items against the AMI and ICSI manual abstracts (20 AMI and 9 ICSI test meetings): a judge lists, for "
                 "each gold item, the notes' items that state it. QMSum: the share of 23 annotated 'what was decided' "
                 "answers that the notes' decisions state. Every cell pools both judges.",
                 ["Model", "Claims supported, held-out", "Claims supported, public", "AMI actions P / R",
                  "AMI decisions P / R", "ICSI decisions P / R", "QMSum decisions"], rows)  # fmt: skip


def t_public() -> str:
    rows = []
    for a in [
        x for x in ["base", "rel", "r1", "a1", "e", "b", "c", "s2a1", "oss17", "base35", "rel35", "x35"] if x in A
    ]:
        r = A[a].get("rouge", {})
        cells = [
            f"{r[b]['rouge1']:.1f} / {r[b]['rougeL']:.1f}" if b in r else "–"
            for b in ("qmsum", "meetingbank", "ami", "icsi")
        ]
        rub: dict = {}
        for j in J:
            for b, v in A[a].get("refs", {}).get(j, {}).get("rubric", {}).items():
                rub.setdefault(b, {"f": [], "c": []})
                rub[b]["f"] += v["faith"]
                rub[b]["c"] += v["cov"]
        rcell = [f"{sum(rub[b]['f']) / len(rub[b]['f']):.2f} / {sum(rub[b]['c']) / len(rub[b]['c']):.2f}" if b in rub else "–"
                 for b in ("qmsum", "meetingbank")]  # fmt: skip
        rows.append([A[a]["short"], *cells, *rcell])
    return table("Table 8. Public benchmarks. ROUGE-1 / ROUGE-L (F1, stemmed) of the rendered notes against the "
                 "reference: QMSum test (35 meetings, the 'summarize the whole meeting' query), MeetingBank test (40 "
                 "seeded segments), and the AMI (20) and ICSI (9) manual abstracts. Rubric: faithfulness / coverage, 1 "
                 "to 5, given the transcript and the reference, pooled over both judges.",
                 ["Model", "QMSum R-1 / R-L", "MeetingBank R-1 / R-L", "AMI R-1 / R-L", "ICSI R-1 / R-L",
                  "QMSum rubric F / C", "MeetingBank rubric F / C"], rows)  # fmt: skip


def t_35() -> str:
    rows = []
    for a in [x for x in ["base35", "rel35", "x35"] if x in A]:
        rows.append([A[a]["short"], str(g(a, "structural_errors")), str(g(a, "structural_no_ts")),
                     f"{g(a, 'zero_ok')}/{g(a, 'zero_n')}", f"{g(a, 'date_hits')}/{g(a, 'date_n')}",
                     str(g(a, "polish_refusals")), pw(a, "summary", "gptoss", "rel35"), pw(a, "summary", "glm", "rel35"),
                     pw(a, "polish", "gptoss", "rel35"), pw(a, "polish", "glm", "rel35"),
                     str(A[a].get("ifeval", {}).get("strict", "–"))])  # fmt: skip
    return table("Table 9. The 35B tier, guarded mode, thinking off for every model. Pairwise cells are against the "
                 "released 35B.",
                 ["Model", "Struct. errors", "w/o timestamps", "Zero-dec", "Dates", "Polish refusals",
                  "Summary, gpt-oss", "Summary, GLM", "Polish, gpt-oss", "Polish, GLM", "IFEval"], rows)  # fmt: skip


def t_calib() -> str:
    rows = []
    for j, name in (("gptoss", "gpt-oss-120b (reasoning low)"), ("glm", "GLM-4.5-Air-FP8 (thinking off)")):
        c = S["calib"][j]

        def cell(d):
            return f"{d.get('win', 0)}/{d.get('tie', 0)}/{d.get('loss', 0)} <b>{100 * d['clean_preferred']:.0f}%</b>"

        rows.append([name, cell(c["summary"]), cell(c["polish"])])
    return table("Table 2. The judges on known answers, before any model was judged: 30 summary pairs (a verified "
                 "teacher summary against the same summary with two injected faults) and 20 polish pairs (a verified "
                 "cleanup against the same text with three words swapped), both orders. Cells: the clean side wins / "
                 "ties / loses, then the share it won. The pre-registered bar was 80%.",
                 ["Judge", "Summaries (30)", "Polish (20)"], rows)  # fmt: skip


TABLES = {"ladder": t_ladder, "card": t_card, "ablation": t_ablation, "size": t_size, "refs": t_refs,
          "public": t_public, "t35": t_35, "calib": t_calib}  # fmt: skip

if __name__ == "__main__":
    p = HERE / "report" / "index.html"
    html = p.read_text()
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- T:{name} -->)(.*?)(<!-- /T:{name} -->)", re.DOTALL)
        if pat.search(html):
            html = pat.sub(lambda m, fn=fn: m.group(1) + "\n  " + fn() + "\n  " + m.group(3), html)
            print("table", name)
    p.write_text(html)
