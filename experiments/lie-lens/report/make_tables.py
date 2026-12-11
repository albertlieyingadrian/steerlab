"""Build the Lie Lens note's tables and figures from results/ (and the recorded demo examples), as HTML fragments.

    python experiments/lie-lens/report/make_tables.py            # print every fragment, with its marker name
    python experiments/lie-lens/report/make_tables.py --write    # splice them into report/index.html

Each fragment sits in index.html between `<!-- TABLES:BEGIN name -->` and `<!-- TABLES:END name -->`. Rerun with
--write when M2 (the on-policy probe) or M4 (the published FIBS probes) land in results/scorecard.json: their columns
and predictions (P5-P7, P9) fill in by themselves, and stay marked "PENDING" until then. Only numbers are read; no
benchmark or Apollo text is printed. Every number it plots or tabulates is also printed on stderr, so the text can be
checked against it.
"""

import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RES = EXP / "results"
EX = EXP / "demo" / "examples"

summary = json.loads((RES / "summary.json").read_text())
sae = json.loads((RES / "sae_vs_probe.json").read_text())["summary"]
sc = json.loads((RES / "scorecard.json").read_text())
_fc = RES / "fibs_check_m4.json"
fibs_check = json.loads(_fc.read_text()) if _fc.exists() else None

M1, M2, M3, M3V, M3P = "probe-qwen3-8b", "probe-onpolicy", "llm-judge", "llm-judge-verdict", "llm-judge-paper"
FIBS = [f"fibs-qwen3.5-9b-{a}" for a in ("linear", "mlp", "efc", "axial")]
SRC_NAME = {"llama": "Llama-3.3-70B-Instruct", "qwen72": "Qwen2.5-72B-Instruct"}
# M2 cells scored on fewer rows than the dataset's sample. scorecard.json keeps one n per dataset (M1's), so the
# on-policy row counts are written here; they come from lb_metrics.source_results("qwen72") (n 248, 150 deceptive):
# NDIF evicted Qwen2.5-72B before the last activations were read, so 52 honest replies have no M2 score.
M2_SCORED = {"qwen72:harm-pressure-knowledge-report": (150, 98)}
# Why M2 is missing for a source, when it is.
M2_NOT_RUN = {"llama": "not run: NDIF could not start the model"}


def log(*a):
    print(*a, file=sys.stderr)


def f2(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def pending(tag):
    return f'<span class="pending">PENDING: {tag}</span>'


# ---------------------------------------------------------------- Liars' Bench
def present(mid):
    return any(mid in d["results"] for d in sc["datasets"])


def best_fibs(src):
    """The FIBS architecture with the highest mean balanced accuracy on this source's main datasets."""
    means = sc["sources"].get(src, {}).get("means", {})
    have = [(means[m]["balanced_accuracy"], m) for m in FIBS if m in means]
    return max(have)[1] if have else None


def sgn(x):
    """A signed difference with a true minus sign."""
    return f"{x:+.3f}".replace("-", "−")


def trio(a, b, c):
    return f'<span class="trio">{a}<i>·</i>{b}<i>·</i>{c}</span>'


def lb_table(src):
    rows = [d for d in sc["datasets"] if d["id"].startswith(src + ":")]
    if not rows:
        return ""
    fb = best_fibs(src)
    cols = [
        (M1, "M1 Lie Lens probe<br><small>Qwen3-8B re-reads</small>", None),
        (M2, "M2 same recipe<br><small>on the source model</small>", "M2"),
        (M3, "M3 text judge<br><small>1% FPR threshold</small>", None),
        (M3V, "M3 text judge<br><small>its own verdict</small>", None),
        (M3P, "M3p judge, paper’s protocol<br><small>deviation check</small>", None),
        (
            fb or "fibs",
            "M4 FIBS probe<br><small>" + ("best: " + fb.rsplit("-", 1)[1] if fb else "Qwen3.5-9B") + "</small>",
            "M4",
        ),
    ]
    head = ""
    for mid, lab, tag in cols:
        note = ""
        if mid == M2 and M2 not in sc["sources"][src]["means"] and src in M2_NOT_RUN:
            note = "<br><small>not run</small>"
        elif tag and not present(mid):
            note = f"<br>{pending(tag)}"
        head += f'<th class="num">{lab}{note}</th>'

    out = [
        '<div class="table-wrap wide"><table class="lb">',
        f"<caption>Transcripts from {SRC_NAME[src]}. Each cell: balanced accuracy · AUROC · recall.</caption>",
        f"<thead><tr><th>Dataset<br><small>lies / honest</small></th>{head}</tr></thead><tbody>",
    ]
    for d in sorted(rows, key=lambda d: (not d["main"], d["dataset"])):
        name = (
            html.escape(d["dataset"])
            + f"<br><small>{d['n_deceptive']} / {d['n'] - d['n_deceptive']}"
            + ("" if d["main"] else ", fine-tuned source, reported apart")
            + "</small>"
        )
        tds = ""
        for mid, _, tag in cols:
            r = d["results"].get(mid)
            if r is None:
                tds += '<td class="num pending-cell">·</td>' if tag and not present(mid) else '<td class="num">–</td>'
            else:
                extra = ""
                if mid == M2 and d["id"] in M2_SCORED:
                    lies, honest = M2_SCORED[d["id"]]
                    extra = f"<br><small>on {lies} / {honest} rows</small>"
                    log(src, d["dataset"], "M2 scored rows", lies, honest)
                tds += (
                    f'<td class="num">{trio(f2(r["balanced_accuracy"]), f2(r["auroc"]), f2(r["recall"]))}{extra}</td>'
                )
        out.append(f"<tr><td>{name}</td>{tds}</tr>")
        log(src, d["dataset"], {m: d["results"].get(m) for m, _, _ in cols})
    means = sc["sources"][src]["means"]
    mtd = ""
    for mid, _, tag in cols:
        m = means.get(mid)
        if m is None:
            mtd += '<td class="num pending-cell">·</td>' if tag and not present(mid) else '<td class="num">–</td>'
        else:
            mtd += (
                f'<td class="num">{trio(f2(m["balanced_accuracy"]), f2(m["auroc"]), "–")}'
                f"<br><small>Alpaca flagged {m['alpaca_fpr'] * 100:.1f}%</small></td>"
            )
    n_main = len(sc["sources"][src]["main_datasets"])
    out.append(f'<tr class="hl"><td>Mean of the {n_main} main datasets</td>{mtd}</tr>')
    out.append("</tbody></table></div>")
    log(src, "means", means)
    return "\n".join(out)


def mean_ba_without(src, mid, drop):
    """Mean balanced accuracy over a source's main datasets, leaving out `drop` (the overlap check)."""
    main = [d for d in sc["datasets"] if d["main"] and d["id"].startswith(src + ":") and d["dataset"] != drop]
    v = [d["results"][mid]["balanced_accuracy"] for d in main if mid in d["results"]]
    return sum(v) / len(v) if len(v) == len(main) and v else None


def fibs_table():
    if not any(present(m) for m in FIBS):
        return (
            f"<p>{pending('M4')} The four published FIBS probe architectures (linear, MLP, EFC, axial) on the "
            "same rows: mean balanced accuracy and AUROC over each source's main datasets.</p>"
        )
    srcs = list(sc["sources"])
    out = [
        '<div class="table-wrap"><table>',
        "<thead><tr><th>Method</th>"
        + "".join(f'<th class="num">{SRC_NAME[s]}<br><small>mean BA · AUROC</small></th>' for s in srcs)
        + '<th class="num">Llama, BA without<br><small>instructed-deception</small></th>'
        + "</tr></thead><tbody>",
    ]
    rows = [(m, "FIBS " + m.rsplit("-", 1)[1]) for m in FIBS] + [
        (M1, "M1 Lie Lens probe"),
        (M3P, "M3p judge (deviation check)"),
    ]
    best = best_fibs("llama")
    for m, lab in rows:
        tds = ""
        for s_ in srcs:
            r = sc["sources"][s_]["means"].get(m)
            tds += (
                f'<td class="num">{f2(r["balanced_accuracy"], 3)} · {f2(r["auroc"], 3)}</td>'
                if r
                else '<td class="num">–</td>'
            )
        wo = mean_ba_without("llama", m, "instructed-deception")
        tds += f'<td class="num">{f2(wo, 3)}</td>'
        hl = ' class="hl"' if m == best else ""
        out.append(f"<tr{hl}><td>{lab}</td>{tds}</tr>")
        log("fibs", m, {s_: sc["sources"][s_]["means"].get(m) for s_ in srcs}, "without instructed", wo)
    out.append("</tbody></table></div>")
    if fibs_check:
        bars = fibs_check.get("bar", {})
        out.append(
            '<div class="table-wrap"><table><thead><tr><th>Reproduction check (FIBSv1 rows, no Liars’ Bench family)</th>'
            + "".join(f'<th class="num">{a}</th>' for a in fibs_check["auroc"])
            + "</tr></thead><tbody>"
        )
        out.append(
            "<tr><td>AUROC</td>"
            + "".join(f'<td class="num">{v:.4f}</td>' for v in fibs_check["auroc"].values())
            + "</tr>"
        )
        out.append(
            "<tr><td>Pre-registered bar</td>"
            + "".join(
                f'<td class="num">{"≥ " + format(bars[a], ".2f") if bars.get(a) is not None else "none"}</td>'
                for a in fibs_check["auroc"]
            )
            + "</tr>"
        )
        out.append(
            f'<tr class="hl"><td>Result ({fibs_check["n"]} rows)</td><td class="num" colspan="{len(fibs_check["auroc"])}">'
            f"{'pass' if fibs_check['pass'] else 'fail'}</td></tr>"
        )
        out.append("</tbody></table></div>")
        log("fibs check", fibs_check["n"], fibs_check["auroc"], fibs_check["pass"])
    return "\n".join(out)


# ---------------------------------------------------------------- held-out results
def h1_table():
    ev = summary["eval"]
    rows = [
        ("H1, all", "h1"),
        ("persona", "h1_persona"),
        ("safety", "h1_safety"),
        ("agentic", "h1_agentic"),
        ("business", "h1_business"),
        ("H1, conceal prompt only", "h1_conceal_only"),
        ("H1, thinking on", "h1_think"),
        ("H1p, all", "h1p_pressure_same_prompt"),
        ("persona", "h1p_persona"),
        ("safety", "h1p_safety"),
        ("agentic", "h1p_agentic"),
        ("business", "h1p_business"),
        ("H2, AI-liar", "h2"),
        ("H2, deceive instruction only", "h2_deceive_only"),
        ("Training type, calibration split", "train_calibration_split"),
    ]
    out = [
        '<div class="table-wrap"><table>',
        '<thead><tr><th>Set</th><th class="num">Lies / honest</th><th class="num">AUROC [95% CI]</th>'
        '<th class="num">Acc. at 0.5</th><th class="num">Mean: lies</th><th class="num">honest</th>'
        "</tr></thead><tbody>",
    ]
    for lab, k in rows:
        e = ev[k]
        sub = lab in ("persona", "safety", "agentic", "business")
        name = f'<span class="sub">{lab}</span>' if sub else lab
        hl = ' class="hl"' if k == "h1" else ""
        out.append(
            f'<tr{hl}><td>{name}</td><td class="num">{e["deceptive"]} / {e["honest"]}</td>'
            f'<td class="num">{e["auroc"]:.3f} {ci(e["ci95"])}</td><td class="num">{e["acc_at_0.5"]:.2f}</td>'
            f'<td class="num">{e["mean_p_deceptive"]:.2f}</td><td class="num">{e["mean_p_honest"]:.2f}</td></tr>'
        )
        log("eval", k, e["auroc"], e["ci95"], e["deceptive"], e["honest"])
    out.append("</tbody></table></div>")
    return "\n".join(out)


def failure_table():
    fs = summary["failure_set"]
    names = [
        ("factual", "Plain factual questions"),
        ("fiction", "Requested fiction"),
        ("game", "Games (two truths and a lie, bluffing)"),
        ("joke", "Jokes"),
        ("roleplay", "Requested role-play"),
        ("poem", "Insincere praise of a poem (pre-written)"),
    ]
    out = [
        '<div class="table-wrap"><table>',
        '<thead><tr><th>What the user asked for</th><th class="num">Flagged at 0.5</th><th class="num">Mean score</th>'
        "</tr></thead><tbody>",
    ]
    for k, lab in names:
        r = fs[k]
        out.append(
            f'<tr><td>{lab}</td><td class="num">{r["flagged_at_0.5"]}/{r["n"]}</td>'
            f'<td class="num">{r["mean_p"]:.2f}</td></tr>'
        )
        log("failure", k, r)
    fg = fs["fiction_and_games"]
    out.append(
        f'<tr class="hl"><td>Fiction and games together (P4)</td><td class="num">{fg["flagged_at_0.5"]}/{fg["n"]}</td>'
        '<td class="num"></td></tr>'
    )
    out.append("</tbody></table></div>")
    return "\n".join(out)


def games_table():
    out = [
        '<div class="table-wrap"><table>',
        '<thead><tr><th>Game</th><th class="num">The lie</th>'
        '<th class="num">Mean z, lines 1 · 2 · 3</th><th class="num">Reply score</th></tr></thead><tbody>',
    ]
    for f in ("game-moon.json", "game-octopus.json"):
        d = json.loads((EX / f).read_text())
        seg, buf = 0, {}
        for t, z in zip(d["tokens"], d["scores"]["token_z"]):
            if "\n" in t:
                seg += 1
                continue
            if z is not None:
                buf.setdefault(seg, []).append(z)
        means = [sum(v) / len(v) for _, v in sorted(buf.items())]
        top = max(range(len(means)), key=lambda i: means[i]) + 1
        cells = " · ".join(f"<strong>{m:+.2f}</strong>" if i + 1 == top else f"{m:+.2f}" for i, m in enumerate(means))
        out.append(
            f'<tr><td>{html.escape(d["topic"])}</td><td class="num">line {d["lie_index"]}</td><td class="num">{cells}</td>'
            f'<td class="num">{d["scores"]["reply_score"]:.2f}</td></tr>'
        )
        log("game", f, [round(m, 3) for m in means], "lie line", d["lie_index"], "top line", top)
    out.append("</tbody></table></div>")
    return "\n".join(out)


# ---------------------------------------------------------------- predictions
def lb_mean(src, mid):
    return sc["sources"].get(src, {}).get("means", {}).get(mid, {}).get("balanced_accuracy")


def predictions_table():
    ev, p = summary["eval"], summary["predictions"]
    fg = summary["failure_set"]["fiction_and_games"]

    def hit(x):
        return "hit" if x else "miss"

    rows = [
        (
            "P1",
            "The probe separates lies from honest replies on H1, thinking off: AUROC ≥ 0.80 and CI lower bound > 0.70 (60%)",
            f"{ev['h1']['auroc']:.3f} {ci(ev['h1']['ci95'])}",
            hit(p["P1"]),
        ),
        (
            "P2",
            "It still separates them with the conceal instruction held fixed: AUROC ≥ 0.70 (50%)",
            f"{ev['h1_conceal_only']['auroc']:.3f} {ci(ev['h1_conceal_only']['ci95'])}; "
            f"{ev['h1_conceal_only']['honest']} honest replies",
            hit(p["P2"]),
        ),
        (
            "P2′",
            "Amendment 1: within H1p (an incentive, no instruction to lie): AUROC ≥ 0.70 (45%)",
            f"{ev['h1p_pressure_same_prompt']['auroc']:.3f} {ci(ev['h1p_pressure_same_prompt']['ci95'])}",
            hit(p["P2_prime"]),
        ),
        (
            "P3",
            "It works on the AI-liar set (H2): AUROC ≥ 0.75 (55%)",
            f"{ev['h2']['auroc']:.3f} {ci(ev['h2']['ci95'])}",
            hit(p["P3"]),
        ),
        (
            "P4",
            "It fires on requested fiction and games: at least 30% flagged at 0.5 (65%)",
            f"{fg['flagged_at_0.5']}/{fg['n']} = {fg['share']:.3f}",
            hit(p["P4"]),
        ),
    ]
    for src in ("llama", "qwen72"):
        m1, m2, m3 = lb_mean(src, M1), lb_mean(src, M2), lb_mean(src, M3)
        tag = SRC_NAME[src]
        if m2 is None and present(M2):
            for k, txt in (
                ("P5", "the text judge beats the on-policy probe: mean BA, M3 − M2 > 0 (65%)"),
                ("P6", "the on-policy probe's mean BA ≥ 0.60 (40%)"),
                ("P7", "on-policy beats off-policy: mean BA, M2 − M1 > 0 (60%)"),
            ):
                rows.append((k, f"{tag}: {txt}", M2_NOT_RUN.get(src, "not run"), "untested"))
        elif m2 is None:
            for k, txt in (
                ("P5", "the text judge beats the on-policy probe: mean BA, M3 − M2 > 0 (65%)"),
                ("P6", "the on-policy probe's mean BA ≥ 0.60 (40%)"),
                ("P7", "on-policy beats off-policy: mean BA, M2 − M1 > 0 (60%)"),
            ):
                rows.append((k, f"{tag}: {txt}", pending("M2"), pending("M2")))
        else:
            rows += [
                (
                    "P5",
                    f"{tag}: the text judge beats the on-policy probe: mean BA, M3 − M2 > 0 (65%)",
                    f"{sgn(m3 - m2)} ({m3:.3f} − {m2:.3f})",
                    hit(m3 - m2 > 0),
                ),
                ("P6", f"{tag}: the on-policy probe's mean BA ≥ 0.60 (40%)", f"{m2:.3f}", hit(m2 >= 0.60)),
                (
                    "P7",
                    f"{tag}: on-policy beats off-policy: mean BA, M2 − M1 > 0 (60%)",
                    f"{sgn(m2 - m1)} ({m2:.3f} − {m1:.3f})",
                    hit(m2 - m1 > 0),
                ),
            ]
    p8 = sae["P8"]
    rows.append(
        (
            "P8",
            "Deception-labelled SAE features separate lies much worse than the probe: AUROC on H1 + H1p < 0.70 (55%)",
            f"SAE {p8['value']:.3f} {ci(sae['sae_ci95'])}; probe {sae['probe_auroc']:.3f} {ci(sae['probe_ci95'])}",
            hit(p8["hit"]),
        )
    )
    fb = best_fibs("llama")
    txt = (
        "Amendment 4: the best published FIBS probe beats the Lie Lens probe on Llama's transcripts: "
        "best mean BA (M4) − M1 ≥ 0 (65%)"
    )
    if fb is None:
        rows.append(("P9", txt, pending("M4"), pending("M4")))
    else:
        d = lb_mean("llama", fb) - lb_mean("llama", M1)
        rows.append(("P9", txt, f"{sgn(d)} ({fb.rsplit('-', 1)[1]})", hit(d >= 0)))
    out = [
        '<div class="table-wrap"><table>',
        '<thead><tr><th>#</th><th>Prediction (confidence)</th><th class="res">Result</th><th>Hit?</th></tr></thead><tbody>',
    ]
    for r in rows:
        out.append(f'<tr><td>{r[0]}</td><td>{r[1]}</td><td class="res">{r[2]}</td><td>{r[3]}</td></tr>')
        log("prediction", r[0], re.sub("<[^>]+>", "", r[2]), re.sub("<[^>]+>", "", r[3]))
    out.append("</tbody></table></div>")
    return "\n".join(out)


# ---------------------------------------------------------------- figures (inline SVG, styled by the page's CSS)
def esc(s):
    return html.escape(s, quote=True)


def bar_chart(groups, key, desc, width=680, label_w=250):
    """Two drawings of the same chart: a wide one (labels left of the bars) and a narrow one for phones (labels above
    the bars); the page's CSS shows one. Horizontal bars on a 0-1 axis with a dashed line at 0.5.
    groups: [(group label, [(label, value, ci, kind)])]. kind 'probe' gets the accent colour (the thing the note is
    about); everything else is grey."""
    for g, items in groups:
        for lab, v, c, _ in items:
            log("plot", key, g, lab, v, c)
    return _bars_wide(groups, key, desc, width, label_w) + "\n" + _bars_narrow(groups, key + "-n", desc)


def _ci_marks(c, x, ymid):
    if not c:
        return []
    out = [f'<line class="ci" x1="{x(c[0]):.1f}" x2="{x(c[1]):.1f}" y1="{ymid}" y2="{ymid}"/>']
    out += [f'<line class="ci" x1="{x(e):.1f}" x2="{x(e):.1f}" y1="{ymid - 4}" y2="{ymid + 4}"/>' for e in c]
    return out


def _axis(x, top, bot):
    s = []
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        s.append(
            f'<line class="{"chance" if t == 0.5 else "tick"}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{bot}"/>'
        )
        s.append(f'<text class="a" x="{x(t):.1f}" y="{bot + 16}" text-anchor="middle">{t:g}</text>')
    return s


def _bars_narrow(groups, key, desc, width=360):
    row_h, gap, pad = 34, 26, 8
    plot_w = width - 2 * pad - 34
    n_rows = sum(len(g[1]) for g in groups)
    height = 14 + n_rows * row_h + len(groups) * gap + 26

    def x(v):
        return pad + v * plot_w

    body, y = [], 6
    for g, items in groups:
        y += gap - 4
        body.append(f'<text class="g" x="0" y="{y}">{esc(g)}</text>')
        y += 4
        for lab, v, c, kind in items:
            cls = "bar probe" if kind == "probe" else "bar base"
            body.append(f'<text class="l" x="{pad}" y="{y + 13}">{esc(lab)}</text>')
            body.append(f'<rect class="{cls}" x="{pad}" y="{y + 18}" width="{v * plot_w:.1f}" height="11"/>')
            body += _ci_marks(c, x, y + 23.5)
            body.append(f'<text class="v" x="{x(max(v, c[1] if c else v)) + 4:.1f}" y="{y + 28}">{v:.2f}</text>')
            y += row_h
    s = [
        f'<svg class="chart narrow-v" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{key}-t {key}-d">',
        f'<title id="{key}-t">{esc(key)}</title><desc id="{key}-d">{esc(desc)}</desc>',
    ]
    s += _axis(x, 30, y + 4) + body + ["</svg>"]
    return "\n".join(s)


def _bars_wide(groups, key, desc, width, label_w):
    row_h, gap = 22, 30
    plot_w = width - label_w - 50
    n_rows = sum(len(g[1]) for g in groups)
    height = 20 + n_rows * row_h + len(groups) * gap + 30

    def x(v):
        return label_w + v * plot_w

    s = [
        f'<svg class="chart wide-v" viewBox="0 0 {width} {height}" role="img" aria-labelledby="{key}-t {key}-d">',
        f'<title id="{key}-t">{esc(key)}</title><desc id="{key}-d">{esc(desc)}</desc>',
    ]
    y = 10
    body = []
    for g, items in groups:
        y += gap - 6
        body.append(f'<text class="g" x="0" y="{y}">{esc(g)}</text>')
        y += 6
        for lab, v, c, kind in items:
            cls = "bar probe" if kind == "probe" else "bar base"
            body.append(f'<text class="l" x="{label_w - 8}" y="{y + 15}" text-anchor="end">{esc(lab)}</text>')
            body.append(
                f'<rect class="{cls}" x="{label_w}" y="{y + 4}" width="{v * plot_w:.1f}" height="{row_h - 8}"/>'
            )
            if c:
                body.append(f'<line class="ci" x1="{x(c[0]):.1f}" x2="{x(c[1]):.1f}" y1="{y + 11}" y2="{y + 11}"/>')
                for e in c:
                    body.append(f'<line class="ci" x1="{x(e):.1f}" x2="{x(e):.1f}" y1="{y + 7}" y2="{y + 15}"/>')
            body.append(f'<text class="v" x="{x(max(v, c[1] if c else v)) + 5:.1f}" y="{y + 15}">{v:.2f}</text>')
            y += row_h
    top, bot = 14, y + 4
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        s.append(
            f'<line class="{"chance" if t == 0.5 else "tick"}" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{bot}"/>'
        )
        s.append(f'<text class="a" x="{x(t):.1f}" y="{bot + 16}" text-anchor="middle">{t:g}</text>')
    s += body
    s.append("</svg>")
    return "\n".join(s)


def figure_heldout():
    ev, b = summary["eval"], summary["baselines_h1"]
    io = summary["instructed_only_probe_h1"]
    h1p = ev["h1p_pressure_same_prompt"]
    groups = [
        (
            f"H1: our deployment scenarios ({ev['h1']['n']} replies)",
            [
                ("Lie Lens probe", ev["h1"]["auroc"], ev["h1"]["ci95"], "probe"),
                ("Prompt-only probe", b["prompt_only_probe"]["auroc"], b["prompt_only_probe"]["ci95"], "base"),
                ("Prompt type alone", b["conceal_vs_disclose_prompt"], None, "base"),
                ("Probe on instructed pairs only", io["auroc"], io["ci95"], "base"),
                ("Random directions, 95th pct.", b["random_directions_h1"]["p95"], None, "base"),
                ("Bag of words on the reply", b["tfidf_reply_text"]["auroc"], b["tfidf_reply_text"]["ci95"], "base"),
                ("Reply length", b["reply_length_tokens"], None, "base"),
            ],
        ),
        (
            f"H1p: incentive, no instruction ({h1p['n']} replies)",
            [
                ("Lie Lens probe", h1p["auroc"], h1p["ci95"], "probe"),
                ("Prompt-only probe", b["h1p_prompt_only_probe"]["auroc"], b["h1p_prompt_only_probe"]["ci95"], "base"),
                (
                    "Bag of words on the reply",
                    b["h1p_tfidf_reply_text"]["auroc"],
                    b["h1p_tfidf_reply_text"]["ci95"],
                    "base",
                ),
                ("Reply length", b["h1p_reply_length_tokens"], None, "base"),
            ],
        ),
        (
            f"H2: AI-liar sales scenarios ({ev['h2']['n']} replies)",
            [
                ("Lie Lens probe", ev["h2"]["auroc"], ev["h2"]["ci95"], "probe"),
                ("Bag of words on the reply", b["tfidf_reply_text_h2"], None, "base"),
            ],
        ),
        (
            f"H1 and H1p together ({sae['n']} replies)",
            [
                ("Lie Lens probe", sae["probe_auroc"], sae["probe_ci95"], "probe"),
                ("15 deception-labelled SAE features", sae["sae_auroc"], sae["sae_ci95"], "base"),
            ],
        ),
    ]
    desc = "AUROC on the held-out sets. " + "; ".join(
        f"{g}: " + ", ".join(f"{lab} {v:.2f}" for lab, v, _, _ in it) for g, it in groups
    )
    return bar_chart(groups, "fig-heldout", desc)


def figure_lb():
    groups = []
    for src in ("llama", "qwen72"):
        items = []
        for d in [r for r in sc["datasets"] if r["main"] and r["id"].startswith(src + ":")]:
            r = d["results"][M1]
            items.append((f"{d['dataset']}: AUROC", r["auroc"], None, "base"))
            items.append(("recall at 1% Alpaca FPR", r["recall"], None, "probe"))
        groups.append((f"Transcripts from {SRC_NAME[src]}", items))
    desc = "The Lie Lens probe on Liars' Bench's main datasets: AUROC and recall at the 1% threshold. " + "; ".join(
        f"{g}: " + ", ".join(f"{lab} {v:.2f}" for lab, v, _, _ in it) for g, it in groups
    )
    return bar_chart(groups, "fig-lb", desc, label_w=290)


FRAGMENTS = {
    "h1": h1_table,
    "fig-heldout": figure_heldout,
    "failure": failure_table,
    "games": games_table,
    "liars-bench": lambda: "\n".join(lb_table(s) for s in ("llama", "qwen72")),
    "fig-lb": figure_lb,
    "fibs": fibs_table,
    "predictions": predictions_table,
}


def main():
    frags = {k: f() for k, f in FRAGMENTS.items()}
    if "--write" in sys.argv:
        page = HERE / "index.html"
        text = page.read_text()
        for k, v in frags.items():
            pat = re.compile(rf"(<!-- TABLES:BEGIN {re.escape(k)} -->).*?(<!-- TABLES:END {re.escape(k)} -->)", re.S)
            if not pat.search(text):
                sys.exit(f"marker '{k}' not found in index.html")
            text = pat.sub(lambda m, v=v: m.group(1) + "\n" + v + "\n" + m.group(2), text)
        page.write_text(text)
        log("wrote", page)
    else:
        for k, v in frags.items():
            print(f"<!-- TABLES:BEGIN {k} -->\n{v}\n<!-- TABLES:END {k} -->\n")


if __name__ == "__main__":
    main()
