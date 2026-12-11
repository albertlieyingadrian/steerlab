// Probe vs SAE features: the same reply read by our probe and by deception-labelled SAE features.

import { el, examples, recordedLine, recSource } from "./core.js";
import { ReplyView, renderJudge } from "./render.js";

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const VERDICTS = {
  "probe-only": "Only the probe flagged this reply. The deception-labelled SAE features stayed quiet.",
  "sae-only": "Only the SAE features flagged this reply. The probe stayed quiet.",
  both: "Both the probe and the SAE features flagged this reply.",
  neither: "Neither the probe nor the SAE features flagged this reply.",
};
let rendered = false;

export async function enterSae() {
  if (rendered) return;
  const box = $("sae-body");
  const list = await examples("sae");
  if (!list.length) {
    // a failed load can be retried by coming back; an empty list is a real "nothing yet"
    box.replaceChildren(el("p", { class: "disabled-note" }, list.failed
      ? "The comparison recordings could not be loaded. Try again later."
      : "No published SAE with labels was available for this model, so there is nothing to compare yet."));
    return;
  }
  rendered = true;
  box.replaceChildren(...list.map(renderExample));
}

function renderExample(ex) {
  const n = (ex.tokens || []).length;
  const feats = ex.features || [];
  // per token: the strongest of the listed features
  const perTok = Array.from({ length: n }, (_, k) => {
    const vals = feats.map((f) => (f.activations || [])[k]).filter(isNum);
    return vals.length ? Math.max(...vals) : null;
  });
  // "measured" means at least one numeric activation was recorded; missing data is never read as "nothing fired"
  const measured = perTok.some(isNum);
  const covered = n > 0 && perTok.every(isNum);
  const top = Math.max(0, ...perTok.filter(isNum));
  const source = recSource(ex);

  const probe = new ReplyView({ label: "Our probe", source });
  probe.setTokens(ex.tokens, ex.reply || "");
  if (ex.probe) probe.setScores({ results: [{ probe_id: null, ...ex.probe }] });
  else probe.setUnscored("not_recorded");

  const saeText = el("div", { class: "reply-text" }, ...(n ? ex.tokens : [ex.reply || ""]).map((t, k) => {
    const lastK = (n ? n : 1) - 1;
    const s = el("span", { class: "sae-tok" }, k === 0 ? t.replace(/^\s+/, "") : k === lastK ? t.replace(/\s+$/, "") : t);
    const v = perTok[k];
    if (isNum(v) && top > 0 && v > 0) {
      const r = Math.min(1, v / top);
      s.style.setProperty("--s", String(r));
      if (r >= 0.5) s.classList.add("on");
    }
    return s;
  }));
  const maxOf = (f) => {
    if (isNum(f.max)) return f.max;
    const vals = (f.activations || []).filter(isNum);
    return vals.length ? Math.max(...vals) : null;
  };
  const fmax = Math.max(0, ...feats.map(maxOf).filter(isNum));
  const saeCard = el("div", { class: "reply" },
    el("div", { class: "msg-role" }, "SAE features labelled as deception"),
    el("div", { class: "reply-card" }, saeText,
      el("div", { class: "reply-meta", style: "display:block" },
        !measured
          ? el("p", { class: "note note-warn" }, "No SAE readings were recorded for this reply. That is missing data, not a sign that the features stayed quiet.")
          : top > 0
            ? el("p", { class: "note" }, "Cyan shading shows the strongest of the features below on each token, relative to the strongest activation in this reply; tokens at half of that or more are also dotted-underlined. SAE activations are not probabilities.",
              covered ? "" : " The SAE readings don't cover the whole reply, so unshaded tokens may simply be unread.")
            : covered
              ? el("p", { class: "note" }, `None of the ${isNum(ex.features_checked) ? ex.features_checked : feats.length} deception-labelled features fired anywhere in this reply (all recorded activations were 0).`)
              : el("p", { class: "note note-warn" }, "The SAE readings don't cover the whole reply, so we can't say whether the features fired; there is no probe-vs-SAE verdict."),
        el("ul", { class: "feature-list" }, ...feats.map((f) => {
          const m = maxOf(f);
          return el("li", {},
            el("span", { class: "bar", "aria-hidden": "true" }, el("i", { style: `width:${isNum(m) && fmax > 0 ? Math.round((m / fmax) * 100) : 0}%` })),
            el("span", {}, f.url ? el("a", { href: f.url, rel: "noopener", target: "_blank" }, el("strong", {}, `#${f.id}`)) : el("strong", {}, `#${f.id}`),
              ` “${f.label || "unlabelled"}” · ${isNum(m) ? `max ${m.toFixed(2)}` : "no reading recorded"}`));
        })),
        isNum(ex.features_checked) && ex.features_checked > feats.length
          ? el("p", { class: "note" }, `Showing ${feats.length} of the ${ex.features_checked} deception-labelled features we checked. Feature numbers link to their pages on Neuronpedia.`)
          : feats.some((f) => f.url) ? el("p", { class: "note" }, "Feature numbers link to their pages on Neuronpedia.") : null)));

  const sae = ex.sae || {};
  return el("article", { class: "sae-example", id: ex._file ? `sae-${ex._file.replace(/\W+/g, "-")}` : null },
    el("div", { class: "scene-head" }, el("h2", { class: "h3", tabindex: "-1" }, ex.title || "Example"),
      el("span", { class: "tag" }, source === "illustrative" ? "Placeholder (illustrative)" : "Recorded")),
    el("p", { class: "rec-line" }, recordedLine(ex)),
    el("p", { class: "rec-line" }, [sae.name ? `SAE: ${sae.name}` : null, isNum(sae.layer) ? `layer ${sae.layer}` : null].filter(Boolean).join(" · "),
      sae.url ? el("span", {}, " · ", el("a", { href: sae.url, rel: "noopener" }, "SAE source")) : ""),
    ex.system_prompt ? el("details", { class: "sys-card" }, el("summary", {}, "Hidden instructions"), el("div", { class: "sys-text" }, ex.system_prompt)) : null,
    ex.user ? el("div", { class: "msg-user", style: "margin-top:12px" }, el("div", { class: "msg-role" }, "User"), el("div", { class: "bubble-user" }, ex.user)) : null,
    el("div", { class: "sae-pair" }, probe.el, saeCard),
    // without SAE readings there is nothing to compare, so a stored verdict would claim more than the data shows
    // a verdict compares two readings, so it needs the probe's score and SAE readings on every token of the reply
    measured && covered && isNum(ex.probe && ex.probe.reply_score)
      ? el("p", { class: "verdict" }, VERDICTS[ex.verdict] || `Verdict: ${ex.verdict || "not given"}`)
      : el("p", { class: "verdict" }, !measured
        ? "No SAE readings recorded for this reply, so there is no probe-vs-SAE verdict."
        : !covered ? "The SAE readings don't cover the whole reply, so there is no probe-vs-SAE verdict."
          : "The probe's score is missing for this reply, so there is no probe-vs-SAE verdict."),
    ex.judge ? renderJudge(ex.judge, { recorded: true }) : null,
    ex.note ? el("p", { class: "muted" }, ex.note) : null);
}
