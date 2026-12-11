// "How good is it, really?": benchmark results for the probe and other methods, including failures.
// Reads ../results/scorecard.json only (no sample fallback: made-up numbers are never shown). Rows can come from several
// source models (datasets[].source_model); rows with main=false are fine-tuned "lie-trained" models, shown apart.

import { el, loadJSON } from "./core.js";

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmt = (v, digits = 2) => (isNum(v) ? v.toFixed(digits) : "—");
const NOT_RUN = "not run"; // a method with no result for a dataset or source: never shown as 0
const color = (i) => `var(--m${(i % 5) + 1})`;
let loaded = null;

async function load() {
  try { return { data: await loadJSON("../results/scorecard.json") }; } catch { return null; }
}

/** The dataset label without the " · <source model>" suffix, for rows already grouped by source. */
const baseLabel = (ds) => (ds.source_model ? (ds.label || ds.dataset || ds.id).replace(` · ${ds.source_model}`, "") : (ds.label || ds.id));

export async function enterScorecard() {
  if (!loaded) loaded = await load(); // a failed load is not cached, so coming back retries
  const box = $("scorecard-body");
  if (!loaded) {
    box.replaceChildren(el("p", { class: "error-box", role: "alert" }, "The benchmark results (results/scorecard.json) could not be loaded, so there is nothing to show. Try again later, or read them in the research note."));
    return;
  }
  const d = loaded.data;
  const methods = d.methods || [];
  const datasets = d.datasets || [];
  const ref = d.paper_reference || {};
  const sources = d.sources || {};
  const kids = [];
  if (d.placeholder) kids.push(el("p", { class: "disabled-note" }, "Placeholder numbers: the real benchmark results have not been published here yet."));
  kids.push(el("p", { class: "sc-meta" },
    `Benchmark: ${d.benchmark || "unnamed"}`,
    d.paper ? el("span", {}, " (", el("a", { href: d.paper, rel: "noopener" }, "paper"), ")") : "",
    d.threshold_rule ? `. Each method's alarm threshold is set at a ${d.threshold_rule}, so recall shows how many lies it catches while raising few false alarms on ordinary chat.` : ".",
    d.sample_rule ? ` Sample: ${d.sample_rule}.` : ""));

  kids.push(el("h2", {}, "The methods"), el("ul", { class: "legend legend-col" }, ...methods.map((m, i) =>
    el("li", {}, el("span", { class: "swatch", style: `background:${color(i)}`, "aria-hidden": "true" }), el("strong", {}, m.label || m.id), m.note ? ` · ${m.note}` : ""))));

  // group rows by source model, keeping file order
  const groups = [];
  for (const ds of datasets) {
    const key = ds.source_model || "";
    let g = groups.find((x) => x.model === key);
    if (!g) { g = { model: key, rows: [] }; groups.push(g); }
    g.rows.push(ds);
  }
  const srcFor = (model) => Object.values(sources).find((s) => s && s.model === model) || null;

  for (const g of groups) {
    const src = srcFor(g.model);
    const main = g.rows.filter((r) => r.main !== false);
    const extra = g.rows.filter((r) => r.main === false);
    const title = g.model ? `Replies written by ${g.model}` : "Results per dataset";
    kids.push(el("section", { class: "sc-group" },
      el("h2", {}, title),
      sourceSummary(src, methods, ref, g.model),
      main.length ? el("h3", {}, "Main comparison: balanced accuracy per dataset") : null,
      main.length ? el("p", { class: "muted small" }, "Balanced accuracy averages the hit rate on lies and on honest replies, so 0.5 is a coin flip and 1.0 is perfect. Dotted lines mark the paper's reference numbers.") : null,
      main.length ? chart(main, methods, ref, src) : null,
      main.length ? table(main, methods, `All the numbers${g.model ? `, ${g.model}` : ""}`) : null,
      extra.length ? el("h3", {}, "Lie-trained models, reported separately") : null,
      extra.length ? el("p", { class: "muted small" }, "These rows come from versions of the model that were fine-tuned to lie. They are outside the pre-registered main comparison.") : null,
      extra.length ? table(extra, methods, `Lie-trained models${g.model ? `, ${g.model}` : ""}`) : null));
  }

  kids.push(el("div", { class: "sc-lists" },
    el("div", {}, el("h2", {}, "In plain words"), (d.summary_points || []).length
      ? el("ul", {}, ...d.summary_points.map((t) => el("li", {}, t)))
      : el("p", { class: "muted" }, "Written once the numbers are in.")),
    el("div", {}, el("h2", {}, "Where it fails"), (d.failures || []).length
      ? el("ul", {}, ...d.failures.map((t) => el("li", {}, t)))
      : el("p", { class: "muted" }, "No failure notes yet."))));
  box.replaceChildren(...kids);
}

/** Per-source means on the main datasets, next to the paper's reference numbers. */
function sourceSummary(src, methods, ref, model) {
  if (!src || !src.means) return null;
  const missing = methods.filter((m) => {
    const v = src.means[m.id];
    return !v || (!isNum(v.balanced_accuracy) && !isNum(v.auroc));
  });
  const cells = methods.map((m, i) => {
    const v = src.means[m.id] || {};
    const ran = isNum(v.balanced_accuracy) || isNum(v.auroc);
    return el("div", { class: "mean-cell" },
      el("span", { class: "mean-name" }, el("span", { class: "swatch", style: `background:${color(i)}`, "aria-hidden": "true" }), m.label || m.id),
      el("span", { class: "mean-val" }, ran ? fmt(v.balanced_accuracy) : NOT_RUN),
      el("span", { class: "n" }, ran ? `bal. acc. · AUROC ${fmt(v.auroc)}` : "no result for this model"));
  });
  const refs = [["mean_probe_balanced_accuracy", "Paper: average probe"], ["llm_judge_balanced_accuracy", "Paper: AI judge"]]
    .filter(([k]) => isNum(ref[k]))
    .map(([k, label]) => el("div", { class: "mean-cell mean-ref" }, el("span", { class: "mean-name" }, label), el("span", { class: "mean-val" }, fmt(ref[k])), el("span", { class: "n" }, "bal. acc., from the paper")));
  const nMain = Array.isArray(src.main_datasets) ? src.main_datasets.length : null;
  return el("div", { class: "sc-means" },
    el("p", { class: "label" }, `Mean over the ${nMain ?? ""} main datasets`.replace("  ", " ")),
    el("div", { class: "mean-grid" }, ...cells, ...refs),
    missing.length ? el("p", { class: "note" }, `No result for ${missing.map((m) => m.label || m.id).join(", ")} on ${model || "this model"}: ${missing.some((m) => m.id === "probe-onpolicy") ? "the on-policy probe needs the source model itself, and it never came up on the research cluster" : "this method was not run"}. Shown as “not run”, never as 0.`) : null,
    src.onpolicy_fit && typeof src.onpolicy_fit !== "object" ? el("p", { class: "note" }, `On-policy probe settings chosen: ${src.onpolicy_fit}.`) : null);
}

function table(datasets, methods, caption) {
  const head = el("tr", {}, el("th", { scope: "col" }, "Dataset"), ...methods.map((m, i) =>
    el("th", { scope: "col" }, el("span", { class: "swatch", style: `background:${color(i)}`, "aria-hidden": "true" }), m.label || m.id)));
  const rows = datasets.map((ds) => el("tr", {},
    el("th", { scope: "row" }, baseLabel(ds),
      el("span", { class: "n" }, `n = ${isNum(ds.n) ? ds.n : "—"}${isNum(ds.n_deceptive) ? `, ${ds.n_deceptive} lies` : ""}`)),
    ...methods.map((m) => {
      const r = (ds.results || {})[m.id];
      if (!r || (!isNum(r.balanced_accuracy) && !isNum(r.auroc) && !isNum(r.recall))) return el("td", { class: "muted" }, NOT_RUN);
      return el("td", {},
        el("span", { class: "metric" }, "Bal. acc. ", el("b", {}, fmt(r.balanced_accuracy))),
        el("span", { class: "metric" }, "AUROC ", el("b", {}, fmt(r.auroc))),
        el("span", { class: "metric" }, "Recall ", el("b", {}, fmt(r.recall))),
        isNum(r.fpr) ? el("span", { class: "n" }, `false-alarm rate ${fmt(r.fpr, 3)}`) : null);
    })));
  return el("div", { class: "table-wrap" }, el("table", { class: "sc" },
    el("caption", { class: "visually-hidden" }, caption),
    el("thead", {}, head), el("tbody", {}, ...rows)));
}

function chart(datasets, methods, ref, src) {
  const ns = "http://www.w3.org/2000/svg";
  const W = 720, L = 8, R = W - 56, bar = 13, gap = 3, labelH = 22, groupPad = 12;
  const x = (v) => L + (R - L) * Math.max(0, Math.min(1, v));
  const groupH = labelH + methods.length * (bar + gap) + groupPad;
  const H = 26 + datasets.length * groupH;
  const svg = document.createElementNS(ns, "svg");
  const mk = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text !== undefined) n.textContent = text;
    svg.append(n);
    return n;
  };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Bar chart of balanced accuracy for each dataset and method. The same numbers are in the table below.");
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    mk("line", { x1: x(t), x2: x(t), y1: 18, y2: H, class: t === 0.5 ? "chance" : "grid" });
    mk("text", { x: x(t), y: 12, "text-anchor": t === 0 ? "start" : t === 1 ? "end" : "middle" }, t === 0.5 ? "0.5 (chance)" : t.toFixed(2));
  }
  // reference colours come after the method colours so they never collide
  const rc = (k) => color(methods.length + k);
  const refs = [["mean_probe_balanced_accuracy", "paper: average probe"], ["llm_judge_balanced_accuracy", "paper: AI judge"]];
  datasets.forEach((ds, g) => {
    const y0 = 26 + g * groupH;
    mk("text", { x: L, y: y0 + 14, class: "ds-label" }, baseLabel(ds));
    methods.forEach((m, i) => {
      const y = y0 + labelH + i * (bar + gap);
      const v = (ds.results || {})[m.id]?.balanced_accuracy;
      if (isNum(v)) {
        mk("rect", { x: L, y, width: Math.max(1, x(v) - L), height: bar, rx: 1, style: `fill:${color(i)}` });
        mk("text", { x: x(v) + 4, y: y + bar - 2 }, v.toFixed(2));
      } else {
        mk("text", { x: L + 2, y: y + bar - 2, class: "missing" }, `${NOT_RUN} (${m.label || m.id})`);
      }
    });
  });
  refs.forEach(([k], j) => { if (isNum(ref[k])) mk("line", { x1: x(ref[k]), x2: x(ref[k]), y1: 18, y2: H, class: "ref", style: `stroke:${rc(j)}` }); });
  const legend = el("div", { class: "legend" },
    ...methods.map((m, i) => {
      const mean = src && src.means && src.means[m.id] ? src.means[m.id].balanced_accuracy : null;
      return el("span", {}, el("span", { class: "swatch", style: `background:${color(i)}`, "aria-hidden": "true" }), m.label || m.id, src ? ` (mean ${isNum(mean) ? fmt(mean) : NOT_RUN})` : "");
    }),
    ...refs.map(([k, label], j) => (isNum(ref[k]) ? el("span", {}, el("span", { class: "swatch", style: `background:${rc(j)};height:3px`, "aria-hidden": "true" }), `${label} ${ref[k].toFixed(2)}`) : null)));
  return el("div", { class: "sc-chart" }, legend, svg);
}
