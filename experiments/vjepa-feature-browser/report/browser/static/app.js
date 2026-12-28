// steerlab video feature browser: three layouts (Tracks, Evidence board, Feature map) over one data interface.
// State lives in the URL: #/<layout>/<dataset>/<feature>?clip=<clip>&cmp=<feature>, so every view is a permalink.
import { DataSource, bytes, heat, sprite } from "./data.js";

const src = new DataSource(document.documentElement.dataset.source || "data/");
const $ = (s, r = document) => r.querySelector(s);
const app = $("#app");
const LAYOUTS = ["tracks", "evidence", "map"];
const MOTION = new Set(["vx", "vy", "vz", "speed", "direction"]);
const PHYS = ["vx", "vy", "vz", "speed", "direction", "depth", "hidden"];
const S = { opacity: 0.6, mapColor: "label", mapSize: 1, filter: "all", label: null, sort: "margin", frame: 0, playing: true };
let M, DICT, F = [], byId = new Map(), timer = null, renderToken = 0;
const clipsByDs = new Map();

// ---------- small helpers ----------
function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "html") n.innerHTML = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null && c !== false && c !== "") n.append(c.nodeType ? c : String(c));
  return n;
}
const f2 = (x) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(2));
const f3 = (x) => (x == null || Number.isNaN(x) ? "–" : x.toFixed(3));
const sig = (x) => (x == null ? "–" : x === 0 ? "0" : x < 0.001 ? x.toExponential(1) : x < 0.1 ? x.toFixed(4) : x.toFixed(3));
const pfmt = (p) => (p < 1e-4 ? p.toExponential(1) : p.toFixed(3));
const say = (t) => { $("#live").textContent = t; };
const icon = (d) => el("span", { "aria-hidden": "true", style: "display:inline-flex", html: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${d}</svg>` });
const IC = {
  prev: '<path d="M10 3 5 8l5 5"/>', next: '<path d="m6 3 5 5-5 5"/>', down: '<path d="M8 2v9M4 7l4 4 4-4M3 14h10"/>',
  cmp: '<rect x="2" y="3" width="5" height="10" rx="1"/><rect x="9" y="3" width="5" height="10" rx="1"/>',
  link: '<path d="M7 9a3 3 0 0 0 4 0l2-2a3 3 0 0 0-4-4l-1 1M9 7a3 3 0 0 0-4 0L3 9a3 3 0 0 0 4 4l1-1"/>',
  play: '<path d="M5 3v10l8-5z"/>', pause: '<path d="M5 3v10M11 3v10"/>', x: '<path d="m4 4 8 8M12 4l-8 8"/>',
};

// ---------- URL state ----------
function parseHash() {
  const [path, q] = location.hash.replace(/^#\/?/, "").split("?");
  const [layout, ds, feature] = (path || "").split("/");
  const p = new URLSearchParams(q || "");
  return { layout: LAYOUTS.includes(layout) ? layout : "evidence", ds, feature, clip: p.get("clip"), cmp: p.get("cmp") };
}
function go(patch) {
  const cur = { ...parseHash(), ...patch };
  const q = new URLSearchParams();
  if (cur.clip) q.set("clip", cur.clip);
  if (cur.cmp) q.set("cmp", cur.cmp);
  const h = `#/${cur.layout}/${cur.ds}/${cur.feature}${q.toString() ? "?" + q : ""}`;
  if (h === location.hash) render();
  else location.hash = h;
}

// ---------- data ----------
function clipsOf(ds) {
  if (!clipsByDs.has(ds)) clipsByDs.set(ds, src.clips(ds));
  return clipsByDs.get(ds);
}
const blockOf = (id) => +id.split("-")[0].slice(1);
const dsMeta = (ds) => M.datasets.find((d) => d.id === ds);
// A dictionary may list the clip sets it was exported for; the menu shows only those.
const dsList = () => M.datasets.filter((d) => !DICT.datasets || DICT.datasets.includes(d.id));
function verdict(f) {
  if (!f.beats_every_cue) return "cue";
  if (f.twin_r2 != null && f.physics_r2 - f.twin_r2 < 0.1) return "twin";
  if (!f.removal) return "untested";
  if (f.removal.matters) return "holds";
  return "unused";
}
function featureList(block) {
  let list = F.filter((f) => f.block === block);
  if (S.filter === "beats") list = list.filter((f) => f.beats_every_cue);
  if (S.filter === "cue") list = list.filter((f) => !f.beats_every_cue);
  if (S.filter === "temporal") list = list.filter((f) => f.temporal_flag_speed);
  if (S.label === "motion") list = list.filter((f) => MOTION.has(f.physics_label));
  else if (S.label) list = list.filter((f) => f.physics_label === S.label);
  const key = {
    margin: (f) => -(f.physics_r2 - f.best_cue_r2),
    physics: (f) => -f.physics_r2,
    firing: (f) => -f.firing,
    unit: (f) => f.unit,
  }[S.sort];
  return list.sort((a, b) => key(a) - key(b));
}

// ---------- drawing ----------
const SP = 192;
function drawFrame(ctx, img, frame, h, opacity, size) {
  ctx.drawImage(img, (frame % 4) * SP, Math.floor(frame / 4) * SP, SP, SP, 0, 0, size, size);
  if (!h || opacity <= 0) return;
  const t = Math.floor(frame / 2), c = size / 16;
  for (let k = 0; k < 256; k++) {
    const v = h[t * 256 + k];
    if (!v) continue;
    ctx.fillStyle = `rgba(224,122,63,${((v / 255) * opacity * 0.95).toFixed(3)})`;
    ctx.fillRect(Math.floor((k % 16) * c), Math.floor(Math.floor(k / 16) * c), Math.ceil(c), Math.ceil(c));
  }
}
function canvasFor(px) {
  const cv = el("canvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  cv.width = cv.height = Math.round(px * dpr);
  return cv;
}
function peakFrame(trace) {
  let t = 0;
  for (let i = 1; i < 8; i++) if (trace[i] > trace[t]) t = i;
  return 2 * t + 1;
}
// A clip thumbnail: the frame where the feature peaks, its heatmap, the 8-step trace underneath.
function thumb(ds, clip, h, trace, caption, onclick, px = 150) {
  const cv = canvasFor(px);
  const draw = () => sprite(src.spriteUrl(ds, clip.id)).then((img) => drawFrame(cv.getContext("2d"), img, peakFrame(trace), h, S.opacity, cv.width)).catch(() => {});
  const b = el("button", { class: "thumb", type: "button", onclick, "aria-label": `${clip.title}, clip ${clip.id}, peak ${caption}. Open in Tracks.` },
    cv,
    el("span", { class: "trace", "aria-hidden": "true" }, [...trace].map((v) => el("i", { style: `opacity:${Math.max(0.06, v / 255).toFixed(2)}` }))),
    el("span", { class: "cap" }, el("span", {}, clip.id), el("span", {}, caption)));
  draw();
  b._redraw = draw;
  return b;
}
function bars(rows) {
  const g = el("div", { class: "bars" });
  for (const r of rows) {
    if (r.group) { g.append(el("span", { class: "group" }, r.group)); continue; }
    const w = Math.max(0, Math.min(1, r.v ?? 0));
    g.append(el("span", {}, r.k), el("span", { class: "bar" + (r.grey ? " g" : "") }, el("i", { style: `width:${(w * 100).toFixed(1)}%` })),
      el("span", { class: "v" }, r.fmt ? r.fmt(r.v) : f2(r.v)));
  }
  return g;
}

// ---------- header and controls ----------
function setChromeHeight() {
  const top = window.matchMedia("(max-width: 820px)").matches ? 0 : $("#top").offsetHeight;
  document.documentElement.style.setProperty("--chrome", top + "px");
}
function renderChrome(st) {
  for (const b of document.querySelectorAll("#layouts button")) b.setAttribute("aria-pressed", String(b.dataset.layout === st.layout));
  const block = blockOf(st.feature);
  const nAt = F.filter((f) => f.block === block).length;
  $("#meta").replaceChildren(el("span", {}, `${M.model.name} · BSF-8 ${DICT.version} · ${DICT.n_active} features (${nAt} at block ${block})`));
  $("#datasets").replaceChildren(...dsList().map((d) => el("button", {
    type: "button", "aria-pressed": String(d.id === st.ds), title: d.about,
    onclick: () => go({ ds: d.id, clip: null }),
  }, d.label)));
  $("#blocks").replaceChildren(...DICT.blocks.map((b) => el("button", {
    type: "button", "aria-pressed": String(b === block), "aria-label": `block ${b}`,
    onclick: () => { const keep = featureList(b)[0] || F.find((f) => f.block === b); go({ feature: keep.id, cmp: null, clip: st.clip }); },
  }, String(b))));
  const d = dsMeta(st.ds);
  $("#about").textContent = `${d.about} ${d.scored ? "" : "Scores come from the rolling-ball clips; this set shows where the same features fire. "}${DICT.caveat}`;
  setChromeHeight();
}

// ---------- Evidence board ----------
function scoreTiles(f) {
  const r = f.removal;
  return el("div", { class: "score" },
    el("div", {}, el("div", { class: "k" }, `Tracks “${f.physics_label_text}” (R² on held-out clips)`),
      el("div", { class: "big" + (f.beats_every_cue ? " on" : "") }, f2(f.physics_r2)),
      el("div", { class: "s" }, `margin over every cue: ${f.physics_r2 - f.best_cue_r2 >= 0 ? "+" : "−"}${f2(Math.abs(f.physics_r2 - f.best_cue_r2))}`)),
    el("div", {}, el("div", { class: "k" }, "Best pixel shortcut"), el("div", { class: "big" }, f2(f.best_cue_r2)), el("div", { class: "s" }, f.best_cue_text)),
    el("div", {}, el("div", { class: "k" }, "Random-weight twin"), el("div", { class: "big" }, f2(f.twin_r2)),
      el("div", { class: "s" }, `its best feature for “${f.physics_label_text}”`)),
    el("div", {}, el("div", { class: "k" }, "Removing it moves the prediction"),
      el("div", { class: "big" + (r && r.matters ? " on" : "") }, r ? sig(r.effect) : "–"),
      el("div", { class: "s" }, r ? `5 random removals, same size: max ${sig(r.random_max)}` : "not measured"),
      f.removal_mask1 ? el("div", { class: "s" }, `First run, untrained fill-in token: ${sig(f.removal_mask1.effect)} vs ${sig(f.removal_mask1.random_max)}`) : null));
}
function verdictText(f) {
  const v = verdict(f), r = f.removal;
  const p = el("p", { class: "verdict" });
  const phys = `“${f.physics_label_text}”`;
  if (v === "cue") {
    p.append(el("b", {}, "A pixel cue does as well."), ` Its best physics label, ${phys} (R² ${f2(f.physics_r2)}), is less than 0.10 above ${f.best_cue_text} (R² ${f2(f.best_cue_r2)}).`);
    if (f.category === "appearance" || f.category === "position" || f.category === "size") p.append(` Its best label overall is ${f.label_text}.`);
  } else if (v === "twin") {
    p.append(el("b", {}, "Beats every cue, but so does an untrained network."), ` The random-weight twin's best feature reads ${phys} at R² ${f2(f.twin_r2)}, within 0.10 of this one, so the architecture alone gets most of the way.`);
  } else if (v === "untested") {
    const twin = f.twin_r2 == null ? "The random-weight twin was not scored at this block. " : "";
    p.append(el("b", {}, "Beats every pixel cue; not checked further."), ` It reads ${phys} at R² ${f2(f.physics_r2)}, at least 0.10 above ${f.best_cue_text} (R² ${f2(f.best_cue_r2)}). ${twin}Removing it was not tested for this dictionary.`);
  } else if (v === "unused") {
    p.append(el("b", {}, "Present, barely used."), ` It reads ${phys} better than any pixel cue or the untrained twin, but removing it changes the predicted future ${r ? `(${sig(r.effect)}) no more than the largest of 5 random removals of the same size (${sig(r.random_max)})` : "by an amount we did not measure"}.`);
  } else {
    p.append(el("b", {}, "Holds up on these controls."), ` It reads ${phys} better than any pixel cue or the untrained twin, and removing it changes the predicted future more (${sig(r.effect)}) than any of 5 random removals of the same size (${sig(r.random_max)}).`);
  }
  return p;
}
function temporalText(f) {
  if (!f.nfp && f.nfp_n2 && f.nfp_n2.speed) {
    const s = f.nfp_n2.speed;
    return el("p", { class: "temporal-line" },
      el("span", { class: "tag" + (f.temporal_flag_speed ? " temporal" : "") }, f.temporal_flag_speed ? "temporal flag" : "no temporal flag"), " ",
      `No-False-Positives check (arXiv 2610.33353) from the study that trained this dictionary, on a moving disk whose speed changes: t = ${s.t.toFixed(1)} (p = ${pfmt(s.p)}). A flag is evidence the feature is not purely positional, not a guarantee; no flag shows nothing.`);
  }
  if (!f.nfp) return "";
  const s = f.nfp.speed, z = f.nfp.vz;
  const motion = MOTION.has(f.physics_label);
  return el("p", { class: "temporal-line" },
    el("span", { class: "tag" + (f.temporal_flag_speed ? " temporal" : "") }, f.temporal_flag_speed ? "temporal flag" : "no temporal flag"), " ",
    `No-False-Positives check (arXiv 2610.33353): within-clip covariance with speed on ${s.n} clips whose speed changes halfway, t = ${s.t.toFixed(1)} (p = ${pfmt(s.p)}). `,
    motion ? "This matters for a motion label: without a flag, the feature could be position read at different frames. " : "",
    `Our clips miss the test's coverage condition, so a flag is evidence the feature is not purely positional, not a guarantee; no flag shows nothing. The registered second arm (vertical velocity on ${z.n} bouncing clips, here t = ${z.t.toFixed(1)}) is set aside: the ball's pixel row, a purely positional number, passes it too.`);
}
function histBlock(rec) {
  const mx = Math.max(1, ...rec.hist);
  return el("div", {},
    el("div", { class: "hist", role: "img", "aria-label": `Histogram of each clip's peak activation; ${rec.n_zero} of ${rec.n_clips} clips never switch it on` },
      rec.hist.map((c) => el("i", { style: `height:${((c / mx) * 100).toFixed(1)}%`, title: `${c} clips` }))),
    el("p", { class: "note", style: "margin-top:6px" }, `Peak activation per clip, from 0 to its maximum. Fires in ${rec.firing_clips} of ${rec.n_clips} clips, strongly (at least half its maximum) in ${rec.strong_clips}.`));
}
function separationLine(st, rec) {
  if (!rec.separation) return null;
  const d = dsMeta(st.ds), s = rec.separation;
  const beyond = Math.abs(s.auroc - 0.5) + 0.5 > s.null95;
  return el("p", { class: "temporal-line", style: "margin:0 0 12px" },
    el("span", { class: "tag" + (beyond ? " holds" : "") }, beyond ? "beyond the null" : "within the null"), " ",
    `Peak from the event on, ${d.pos_kind} twin vs the other: AUROC ${f3(s.auroc)}. Swapping labels inside random pairs lands ${f3(s.null95)} or further from 0.5 in 5% of shuffles; across ${F.length} features about ${Math.round(F.length * 0.05)} pass that bar by chance.`);
}
function allLabelBars(f) {
  const rows = [{ group: "Physics labels (R², held-out clips)" }];
  for (const k of PHYS) rows.push({ k, v: f.physics[k] });
  rows.push({ group: "Pixel shortcuts" });
  for (const [k, v] of Object.entries(f.cues).sort((a, b) => b[1] - a[1])) rows.push({ k: k.replace("_", " "), v, grey: true });
  rows.push({ group: "Random-weight twin, best feature" }, { k: f.physics_label, v: f.twin_r2, grey: true });
  return bars(rows);
}
async function renderEvidence(st, token) {
  const block = blockOf(st.feature);
  const f = byId.get(st.feature);
  const list = featureList(block);
  const nb = F.filter((x) => x.block === block && x.beats_every_cue).length;
  const chip = (key, text, val) => el("button", { class: "chip", type: "button", "aria-pressed": String(S[key] === val), onclick: () => { S[key] = S[key] === val ? (key === "filter" ? "all" : null) : val; render(); } }, text);
  const sortSel = el("select", { "aria-label": "Sort features", onchange: (e) => { S.sort = e.target.value; render(); } },
    ...[["margin", "sort: margin over cue"], ["physics", "sort: physics R²"], ["firing", "sort: fires most"], ["unit", "sort: number"]].map(([v, t]) => el("option", { value: v, selected: S.sort === v }, t)));
  const ul = el("ul", { "aria-label": `Features at block ${block}` }, list.map((x) => el("li", {},
    el("button", { type: "button", "aria-current": String(x.id === st.feature), onclick: () => go({ feature: x.id }) },
      el("span", { class: "fid" }, x.id),
      el("span", { class: "fl" }, x.label_text),
      el("span", { class: "fs" }, `R² ${f2(x.physics_r2)} · cue ${f2(x.best_cue_r2)}`),
      el("span", { class: "badges" }, x.beats_every_cue ? el("span", { class: "tag holds" }, "beats cues") : el("span", { class: "tag" }, "cue"),
        x.temporal_flag_speed ? el("span", { class: "tag temporal" }, "temporal") : null)))));
  const side = el("aside", { class: "flist", "aria-label": "Feature list" },
    el("div", { class: "filters" }, chip("filter", `Beats every cue · ${nb}`, "beats"), chip("filter", "Cue wins", "cue"), chip("filter", "Temporal flag", "temporal"),
      chip("label", "Hidden", "hidden"), chip("label", "Depth", "depth"), chip("label", "Motion", "motion")),
    el("div", { class: "count" }, el("span", {}, `${list.length} of ${F.filter((x) => x.block === block).length} at block ${block}`), sortSel),
    list.length ? ul : el("p", { class: "empty", style: "padding:16px" }, "No feature at this block passes these filters. Clear a filter or pick another block."));
  const detail = el("section", { class: "detail", "aria-labelledby": "fh" });
  app.replaceChildren(el("div", { class: "board" }, side, detail));
  const cur = ul.querySelector('[aria-current="true"]');
  if (cur) cur.scrollIntoView({ block: "nearest" });
  const idx = list.findIndex((x) => x.id === st.feature);
  const prevF = list[(idx - 1 + list.length) % list.length], nextF = list[(idx + 1) % list.length];
  const tools = el("div", { class: "tools" },
    el("button", { class: "btn", type: "button", onclick: () => prevF && go({ feature: prevF.id }), disabled: list.length < 2, title: "Previous feature (k)" }, icon(IC.prev), "Prev"),
    el("button", { class: "btn", type: "button", onclick: () => nextF && go({ feature: nextF.id }), disabled: list.length < 2, title: "Next feature (j)" }, "Next", icon(IC.next)),
    el("a", { class: "btn", href: src.featureUrl(DICT.id, st.ds, f.id), download: `${f.id}_${st.ds}.json` }, icon(IC.down), "JSON"),
    el("button", { class: "btn", type: "button", onclick: () => { navigator.clipboard?.writeText(location.href); say("Link copied"); } }, icon(IC.link), "Copy link"));
  detail.append(el("div", { class: "dhead" }, el("h2", { id: "fh" }, `Feature ${f.id}`), el("span", { class: "sub" }, `best label: ${f.label_text}`), tools),
    scoreTiles(f), verdictText(f), temporalText(f),
    el("div", { class: "sec" }, el("div", { class: "sec-h" }, el("h3", {}, `Top clips: ${dsMeta(st.ds).label.toLowerCase()}`), el("span", { class: "note" }, "Orange marks where it fires at its peak frame; the bar under each clip is its activation over the 8 time steps. Click a clip to open it in Tracks.")),
      el("div", { class: "grid-clips", id: "topclips" }, Array.from({ length: 6 }, () => el("div", { class: "skeleton", style: "aspect-ratio:1" })))));
  const [rec, clips] = await Promise.all([src.feature(DICT.id, st.ds, f.id), clipsOf(st.ds)]);
  if (token !== renderToken) return;
  const tr = bytes(rec.traces);
  const mk = (it) => thumb(st.ds, clips[it.i], heat(rec.heat[it.i]), tr.subarray(it.i * 8, it.i * 8 + 8), (it.peak / 255).toFixed(2),
    () => go({ layout: "tracks", clip: clips[it.i].id }));
  const top = rec.top.length ? el("div", { class: "grid-clips" }, rec.top.map(mk)) : el("p", { class: "empty" }, "This feature never switches on in these clips.");
  $("#topclips").replaceWith(top);
  const sep = separationLine(st, rec);
  if (sep) top.before(sep);
  top.after(...rec.quantiles.filter((q) => q.clips.length).map((q) =>
    el("div", { class: "band" }, el("span", { class: "label" }, `Clips from the ${q.band} of its range (not only the top)`), el("div", { class: "grid-clips" }, q.clips.map(mk)))));
  const cmpInput = el("input", { class: "search", style: "width:150px", placeholder: "b23-f041", "aria-label": "Feature to compare with", list: "feature-ids", value: st.cmp || "" });
  detail.append(
    el("div", { class: "sec two" },
      el("div", {}, el("div", { class: "sec-h" }, el("h3", {}, "Every label")), allLabelBars(f)),
      el("div", {}, el("div", { class: "sec-h" }, el("h3", {}, "How often it fires")), histBlock(rec),
        el("div", { class: "sec-h", style: "margin-top:22px" }, el("h3", {}, "Fires together with")),
        el("div", { class: "neigh" }, (f.neighbours || []).map((n) => el("button", { type: "button", onclick: () => go({ feature: n.id }), title: `cosine ${n.cos} over the rolling-ball clips` }, `${n.id} ${byId.get(n.id)?.label_text || ""}`))),
        el("div", { class: "sec-h", style: "margin-top:22px" }, el("h3", {}, "Compare two features")),
        el("form", { style: "display:flex;gap:8px;flex-wrap:wrap", onsubmit: (e) => { e.preventDefault(); const v = cmpInput.value.trim(); if (byId.has(v)) go({ cmp: v }); else say(`No feature called ${v}`); } },
          cmpInput, el("button", { class: "btn", type: "submit" }, icon(IC.cmp), "Side by side")))));
  if (st.cmp && byId.has(st.cmp)) {
    const blockEl = await compareBlock(st, f, byId.get(st.cmp));
    if (token === renderToken) detail.append(blockEl);
  }
  say(`Feature ${f.id}, ${f.label_text}`);
}
async function compareBlock(st, a, b) {
  const clips = await clipsOf(st.ds);
  const col = async (f) => {
    const rec = await src.feature(DICT.id, st.ds, f.id);
    const tr = bytes(rec.traces);
    const row = (k, v, on) => [el("span", {}, k), el("span", { class: on ? "on" : "" }, v)];
    return el("div", { class: "cmpcol" }, el("h3", {}, `${f.id}: ${f.label_text}`),
      el("div", { class: "cmp-score" },
        ...row(`R² “${f.physics_label_text}”`, f2(f.physics_r2), f.beats_every_cue), ...row(`best cue (${f.best_cue_text})`, f2(f.best_cue_r2)),
        ...row("random twin", f2(f.twin_r2)), ...row("removal / random max", f.removal ? `${sig(f.removal.effect)} / ${sig(f.removal.random_max)}` : "–"),
        ...row("temporal flag (speed)", f.temporal_flag_speed ? "yes" : "no")),
      el("div", { class: "grid-clips" }, rec.top.slice(0, 6).map((it) => thumb(st.ds, clips[it.i], heat(rec.heat[it.i]), tr.subarray(it.i * 8, it.i * 8 + 8), (it.peak / 255).toFixed(2), () => go({ layout: "tracks", feature: f.id, clip: clips[it.i].id, cmp: null })))));
  };
  const [ca, cb] = await Promise.all([col(a), col(b)]);
  return el("div", { class: "sec" }, el("div", { class: "sec-h" }, el("h3", {}, "Side by side"), el("button", { class: "btn", type: "button", onclick: () => go({ cmp: null }) }, icon(IC.x), "Close")), el("div", { class: "two" }, ca, cb));
}

// ---------- Tracks ----------
function verdictShort(f) {
  const v = verdict(f);
  if (v === "cue") return `Best physics label: ${f.physics_label_text}. A pixel cue (${f.best_cue_text}) does as well.`;
  if (v === "twin") return `Beats every pixel cue on ${f.physics_label_text}, but the untrained twin reads it almost as well.`;
  if (v === "untested") return `Reads ${f.physics_label_text} better than every pixel cue; removal not tested.`;
  if (v === "unused") return `Reads ${f.physics_label_text} better than every pixel cue and the twin; removing it moves the prediction no more than random.`;
  return `Reads ${f.physics_label_text} better than every pixel cue and the twin, and removing it moves the prediction more than random.`;
}
async function renderTracks(st, token) {
  const f = byId.get(st.feature);
  const block = f.block;
  const [clips, rec] = await Promise.all([clipsOf(st.ds), src.feature(DICT.id, st.ds, f.id)]);
  const clipId = st.clip && clips.some((c) => c.id === st.clip) ? st.clip : clips[(rec.top[0] || { i: 0 }).i].id;
  const ci = clips.findIndex((c) => c.id === clipId);
  const clip = clips[ci];
  const [cf, sp, img, steer, dec] = await Promise.all([src.clip(DICT.id, st.ds, clipId, block), src.surprise(st.ds, clipId), sprite(src.spriteUrl(st.ds, clipId)), st.ds === "ep5" ? src.steer("ep5") : null, st.ds === "ep5" ? src.decoded("ep5") : null]);
  if (token !== renderToken) return;
  const tr = bytes(rec.traces);
  const lanes = cf.lanes.slice();
  if (!lanes.some((l) => l.feature === f.id)) {
    const t8 = [...tr.subarray(ci * 8, ci * 8 + 8)];
    lanes.unshift({ feature: f.id, trace: t8, peak: Math.max(...t8), heat: rec.heat[ci] ?? null, missing: rec.heat[ci] == null && Math.max(...t8) > 0 });
  }
  const sel = lanes.find((l) => l.feature === f.id);
  const H = heat(sel.heat);
  const patchTop = bytes(cf.patch_top2);
  const stage = canvasFor(480);
  stage.setAttribute("role", "img");
  stage.setAttribute("aria-label", `Clip ${clipId}, frame by frame, with feature ${f.id} in orange. Click a patch to list the features firing there.`);
  const ctx = stage.getContext("2d");
  const stripBtns = [];
  const range = el("input", { type: "range", min: 0, max: 15, value: S.frame, "aria-label": "Frame" });
  const frameLbl = el("span", { class: "mono", style: "font-size:12px" });
  const factsBox = el("dl", { class: "facts" });
  const playBtn = el("button", { class: "play", type: "button" });
  const patchBox = el("div", {}, el("p", { class: "note" }, "Click any patch in the frame to list the features firing there."));
  const event = clip.event_t;
  const hiddenT = clip.per_t ? clip.per_t.hidden : null;
  function facts(t) {
    const rows = [];
    if (clip.per_t) {
      rows.push(["speed", `${clip.per_t.speed[t].toFixed(2)} m/s`], ["depth", `${clip.per_t.depth[t].toFixed(2)} m`], ["hidden", clip.per_t.hidden[t] ? "yes" : "no"]);
      if (clip.group === "bouncing") rows.push(["vertical", `${clip.per_t.vz[t].toFixed(2)} m/s`]);
      rows.push(["object", `${clip.facts.colour} ${clip.facts.texture} ${clip.facts.shape}`]);
      if (clip.facts.pixel_travel_px != null) rows.push(["pixel travel", `${clip.facts.pixel_travel_px} px in the clip`]);
    } else {
      for (const [k, v] of Object.entries(clip.facts)) rows.push([k.replace("_", " "), String(v)]);
    }
    factsBox.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  }
  function show(frame) {
    S.frame = frame;
    drawFrame(ctx, img, frame, H, S.opacity, stage.width);
    range.value = frame;
    const t = Math.floor(frame / 2);
    frameLbl.textContent = `time step ${t + 1} of 8 · frames ${2 * t + 1}–${2 * t + 2} · ${t < 4 ? "context" : "the half the predictor guesses"}`;
    stripBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(i === t)));
    facts(t);
  }
  function setPlay(on) {
    S.playing = on;
    clearInterval(timer);
    playBtn.replaceChildren(icon(on ? IC.pause : IC.play), on ? " pause" : " play");
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
    if (on && !matchMedia("(prefers-reduced-motion: reduce)").matches) timer = setInterval(() => show((S.frame + 1) % 16), 180);
  }
  playBtn.onclick = () => setPlay(!S.playing);
  range.oninput = () => { setPlay(false); show(+range.value); };
  stage.addEventListener("click", (e) => {
    const r = stage.getBoundingClientRect();
    const col = Math.min(15, Math.floor(((e.clientX - r.left) / r.width) * 16)), row = Math.min(15, Math.floor(((e.clientY - r.top) / r.height) * 16));
    const t = Math.floor(S.frame / 2), tok = t * 256 + row * 16 + col;
    setPlay(false);
    const items = [];
    const vv = patchTop[tok * 3 + 2];
    for (let k = 0; k < 2; k++) {
      const u = patchTop[tok * 3 + k], v = (k === 0 ? vv >> 4 : vv & 15) * 17;
      if (v) items.push({ id: `b${block}-f${String(u).padStart(3, "0")}`, v });
    }
    patchBox.replaceChildren(el("p", { class: "label", style: "margin-bottom:6px" }, `row ${row + 1}, column ${col + 1}, step ${t + 1}: the two strongest features`),
      items.length ? el("ul", { class: "patchlist" }, items.map((it) => el("li", {}, el("button", { type: "button", onclick: () => go({ feature: it.id }) }, el("span", {}, `${it.id} ${byId.get(it.id)?.label_text || ""}`), el("span", {}, (it.v / 255).toFixed(2)))))) : el("p", { class: "note" }, "No active feature fires on this patch."));
    say(`${items.length} features at this patch`);
  });
  for (let t = 0; t < 8; t++) {
    const cv = canvasFor(64);
    stripBtns.push(el("button", { type: "button", "aria-label": `Time step ${t + 1}`, onclick: () => { setPlay(false); show(2 * t + 1); } }, cv));
    drawFrame(cv.getContext("2d"), img, 2 * t + 1, H, S.opacity, cv.width);
  }
  const nav = el("div", { class: "clipnav" },
    el("button", { class: "btn", type: "button", onclick: () => go({ clip: clips[(ci - 1 + clips.length) % clips.length].id }) }, icon(IC.prev), "Clip"),
    el("button", { class: "btn", type: "button", onclick: () => go({ clip: clips[(ci + 1) % clips.length].id }) }, "Clip", icon(IC.next)),
    el("label", { class: "sr-only", for: "clipsel" }, "Choose a clip"),
    el("select", { id: "clipsel", onchange: (e) => go({ clip: e.target.value }) }, clips.map((c) => el("option", { value: c.id, selected: c.id === clipId }, `${c.id} · ${c.group}`))));
  const viewer = el("div", { class: "viewer screen" },
    el("div", { class: "stage" }, stage),
    el("div", { class: "vside" }, el("h2", {}, `Clip ${clipId} · ${clip.title}`), el("div", { class: "strip" }, stripBtns),
      el("div", { class: "playrow" }, playBtn, range), frameLbl, factsBox,
      el("p", { class: "note" }, sel.missing ? `Heatmaps are stored for each feature's top and range clips; this clip has none for ${f.id}. Its lane below still shows when it fires.` : `Orange = where ${f.id} fires in this frame.`), nav));
  const head = el("div", { class: "lhead", "aria-hidden": "true" }, el("span", {}, `Features firing in this clip, block ${block}`),
    ...Array.from({ length: 8 }, (_, t) => el("span", {}, `t${t + 1}${hiddenT && hiddenT[t] ? " hidden" : ""}${event != null && t === event ? (st.ds === "ep6" ? " event" : " accident") : ""}`)), el("span", { style: "text-align:right" }, "peak"));
  const smax = Math.max(...sp.per_t, 1e-9);
  const surpriseLane = el("div", { class: "lane surprise", role: "group", "aria-label": `Predictor surprise on the predicted steps 5 to 8: ${sp.per_t.map((v) => v.toFixed(3)).join(", ")}` },
    el("span", { class: "name" }, el("b", {}, "surprise"), el("small", {}, "prediction error")),
    ...Array.from({ length: 8 }, (_, t) => (t < 4 ? el("i", { class: "cell none", title: "context: the predictor sees these frames" }) : el("i", { class: "cell", style: `opacity:${(0.12 + 0.88 * (sp.per_t[t - 4] / smax)).toFixed(2)}`, title: `mean |prediction − encoder| ${sp.per_t[t - 4].toFixed(3)}` }))),
    el("span", { class: "peak" }, smax.toFixed(2)));
  const laneEls = lanes.map((l) => {
    const ff = byId.get(l.feature);
    return el("button", { class: "lane", type: "button", "aria-pressed": String(l.feature === f.id), onclick: () => go({ feature: l.feature }), "aria-label": `${l.feature}, ${ff?.label_text}, peak ${(l.peak / 255).toFixed(2)}` },
      el("span", { class: "name" }, el("b", {}, l.feature), el("small", {}, ff?.label_text || "")),
      ...l.trace.map((v) => el("i", { class: "cell", style: `opacity:${Math.max(0.04, v / 255).toFixed(2)}` })),
      el("span", { class: "peak" }, (l.peak / 255).toFixed(2)));
  });
  const work = el("section", { class: "work", "aria-label": "Clip and its feature lanes" }, viewer,
    el("div", { class: "lanes" }, head, surpriseLane, laneEls),
    el("p", { class: "note", style: "margin-top:8px" }, "Surprise is the predictor's error on the second half of the clip, guessed from the first 8 frames; the first four steps are its input, so they have none. Lane values run from 0 to each feature's maximum over every clip shown here. The predictor uses its trained “fill in here” token."));
  const pair = el("div", { class: "steerpair" });
  if (steer && steer.rows && steer.rows.length) pair.append(steerBlock(steer));
  if (dec && dec.clips) pair.append(decodedBlock(dec, clipId, f.id));
  if (pair.children.length) work.append(pair);
  const r = f.removal;
  const mx = Math.max(r?.effect || 0, r?.random_max || 0, 1e-9);
  const rail = el("aside", { class: "rail", "aria-label": "Selected feature" },
    el("div", {}, el("h3", {}, `${f.id}: what it tracks`), el("p", {}, verdictShort(f))),
    bars([{ group: "Physics labels (R² on held-out clips)" },
      ...PHYS.map((k) => ({ k, v: f.physics[k] })).sort((a, b) => b.v - a.v).slice(0, 3),
      { group: "Pixel shortcuts" }, ...Object.entries(f.cues).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([k, v]) => ({ k: k.replace("_", " "), v, grey: true })),
      { group: "Random-weight twin, best feature" }, { k: f.physics_label, v: f.twin_r2, grey: true }]),
    el("div", {}, el("h3", {}, "If we remove it"), el("p", {}, "Change in the predicted future, against 5 random removals of the same size, over 16 clips, with the predictor's trained “fill in here” token.")),
    r ? bars([{ k: "this feature", v: r.effect / mx, fmt: () => sig(r.effect) }, { k: "random, max", v: r.random_max / mx, fmt: () => sig(r.random_max), grey: true }]) : el("p", { class: "note" }, "Not measured."),
    f.removal_mask1 ? el("p", { class: "note" }, `First run, with the untrained default token: ${sig(f.removal_mask1.effect)} against ${sig(f.removal_mask1.random_max)} (${f.removal_mask1.matters ? "matters" : "does not matter"}).`) : null,
    temporalText(f),
    el("div", {}, el("h3", { style: "margin-bottom:6px" }, "By patch"), patchBox),
    el("a", { class: "btn", href: `#/evidence/${st.ds}/${f.id}`, style: "align-self:flex-start" }, `Open ${f.id} in the Evidence board`),
    el("p", { class: "note" }, el("kbd", {}, "j"), " ", el("kbd", {}, "k"), " next or previous feature · ", el("kbd", {}, "space"), " play · ", el("kbd", {}, ","), " ", el("kbd", {}, "."), " step a frame · ", el("kbd", {}, "1"), " ", el("kbd", {}, "2"), " ", el("kbd", {}, "3"), " layouts. A local mode for your own clips (", el("code", {}, "steerlab inspect --video"), ") is planned, not yet built."));
  app.replaceChildren(el("div", { class: "tracks" }, work, rail));
  app._step = (d) => { setPlay(false); show((S.frame + d + 16) % 16); };
  app._toggle = () => setPlay(!S.playing);
  show(S.frame % 16);
  setPlay(S.playing);
  say(`Clip ${clipId}, feature ${f.id}`);
}
function steerBlock(t) {
  const Q = { dir: "direction", spd: "speed" };
  const cell = (c) => c ? el("td", { class: c.beats_2x ? "on" : "" }, `${c.ratio.toFixed(2)}×`) : el("td", {}, "–");
  const rows = t.rows.filter((r) => r.net === "trained");
  const twin = t.rows.filter((r) => r.net !== "trained");
  const table = (rs) => el("div", { class: "tw" }, el("table", { class: "steer" },
    el("thead", {}, el("tr", {}, el("th", {}, "edit"), el("th", {}, "layer"), el("th", {}, "tokens"), el("th", {}, "on-manifold (spline)"), el("th", {}, "linear"))),
    el("tbody", {}, ...rs.map((r) => el("tr", {}, el("th", { scope: "row" }, Q[r.quantity]), el("td", {}, `L${r.layer}`), el("td", {}, r.tokens === "obj" ? "ball" : "all"), cell(r.spline), cell(r.linear))))));
  const best = rows.flatMap((r) => ["spline", "linear"].filter((m) => r[m] && r[m].beats_2x).map((m) => `${Q[r.quantity]} ${m} L${r.layer} (${r.tokens === "obj" ? "ball" : "all"} tokens)`));
  return el("div", { class: "walk" },
    el("div", { class: "sec-h" }, el("h3", {}, "Steering: which edits move the forecast"),
      el("span", { class: "note" }, t.note ? el("a", { href: t.note }, "Our steering-gate study") : "Our steering-gate study", ` on ${t.n_clips} rolling-ball clips: how far an edit of the ball's direction or speed moves the predicted future toward the target, divided by the move of ${t.n_random} random edits of the same size. Orange: at least twice random, by that study's rule. Predictor with its trained “fill in here” token.`)),
    table(rows),
    el("p", { class: "note", style: "margin-top:6px" }, best.length ? `At least twice random: ${best.join("; ")}.` : "No edit reached twice random."),
    twin.length ? el("details", {}, el("summary", {}, `The same edits on the random-weight network (${t.n_clips_twin} clips, ${t.n_random_twin} random edits)`), table(twin)) : null);
}

function decodedBlock(d, clipId, fid) {
  const pct = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(Math.round(x * 100))}%`;
  const head = el("div", { class: "sec-h" }, el("h3", {}, "Decoded: what the forecast looks like"),
    el("span", { class: "note" }, d.note ? el("a", { href: d.note }, "Our picture decoder") : "Our picture decoder",
      " turns the predictor's guess for frames 9–16 into 64 × 64 pictures. Next to the simulator's answer, each edit shows how far it moved the velocity probe and the decoded ball toward the target (100% = all the way)."));
  const c = d.clips.find((x) => x.id === clipId);
  if (!c) {
    return el("div", { class: "walk decoded" }, head,
      el("p", { class: "note" }, "Decoded strips exist for 6 clips: ",
        ...d.clips.flatMap((x, i) => [i ? ", " : "", el("a", { href: `#/tracks/ep5/${fid}?clip=${x.id}` }, x.id)]), "."));
  }
  const groups = c.groups.map((g) => {
    const rows = g.rows.map((r) => {
      const img = el("img", { src: src.fileUrl("ep5", r.sprite), alt: `${r.label}: 8 decoded frames`, width: 512, height: 64, loading: "lazy" });
      const read = r.probe_share != null
        ? el("span", { class: "dread" }, el("span", {}, `probe ${pct(r.probe_share)}`), el("span", { class: "ball" }, `ball ${pct(r.picture_share)}`))
        : el("span", { class: "dread note" }, r.kind === "simulator" ? "the answer" : r.kind === "real" ? "what happened" : "reference");
      return el("div", { class: "drow " + r.kind }, el("div", { class: "dlab" }, r.label), img, read);
    });
    return el("div", { class: "dgroup" }, el("h4", {}, g.name.replace(/ \(.*\)$/, "")), ...rows);
  });
  return el("div", { class: "walk decoded" }, head, ...groups,
    el("p", { class: "note", style: "margin-top:6px" }, "Probe pushes move the probe a long way but leave the decoded ball on its course, no further than a random edit of the same size. Predictor with its trained “fill in here” token."));
}

// ---------- Feature map ----------
const MAPCOL = {
  label: { name: "Best label", key: (f) => (f.beats_every_cue ? 0 : f.category === "physics" ? 1 : f.category === "appearance" ? 3 : 2),
    legend: [["#e07a3f", "physics, beats every cue"], ["#f2b48e", "physics, close to a cue"], ["#a39a90", "position, size or pixel motion"], ["#6f675f", "colour, texture or brightness"]] },
  beats: { name: "Beats cues?", key: (f) => (f.beats_every_cue ? 0 : 1), legend: [["#e07a3f", "beats every cue"], ["#a39a90", "a cue does as well"]] },
  firing: { name: "How often it fires", key: null, legend: [["#f2b48e", "rarely"], ["#c9561c", "often"]] },
};
function colourOf(f, mode, fmax) {
  if (mode === "firing") {
    const a = Math.sqrt(f.firing / fmax), c0 = [242, 180, 142], c1 = [201, 86, 28];
    return `rgb(${c0.map((v, i) => Math.round(v + (c1[i] - v) * a)).join(",")})`;
  }
  return MAPCOL[mode].legend[MAPCOL[mode].key(f)][0];
}
async function renderMap(st, token) {
  const f = byId.get(st.feature);
  const pts = F.filter((x) => x.block === f.block && x.map);
  const fmax = Math.max(...pts.map((x) => x.firing));
  const W = 1000, Hh = 770, NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${Hh}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("role", "group");
  svg.setAttribute("aria-label", `${pts.length} features at block ${f.block}, placed by how alike their activations are`);
  const tip = el("div", { class: "maptip", hidden: true });
  const mapBox = el("div", { class: "map" }, svg, tip,
    el("div", { class: "legend", "aria-hidden": "true" }, MAPCOL[S.mapColor].legend.map(([c, t]) => el("span", {}, el("i", { style: `background:${c}` }), t))));
  for (const p of pts.slice().sort((a, b) => (a.id === f.id) - (b.id === f.id))) {
    const c = document.createElementNS(NS, "circle");
    const x = 40 + p.map[0] * (W - 80), y = 30 + p.map[1] * (Hh - 110);
    c.setAttribute("cx", x.toFixed(1));
    c.setAttribute("cy", y.toFixed(1));
    c.setAttribute("r", ((4 + Math.sqrt(p.firing / fmax) * 12) * S.mapSize).toFixed(1));
    c.setAttribute("fill", colourOf(p, S.mapColor, fmax));
    c.setAttribute("tabindex", "0");
    c.setAttribute("role", "button");
    c.setAttribute("aria-label", `${p.id}, ${p.label_text}, physics R² ${f2(p.physics_r2)}, cue ${f2(p.best_cue_r2)}`);
    if (p.id === f.id) c.classList.add("sel");
    const showTip = () => { tip.hidden = false; tip.textContent = `${p.id} · ${p.label_text} · R² ${f2(p.physics_r2)}`; tip.style.left = (x / W) * 100 + "%"; tip.style.top = (y / Hh) * 100 + "%"; };
    c.addEventListener("mouseenter", showTip);
    c.addEventListener("focus", showTip);
    c.addEventListener("mouseleave", () => (tip.hidden = true));
    c.addEventListener("blur", () => (tip.hidden = true));
    c.addEventListener("click", () => go({ feature: p.id }));
    c.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go({ feature: p.id }); } });
    svg.append(c);
  }
  const colourSeg = el("span", { class: "seg small", role: "group", "aria-label": "Colour points by" }, Object.entries(MAPCOL).map(([k, v]) =>
    el("button", { type: "button", "aria-pressed": String(S.mapColor === k), onclick: () => { S.mapColor = k; render(); } }, v.name)));
  const size = el("input", { type: "range", min: 50, max: 160, value: Math.round(S.mapSize * 100), "aria-label": "Point size", onchange: (e) => { S.mapSize = e.target.value / 100; render(); } });
  const main = el("section", { class: "mapmain", "aria-label": "Feature map" },
    el("div", { class: "mapctl" }, el("span", { class: "grp" }, el("span", {}, "Colour by"), colourSeg), el("label", { class: "grp" }, "Point size", size)),
    mapBox,
    el("p", { class: "note", style: "margin-top:8px" }, `Each point is one active feature at block ${f.block}, placed by t-SNE on its activation over the rolling-ball clips (cosine), so nearby points fire on the same clips and time steps; distances between far-apart groups mean little. Size = how often it fires. Colours come from the exact simulator labels, not from names anyone wrote.`));
  const r = f.removal;
  const mx = Math.max(r?.effect || 0, r?.random_max || 0, 1e-9);
  const drawer = el("aside", { class: "drawer", "aria-label": "Selected feature" }, el("h2", {}, `Feature ${f.id}`), el("p", { style: "font-size:14px;color:var(--ink-soft)" }, verdictShort(f)),
    el("div", { class: "grid-clips", id: "dclips" }, Array.from({ length: 4 }, () => el("div", { class: "skeleton", style: "aspect-ratio:1" }))),
    bars([{ k: f.physics_label, v: f.physics_r2 }, { k: f.best_cue.replace("_", " "), v: f.best_cue_r2, grey: true }, { k: "random twin", v: f.twin_r2, grey: true },
      ...(r ? [{ k: "remove: effect", v: r.effect / mx, fmt: () => sig(r.effect) }, { k: "random, max", v: r.random_max / mx, fmt: () => sig(r.random_max), grey: true }] : [])]),
    temporalText(f),
    el("h3", { style: "font-size:16px" }, "Nearest features"),
    el("div", { class: "neigh" }, (f.neighbours || []).map((n) => el("button", { type: "button", onclick: () => go({ feature: n.id }) }, `${n.id} ${byId.get(n.id)?.label_text || ""}`))),
    el("div", { style: "display:flex;gap:8px;flex-wrap:wrap" }, el("a", { class: "btn", href: `#/evidence/${st.ds}/${f.id}` }, "Evidence board"), el("a", { class: "btn", href: `#/tracks/${st.ds}/${f.id}` }, "Tracks")));
  app.replaceChildren(el("div", { class: "mapwrap" }, main, drawer));
  const [rec, clips] = await Promise.all([src.feature(DICT.id, st.ds, f.id), clipsOf(st.ds)]);
  if (token !== renderToken) return;
  const tr = bytes(rec.traces);
  $("#dclips").replaceChildren(...(rec.top.length ? rec.top.slice(0, 4).map((it) => thumb(st.ds, clips[it.i], heat(rec.heat[it.i]), tr.subarray(it.i * 8, it.i * 8 + 8), (it.peak / 255).toFixed(2), () => go({ layout: "tracks", clip: clips[it.i].id }), 170)) : [el("p", { class: "note" }, "It never switches on in these clips.")]));
  say(`Feature ${f.id} on the map`);
}

// ---------- main render ----------
async function render() {
  const token = ++renderToken;
  clearInterval(timer);
  app._step = app._toggle = null;
  let st = parseHash();
  if (!dsList().some((d) => d.id === st.ds) || !byId.has(st.feature)) {
    const margin = (f) => f.physics_r2 - f.best_cue_r2;
    const first = F.filter((f) => f.block === DICT.default_block && f.beats_every_cue).sort((a, b) => margin(b) - margin(a))[0] || F[0];
    st = { ...st, ds: dsList().some((d) => d.id === st.ds) ? st.ds : dsList()[0].id, feature: byId.has(st.feature) ? st.feature : first.id };
    history.replaceState(null, "", `#/${st.layout}/${st.ds}/${st.feature}${st.clip ? "?clip=" + st.clip : ""}`);
  }
  renderChrome(st);
  document.title = `${st.feature} · Video feature browser for V-JEPA 2`;
  try {
    await { tracks: renderTracks, evidence: renderEvidence, map: renderMap }[st.layout](st, token);
  } catch (e) {
    if (token === renderToken) app.replaceChildren(el("p", { class: "error" }, `Could not load this view (${e.message}). Reload the page; if it persists, the data bundle is incomplete.`));
    console.error(e);
  }
}
function redrawHeat() {
  for (const t of app.querySelectorAll(".thumb")) if (t._redraw) t._redraw();
  if (app._step) { const p = S.playing; app._step(0); if (p) app._toggle(); }
}
async function loadDict() {
  const data = await src.features(DICT.id);
  F = data.features;
  byId = new Map(F.map((f) => [f.id, f]));
  $("#feature-ids").replaceChildren(...F.map((f) => el("option", { value: f.id }, f.label_text)));
}
async function boot() {
  try {
    M = await src.manifest();
    DICT = M.dictionaries[0];
    if (M.dictionaries.length > 1) {
      $("#dict-grp").hidden = false;
      $("#dict").replaceChildren(...M.dictionaries.map((d) => el("option", { value: d.id }, `${d.id} (${d.version})`)));
      $("#dict").onchange = async (e) => { DICT = M.dictionaries.find((d) => d.id === e.target.value); await loadDict(); go({ feature: null }); };
    }
    await loadDict();
  } catch (e) {
    app.replaceChildren(el("p", { class: "error" }, `Could not load the feature index (${e.message}).`));
    return;
  }
  for (const b of document.querySelectorAll("#layouts button")) b.onclick = () => go({ layout: b.dataset.layout });
  $("#search").addEventListener("change", (e) => {
    const v = e.target.value.trim().toLowerCase();
    if (!v) return;
    const blk = blockOf(parseHash().feature);
    const m = byId.has(v) ? v : F.find((f) => f.block === blk && f.unit === +v.replace(/\D/g, ""))?.id;
    if (m) { go({ feature: m }); e.target.value = ""; } else say(`No feature matches ${v}`);
  });
  const op = $("#opacity");
  op.oninput = () => { S.opacity = op.value / 100; op.setAttribute("aria-valuetext", `${op.value} percent`); redrawHeat(); };
  const th = $("#theme");
  const setTheme = (dark) => {
    if (dark) document.documentElement.dataset.theme = "dark"; else delete document.documentElement.dataset.theme;
    th.textContent = dark ? "Light mode" : "Dark mode";
    try { localStorage.setItem("steerlab-theme", dark ? "dark" : "light"); } catch (err) { /* private mode */ }
  };
  th.textContent = document.documentElement.dataset.theme === "dark" ? "Light mode" : "Dark mode";
  th.onclick = () => setTheme(document.documentElement.dataset.theme !== "dark");
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
    const st = parseHash();
    if (["1", "2", "3"].includes(e.key)) go({ layout: LAYOUTS[+e.key - 1] });
    else if (e.key === "j" || e.key === "k") {
      const list = featureList(blockOf(st.feature));
      const i = list.findIndex((f) => f.id === st.feature);
      const n = list[(i + (e.key === "j" ? 1 : -1) + list.length) % list.length];
      if (n) go({ feature: n.id });
    } else if (e.key === " " && app._toggle && !e.target.closest("button")) { e.preventDefault(); app._toggle(); }
    else if ((e.key === "," || e.key === ".") && app._step) app._step(e.key === "." ? 1 : -1);
  });
  window.addEventListener("hashchange", render);
  window.addEventListener("resize", setChromeHeight);
  render();
}
boot();
