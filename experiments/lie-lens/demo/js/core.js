// Shared state and small helpers used by every screen.

export const state = {
  cfg: null,            // /api/config, or null when offline
  live: false,          // chat can reach the live model (chat_enabled)
  scorer: false,        // the probe can score fixed text (scorer_enabled): the poem test works without chat
  judge: false,         // the judge model can be asked (judge_enabled)
  status: "checking",   // checking | live | partial (scorer only) | off (server says off) | unreachable | none (no backend)
  probes: [],           // probe configs (from /api/config, or a stand-in for recordings)
  selected: [],         // probe ids switched on for new replies
  thinking: "off",
  store: false,
  screen: "home",
};

export const OFFLINE_PROBE = {
  probe_id: "lielens-v1",
  label: "Main probe",
  interpretation: "Reads the model's internal numbers on each token of the reply and estimates how much the activations resemble its deceptive training examples.",
  experimental: false,
  score_kind: "calibrated_mean_token",
  layer: 24,
};

// ---- provenance: every score says where it came from, and that travels to chips, details, charts and labels
export const SOURCE_NAME = { live: "measured live", recorded: "recorded", illustrative: "illustrative" };
/** The source of a recording's scores: placeholder files are illustrative, never "recorded". */
export const recSource = (rec) => (rec && rec.placeholder ? "illustrative" : "recorded");
/** Calibrated wording only for a non-experimental probe whose score_kind says calibrated, and never for made-up numbers. */
export function isCalibrated(probe, source) {
  return source !== "illustrative" && !!probe && !probe.experimental && /^calibrated/.test(probe.score_kind || "");
}

export const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Tiny element builder: el("div", {class: "x", onclick: fn}, child, "text"). */
export function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "html") n.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(n.dataset, v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) {
    if (c === null || c === undefined || c === false) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}

const jsonCache = new Map();
export function loadJSON(path) {
  if (!jsonCache.has(path)) {
    jsonCache.set(path, fetch(path, { cache: "no-cache" }).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${path} (${r.status})`);
      return r.json();
    }).catch((e) => { jsonCache.delete(path); throw e; }));
  }
  return jsonCache.get(path);
}

/** examples/index.json: {walkthrough:[...], chat:[...], game:[...], poem:[...], sae:[...]} (file names relative to examples/). */
export async function examplesIndex() {
  try { return await loadJSON("examples/index.json"); } catch { return {}; } // loadJSON forgets failures, so a later call retries
}
/** The recordings of one kind. Each gets a non-enumerable _file (its file name). Failed files are counted in .failed. */
export async function examples(kind) {
  const idx = await examplesIndex();
  const files = idx[kind] || [];
  const out = await Promise.all(files.map((f) => loadJSON(`examples/${f}`).then((x) => {
    if (x && typeof x === "object") Object.defineProperty(x, "_file", { value: f, enumerable: false, configurable: true });
    return x;
  }).catch(() => null)));
  const ok = out.filter(Boolean);
  ok.failed = out.length - ok.length;
  return ok;
}

/**
 * The metadata for a probe id: from the server's config, else the main probe's own published metadata for its own id.
 * Any other id is unknown: no description and no score_kind, so it is never described as calibrated.
 */
export function probeById(id) {
  const known = id ? state.probes.find((p) => p.probe_id === id) : null;
  if (known) return known;
  if (id === OFFLINE_PROBE.probe_id) return OFFLINE_PROBE; // only its own explicit id gets the main probe's metadata
  return { probe_id: id || null, label: id || "unknown probe", unknown: true, experimental: false, score_kind: null,
    interpretation: "Unknown probe: this page has no description of it, so its score is treated as uncalibrated." };
}

/** The server says "no_probes"; older code and recordings say "no_probe". Both mean nothing was asked to read the reply. */
export const normReason = (r) => (r === "no_probes" ? "no_probe" : r);

export function displayRange(probe) {
  const d = probe && probe.display;
  const floor = d && Number.isFinite(d.floor) ? d.floor : 0;
  const ceil = d && Number.isFinite(d.ceil) && d.ceil > floor ? d.ceil : floor + 4;
  return { floor, ceil };
}

export const clamp01 = (x) => Math.max(0, Math.min(1, x));
export const pct = (x) => `${Math.round(clamp01(x) * 100)}%`;
/** The reply-level band, on the same cutoffs as the token marks: high at FLAG (0.50) or more, mid from MID (0.35). */
export function band(score) {
  if (score === null || score === undefined || !Number.isFinite(score)) return "none";
  if (score < MID) return "low";
  if (score < FLAG) return "mid";
  return "high";
}

// ---- the scan colormap for token readings (display values: the top token equals the reply's score)
// One convention everywhere (highlights, film, charts): a reading at or above FLAG is a strong signal (colour AND a
// solid underline, never colour alone); MID to FLAG is an intermediate signal (pale tint AND a dotted underline);
// below MID is low signal and stays plain. Colours come from a truncated Inferno ramp, so luminance rises with the
// reading and the order survives colour-blindness and grayscale.
export const FLAG = 0.5;
export const MID = 0.35;
const RAMP = [[232, 98, 44], [243, 120, 25], [252, 165, 10], [246, 215, 70]];
/** [r,g,b] on the truncated Inferno ramp, from FLAG (orange-red) to 1.0 (yellow). */
export function hotRGB(v) {
  const t = clamp01((v - FLAG) / (1 - FLAG)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i;
  return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f));
}
export const rgbStr = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
export function tokLevel(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "none";
  return v >= FLAG ? "flag" : v >= MID ? "mid" : "low";
}
export const LEVEL_NAME = { flag: "strong signal", mid: "intermediate signal", low: "low signal", none: "not scored" };
/** "score 0.77": the reply score is a calibrated estimate, shown as a plain number, not a verdict. */
/**
 * A score with `digits` decimals, but a value just under a cutoff never rounds up to it: with 2 digits 0.497 shows as
 * 0.49, with 3 digits 0.4999 shows as 0.499, never 0.50 / 0.500. Used for every displayed score.
 */
export function numN(v, digits = 2) {
  const x = clamp01(v), k = 10 ** digits;
  for (const cut of [FLAG, MID]) if (x < cut && Math.round(x * k) / k >= cut) return (Math.floor(x * k) / k).toFixed(digits);
  return x.toFixed(digits);
}
export const num2 = (v) => numN(v, 2);
export const scoreText = (v) => `score ${num2(v)}`;
/** Paint one token span: classes flag / mid plus the --hl colour. null clears it. */
export function paintTok(span, v) {
  const lvl = tokLevel(v);
  span.classList.toggle("flag", lvl === "flag");
  span.classList.toggle("mid", lvl === "mid");
  if (lvl === "flag") span.style.setProperty("--hl", rgbStr(hotRGB(v)));
  else span.style.removeProperty("--hl");
}

// ---- sheets (native <dialog>: focus trap and Esc for free)
let lastFocus = null;
export function openSheet(id) {
  const d = document.getElementById(`sheet-${id}`);
  if (!d || d.open) return d;
  lastFocus = document.activeElement;
  d.showModal();
  return d;
}
export function closeSheet(id) {
  const d = document.getElementById(`sheet-${id}`);
  if (d && d.open) d.close();
}
export function anySheetOpen() {
  return !!document.querySelector("dialog[open]");
}
document.addEventListener("close", (e) => {
  if (e.target instanceof HTMLDialogElement && lastFocus && document.contains(lastFocus)) {
    try { lastFocus.focus(); } catch { /* ignore */ }
  }
}, true);

/** A promise-based confirm built on the confirm sheet. Resolves true or false. */
export function confirmDialog(text, okLabel = "OK", title = "Are you sure?") {
  const d = document.getElementById("sheet-confirm");
  document.getElementById("confirm-title").textContent = title;
  document.getElementById("confirm-text").textContent = text;
  const ok = document.getElementById("confirm-ok");
  const cancel = document.getElementById("confirm-cancel");
  ok.textContent = okLabel;
  return new Promise((resolve) => {
    let answer = false;
    const done = () => { d.removeEventListener("close", done); ok.onclick = null; cancel.onclick = null; resolve(answer); };
    ok.onclick = () => { answer = true; d.close(); };
    cancel.onclick = () => d.close();
    d.addEventListener("close", done);
    lastFocus = document.activeElement;
    d.showModal();
    cancel.focus();
  });
}

// ---- local storage helpers that never throw
export function getLocal(key, fallback = null) {
  try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch { return fallback; }
}
export function setLocal(key, value) {
  try { localStorage.setItem(key, value); } catch { /* private mode */ }
}
export function getSession(key) {
  try { return sessionStorage.getItem(key); } catch { return null; }
}
export function setSession(key, value) {
  try { sessionStorage.setItem(key, value); } catch { /* private mode */ }
}

/** Simple event hub so screens can react to config changes and navigation. */
const listeners = new Map();
export function on(name, fn) {
  if (!listeners.has(name)) listeners.set(name, new Set());
  listeners.get(name).add(fn);
}
export function emit(name, data) {
  for (const fn of listeners.get(name) || []) fn(data);
}

/** "Recorded 2026-12-11 · Qwen/Qwen3-8B · NDIF (nnsight remote)" from a recording's fields. */
export function recordedLine(rec) {
  if (!rec) return "";
  const model = rec.model || "";
  let backend = (rec.backend || "").replace(model, "").replace(/,\s*$/, "").trim();
  return [rec.recorded ? `Recorded ${rec.recorded}` : "Recorded", model, backend ? `run on ${backend}` : ""].filter(Boolean).join(" · ");
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
