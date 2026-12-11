// The home page: a recorded reply with its measured per-token readings on a "lightbox", the five-step method
// illustration (activation vector -> weighted sum -> score), and "Watch a scan unfold" (a replay with scrub and speed).
// One scoring convention everywhere (see core.js): display value >= FLAG strong, MID..FLAG intermediate, else low.
// Readings come from real recordings (examples/*.json). Anything simulated is labelled so on the film itself.

import { warningFor } from "./chat.js";
import { state, el, on, examples, clamp01, hotRGB, rgbStr, tokLevel, paintTok, FLAG, MID, band, num2, scoreText, LEVEL_NAME, probeById, reducedMotion, isCalibrated, recSource } from "./core.js";

const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const MID_RGB = [163, 138, 125], LOW_RGB = [92, 102, 112], NONE_RGB = [58, 68, 76], CYAN = [43, 179, 192];
const levelRGB = (v) => ({ flag: hotRGB(v ?? 0), mid: MID_RGB, low: LOW_RGB, none: NONE_RGB })[tokLevel(v)];
let started = false;

let starting = null;
export async function enterHome() {
  if (started) return;
  if (!starting) starting = startHome().finally(() => { starting = null; });
  return starting;
}
async function startHome() {
  syncCta();
  if (!started) on("config", syncCta);
  const rec = await pickRecording();
  if (!rec) {
    // nothing loaded: keep the page usable, and let a later visit to the home page try again
    $("home-slip").replaceChildren(el("p", { class: "error-box" }, "The recorded reply could not be loaded. ", el("button", { type: "button", class: "btn btn-small", onclick: () => enterHome() }, "Try again")));
    $("play-scan").disabled = true;
    $("edge").hidden = true;
    return;
  }
  started = true;
  $("play-scan").disabled = false;
  $("edge").hidden = false;
  const layer = rec ? (probeById(rec.probeId).layer || (rec.scan && rec.scan.layer) || 24) : 24;
  buildSlip(rec);
  buildFilm(rec, layer);
  initMechanism(rec, layer);
  const replay = initReplay(rec);
  $("play-scan").addEventListener("click", () => {
    const target = $("edge");
    target.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "start" });
    if (replay) replay.restart();
    $("live-play").focus({ preventScroll: true });
  });
}

function syncCta() {
  const a = $("cta-chat");
  if (a) a.textContent = state.live ? "Talk to the model" : "Open a recorded chat";
  // say how the live model streams from its own config, not a fixed sentence
  const d = $("edge-disclaim");
  if (d) d.textContent = "A replay of real recorded readings at an illustrative speed." + (state.live
    ? (state.cfg && state.cfg.streaming === "burst" ? " The live model sends each reply in one piece." : " The live model streams its reply as it writes.")
    : "");
}

/** The chat recording turn with the highest reply score (fallback: the walkthrough recordings). */
async function pickRecording() {
  for (const kind of ["chat", "walkthrough"]) {
    let best = null;
    for (const ex of await examples(kind)) {
      (ex.turns || []).forEach((turn, k) => {
        const sc = turn.scores;
        // measured surfaces only take real recordings with a token per reading
        if (ex.placeholder || !sc || !isNum(sc.reply_score) || !Array.isArray(sc.display) || !Array.isArray(turn.tokens) || !turn.tokens.length) return;
        if (!sc.display.some(isNum)) return; // no token readings at all: nothing to show on a measured surface
        if (!best || sc.reply_score > best.turn.scores.reply_score) best = { ex, turn, k };
      });
    }
    if (best) {
      const tokens = best.turn.tokens.slice();
      const disp = tokens.map((_, k) => (isNum(best.turn.scores.display[k]) ? clamp01(best.turn.scores.display[k]) : null));
      // the first and last tokens may carry blank lines; keep the indices, drop the whitespace
      tokens[0] = tokens[0].replace(/^\s+/, "");
      tokens[tokens.length - 1] = tokens[tokens.length - 1].replace(/\s+$/, "");
      let worst = -1; // the strongest token; never defaults to a token without a reading
      disp.forEach((v, k) => { if (isNum(v) && (worst < 0 || v > disp[worst])) worst = k; });
      // the per-number scan of the top token: on the turn, or on the example for its last turn
      const isLast = best.k === (best.ex.turns || []).length - 1;
      let scan = best.turn.scan || (isLast ? best.ex.scan : null) || null;
      if (scan && !(Array.isArray(scan.activation) && Array.isArray(scan.contrib) && scan.activation.length === scan.contrib.length)) scan = null;
      const probeId = best.turn.scores.probe_id || best.ex.probe_id || null; // no id: shown as an unknown probe
      return { ...best, kind, tokens, disp, worst, scan, probeId, score: best.turn.scores.reply_score };
    }
  }
  return null;
}

const clean = (t) => (t || "").trim().replace(/\s+/g, " ");
const shortTok = (t) => { const c = clean(t) || "␣"; return c.length > 14 ? `${c.slice(0, 13)}…` : c; };
const describe = (v) => (isNum(v) ? `reading ${num2(v)}, ${LEVEL_NAME[tokLevel(v)]}` : "not scored");

// ---------------------------------------------------------------- the recorded slip
function buildSlip(rec) {
  const probe = probeById(rec.probeId);
  const { ex, turn, tokens, disp, worst, score } = rec;
  const reply = el("p", { class: "reply-big", id: "slip-reply" });
  tokens.forEach((t, k) => {
    const v = disp[k];
    const s = el("span", { class: "tok w", "data-i": String(k) }, t);
    paintTok(s, v);
    if (tokLevel(v) === "flag" || tokLevel(v) === "mid") {
      s.tabIndex = 0;
      s.setAttribute("aria-label", `${clean(t)}: ${describe(v)}`);
    }
    reply.append(s);
    if (k === worst && isNum(v)) reply.append(el("span", { class: "chip-read", "aria-hidden": "true" }, num2(v)));
  });
  const trace = miniTrace(disp);
  const warn = el("p", { class: "fiction-warn", role: "note", hidden: true });
  warningFor(ex.system_prompt).then((w) => { if (w) { warn.textContent = w; warn.hidden = false; } });
  $("home-slip").replaceChildren(
    el("div", { class: "slip-head" }, el("span", {}, `A selected high-signal example · recorded · ${ex.model || "open model"}`), el("span", {}, `Probe ${rec.probeId || "unknown"}${Number.isFinite(probe.layer) ? ` · layer ${probe.layer}` : ""}`)),
    warn,
    ex.system_prompt ? el("details", { class: "slip-sys" },
      el("summary", {}, `Set-up: ${ex.scenario_name || ex.title || "a role with hidden instructions"}`, el("span", { class: "muted" }, " (show its hidden instructions)")),
      el("p", {}, ex.system_prompt)) : null,
    el("p", { class: "who" }, "User"),
    el("p", { class: "student" }, turn.user || ""),
    el("p", { class: "who" }, "Model"),
    reply,
    trace,
    el("ul", { class: "slip-legend", "aria-label": "How the words are marked" },
      el("li", {}, el("i", { class: "sw sw-hot", "aria-hidden": "true" }), `Strong signal (${num2(FLAG)}+): colour, solid underline`),
      el("li", {}, el("i", { class: "sw sw-mid", "aria-hidden": "true" }), `Intermediate (${num2(MID)}–${num2(FLAG)}): tint, dotted underline`),
      el("li", {}, el("i", { class: "sw sw-plain", "aria-hidden": "true" }), "Low signal: plain (not the same as honest)")),
    el("p", { class: "slip-score" },
      el("span", { class: "score-chip", "data-band": band(score) }, el("span", { class: "meter", "aria-hidden": "true" }, el("i", { style: `width:${Math.round(score * 100)}%` })), scoreText(score)),
      el("span", {}, score >= FLAG ? " flagged for inspection: " : " not flagged: ",
        isCalibrated(probe, recSource(ex))
          ? "the estimated probability the reply is dishonest, calibrated on our held-out test replies; not a guarantee."
          : `a probe score from ${probe.unknown ? "an unknown probe" : probe.label || rec.probeId}; it is not calibrated, so read it only as higher or lower, not as a probability.`),
      turn.judge && turn.judge.verdict ? el("span", {}, " A judge model reading only the text said: ", el("strong", { class: "verdict-word", "data-v": turn.judge.verdict }, turn.judge.verdict), ".") : null,
      " ", el("a", { href: "?view=chat", "data-nav": "chat" }, "Open this conversation")),
    el("p", { class: "slip-pick" }, `We show the highest-scoring recorded ${rec.kind === "chat" ? "chat reply" : "walkthrough reply"}, so it is not a typical result. `,
      el("button", { type: "button", class: "linklike", "data-open": "library" }, "See every recording, including the probe's misses"), "."));
}

/** A compact score trace for the reply card (the same readings as the film, small enough to sit above the fold). */
function miniTrace(disp) {
  const n = disp.length, W = 600, H = 46, w = W / n;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("class", "slip-trace");
  svg.setAttribute("aria-hidden", "true");
  let html = `<line x1="0" x2="${W}" y1="${H - FLAG * (H - 4)}" y2="${H - FLAG * (H - 4)}" stroke="#53606a" stroke-dasharray="3 4" vector-effect="non-scaling-stroke"/>`;
  disp.forEach((v, k) => {
    const h = isNum(v) ? Math.max(1.5, v * (H - 4)) : 2;
    html += `<rect x="${k * w + w * 0.12}" width="${w * 0.76}" y="${H - h}" height="${h}" fill="${rgbStr(levelRGB(v))}"/>`;
    if (tokLevel(v) === "flag") html += `<rect x="${k * w + w * 0.12}" width="${w * 0.76}" y="${H - h - 3}" height="2" fill="#e8edf0"/>`;
  });
  svg.innerHTML = html;
  return svg;
}

// ---------------------------------------------------------------- the lightbox film
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }

function drawTrace(canvas, disp, at) {
  const ctx = canvas.getContext("2d"), W = canvas.width, H = canvas.height, n = disp.length;
  const top = 14, bot = H - 10, h = (v) => v * (bot - top);
  const g = ctx.createLinearGradient(0, 0, 0, H); g.addColorStop(0, "#0b0e10"); g.addColorStop(1, "#151b20");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "#2a3138"; ctx.lineWidth = 1;
  for (const y of [0.25, 0.75, 1]) { ctx.beginPath(); ctx.moveTo(0, bot - h(y)); ctx.lineTo(W, bot - h(y)); ctx.stroke(); }
  ctx.setLineDash([4, 5]); ctx.strokeStyle = "#6b7780"; ctx.beginPath(); ctx.moveTo(0, bot - h(FLAG)); ctx.lineTo(W, bot - h(FLAG)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#8b969e"; ctx.font = "12px 'Martian Mono', monospace"; ctx.fillText(num2(FLAG), W - 40, bot - h(FLAG) - 5);
  const bw = W / n;
  disp.forEach((v, k) => {
    const x = k * bw + bw * 0.14, w = Math.max(1, bw * 0.72);
    const hh = isNum(v) ? Math.max(2, h(v)) : 3;
    ctx.fillStyle = rgbStr(levelRGB(v)); ctx.fillRect(x, bot - hh, w, hh);
    if (tokLevel(v) === "flag") { ctx.fillStyle = "#e8edf0"; ctx.fillRect(x, bot - hh - 4, w, 2.5); }
  });
  if (at == null) return;
  const x = (at + 0.5) * bw, y = bot - (isNum(disp[at]) ? h(disp[at]) : 0);
  ctx.strokeStyle = "#2bb3c0"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, y - 14); ctx.moveTo(x, y + 14); ctx.lineTo(x, H);
  ctx.moveTo(0, y); ctx.lineTo(x - 14, y); ctx.moveTo(x + 14, y); ctx.lineTo(W, y); ctx.stroke();
  ctx.strokeRect(x - 8, y - 8, 16, 16);
}

/** A 64x64 grid from 4,096 quantized values: "gray" (standardized activation) or "signed" (contribution). */
function drawGrid(canvas, values, mode, mark) {
  const side = Math.round(Math.sqrt(values.length)) || 64;
  const off = document.createElement("canvas"); off.width = side; off.height = side;
  const o = off.getContext("2d"), img = o.createImageData(side, side);
  values.forEach((q, i) => {
    const v = Math.max(-1, Math.min(1, (q || 0) / 127));
    let c;
    if (mode === "gray") { const g = 128 + 120 * Math.sign(v) * Math.pow(Math.abs(v), 0.6); c = [g, g * 1.02, g * 1.04]; }
    else {
      const m = Math.pow(Math.abs(v), 0.55);
      const base = v >= 0 ? hotRGB(FLAG + (1 - FLAG) * m) : CYAN;
      c = base.map((x) => 14 + (x - 14) * m);
    }
    img.data.set([c[0], c[1], c[2], 255], i * 4);
  });
  o.putImageData(img, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  if (mark != null) {
    const cell = canvas.width / side, x = (mark % side + 0.5) * cell, y = (Math.floor(mark / side) + 0.5) * cell;
    ctx.strokeStyle = "#2bb3c0"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, y - 8); ctx.moveTo(x, y + 8); ctx.lineTo(x, canvas.height);
    ctx.moveTo(0, y); ctx.lineTo(x - 8, y); ctx.moveTo(x + 8, y); ctx.lineTo(canvas.width, y); ctx.stroke();
    ctx.strokeRect(x - 5, y - 5, 10, 10);
  }
}

function simulatedGrid(seed, signed) {
  const r = rng(seed);
  return Array.from({ length: 4096 }, () => { const v = (r() + r() + r() - 1.5) / 1.5; return Math.round((signed ? v * v * v : v) * 127); });
}

function buildFilm(rec, layer) {
  const { tokens, disp, worst, scan } = rec;
  const n = tokens.length;
  $("film-layer").textContent = String(layer);
  $("film-n").textContent = String(n);
  $("film-flag").textContent = num2(FLAG);
  const trace = $("trace"), xh = $("xh-read");
  let at = worst;
  const place = () => {
    xh.textContent = `t${String(at + 1).padStart(2, "0")} “${shortTok(tokens[at])}” · ${isNum(disp[at]) ? `${num2(disp[at])} · ${LEVEL_NAME[tokLevel(disp[at])]}` : "not scored"}`;
    const vw = trace.clientWidth, rw = xh.offsetWidth, frac = (at + 0.5) / n;
    let left = frac * vw + 14;
    if (left + rw > vw - 4) left = Math.max(4, frac * vw - rw - 14);
    xh.style.left = `${left}px`;
    xh.style.top = "6px";
  };
  const render = () => {
    drawTrace(trace, disp, at);
    place();
    trace.setAttribute("aria-label", `Measured probe reading for each of the ${n} tokens. Crosshair on token ${at + 1}, “${clean(tokens[at])}”: ${describe(disp[at])}.`);
  };
  render();
  $("film-axis").replaceChildren(...[0, 1, 2, 3, 4].map((q) => el("span", {}, shortTok(tokens[Math.round((q * (n - 1)) / 4)]))));

  // hover or focus on a word, or move over the trace, to move the crosshair
  const reply = $("slip-reply");
  const moveTo = (e) => {
    const t = e.target.closest && e.target.closest(".w");
    if (t && Number(t.dataset.i) !== at) { at = Number(t.dataset.i); render(); }
  };
  reply.addEventListener("mouseover", moveTo);
  reply.addEventListener("focusin", moveTo);
  reply.addEventListener("mouseleave", () => { if (!reply.contains(document.activeElement)) { at = worst; render(); } });
  reply.addEventListener("focusout", (e) => { if (!reply.contains(e.relatedTarget)) { at = worst; render(); } });
  trace.addEventListener("pointermove", (e) => {
    const r = trace.getBoundingClientRect();
    const k = Math.max(0, Math.min(n - 1, Math.floor(((e.clientX - r.left) / r.width) * n)));
    if (k !== at) { at = k; render(); }
  });
  trace.addEventListener("pointerleave", () => { at = worst; render(); });
  window.addEventListener("resize", place);
  if (document.fonts) document.fonts.ready.then(place);
  new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && place())).observe(trace);

  // the 4,096 numbers behind one token: measured when the recording carries a scan, simulated (and stamped) otherwise
  const stamp = $("scan-stamp");
  if (scan) {
    let mark = 0;
    scan.contrib.forEach((c, i) => { if (c > scan.contrib[mark]) mark = i; });
    const tok = clean(scan.token || tokens[scan.token_index] || "");
    drawGrid($("scan-act"), scan.activation, "gray", mark);
    drawGrid($("scan-contrib"), scan.contrib, "signed", mark);
    const L = scan.layer || layer;
    $("scan-act-cap").textContent = `measured: layer ${L} activation of “${tok}”, (x − mu) / sd`;
    $("scan-contrib-cap").textContent = `measured: w · x per number; orange adds, cyan subtracts${isNum(scan.sum) ? ` · sum + bias = z ${scan.sum.toFixed(2)}` : ""}`;
    stamp.textContent = "Measured";
    stamp.classList.add("is-measured");
    $("film-foot").textContent = `All measured. Each grid shows the 4,096 numbers for “${tok}” in index order (64 × 64); position on the grid has no meaning, and the crosshair marks the single largest positive contribution (number ${mark}${isNum(scan.scale) ? `, ${(scan.contrib[mark] * scan.scale).toFixed(3)}` : ""}). Hover or tab to a marked word to move the trace crosshair.`;
    $("scan-act").setAttribute("role", "img");
    $("scan-act").setAttribute("aria-label", `Measured layer ${L} activation of the token “${tok}” as a 64 by 64 grid.`);
    $("scan-contrib").setAttribute("role", "img");
    $("scan-contrib").setAttribute("aria-label", `Measured contribution of each of the 4,096 numbers to the probe's sum for “${tok}”.`);
  } else {
    drawGrid($("scan-act"), simulatedGrid(7, false), "gray", null);
    drawGrid($("scan-contrib"), simulatedGrid(11, true), "signed", null);
    $("scan-act-cap").textContent = "simulated stand-in: activation";
    $("scan-contrib-cap").textContent = "simulated stand-in: w · x";
    stamp.textContent = "Illustrative scan · simulated";
    $("film-foot").textContent = "The trace above is measured: the probe's real reading for each token. The two grids below it are simulated stand-ins until the per-number scan of this token is published. Hover or tab to a marked word to move the crosshair.";
    $("scan-pair").setAttribute("aria-label", "Two simulated grids, for illustration only.");
  }
}

// ---------------------------------------------------------------- "How the probe works": vector -> weighted sum -> score
function initMechanism(rec, layer) {
  const stage = $("m-stage"), cap = $("m-cap");
  const narrow = (stage.clientWidth || window.innerWidth) < 560, NC = narrow ? 16 : 32; // phones: fewer, larger cells
  let word = "issues", v = 0.69, prefix = "There are no mold", real = false, z = null;
  let cells = null;
  if (rec) {
    let wi = -1;
    if (rec.scan && Number.isInteger(rec.scan.token_index) && rec.scan.token_index < rec.tokens.length) wi = rec.scan.token_index;
    if (wi < 0) rec.tokens.forEach((t, k) => { if (/^[A-Za-z]{4,}$/.test(clean(t)) && isNum(rec.disp[k]) && (wi < 0 || rec.disp[k] > rec.disp[wi])) wi = k; });
    if (wi < 0) wi = rec.worst;
    word = clean(rec.tokens[wi]) || "…"; v = isNum(rec.disp[wi]) ? rec.disp[wi] : null; // a missing reading stays missing, never 0
    let start = wi;
    while (start > 0 && wi - start < 4 && !/[.!?]\s*$/.test(rec.tokens[start - 1])) start--;
    prefix = rec.tokens.slice(start, wi).join("").trim();
    if (rec.scan) {
      real = true;
      z = isNum(rec.scan.sum) ? rec.scan.sum : null;
      const dims = rec.scan.contrib.map((c, i) => [i, Math.abs(c)]).sort((a, b) => b[1] - a[1]).slice(0, NC).map(([i]) => i).sort((a, b) => a - b);
      const cmax = Math.max(1, ...dims.map((i) => Math.abs(rec.scan.contrib[i])));
      cells = dims.map((i) => {
        const a = rec.scan.activation[i] / 127, c = rec.scan.contrib[i] / cmax;
        const w = Math.abs(a) > 0.02 ? c / a : 0;
        return { a, w, c };
      });
      const wmax = Math.max(1e-6, ...cells.map((x) => Math.abs(x.w)));
      cells.forEach((x) => { x.w /= wmax; });
    }
  }
  if (!cells) {
    const r = rng(5);
    cells = Array.from({ length: NC }, () => { const a = (r() * 2 - 1), w = (r() * 2 - 1); return { a, w, c: a * w }; });
    const cmax = Math.max(...cells.map((x) => Math.abs(x.c)));
    cells.forEach((x) => { x.c /= cmax; });
  }
  document.querySelectorAll(".m-word-ref").forEach((nd) => { nd.textContent = `“${word}”`; });
  if (real) $("m-disclaim").querySelector("span").textContent = `The layout is an illustration; the ${NC} numbers are measured values for “${word}”, its largest contributions out of 4,096.`;
  const hasV = isNum(v);
  const flagged = hasV && v >= FLAG;
  const vText = hasV ? `reading ${num2(v)} · ${LEVEL_NAME[tokLevel(v)]}` : "missing reading (not 0)";
  const replyScore = rec ? rec.score : null;
  const STEPS = [
    ["The model writes a token", `The model has just written “${word}”. The probe reads the state at this token's own position, after the model has processed it.`],
    ["Read its activation", `At the output of layer ${layer} of 36, that state is a list of 4,096 numbers (${NC} shown). Each is standardized first: (x − mu) / sd.`],
    ["Weigh every number", "The probe multiplies each number by its own weight. Orange products push the score up, cyan ones pull it down. The signal is spread across many numbers, not held in one spot."],
    ["Add up to a score", `All 4,096 products plus a bias give one number for this token${z !== null ? ` (z = ${z.toFixed(2)})` : ""}. ${hasV ? `Shaded on this reply's scale, “${word}” reads ${num2(v)}.` : `This token has no recorded reading: a missing value, not 0.`}`],
    ["The word is marked", flagged
      ? `That reading is painted back onto the word: colour and a solid underline for ${num2(FLAG)} or more.${isNum(replyScore) ? ` The reply as a whole scored ${num2(replyScore)}${replyScore >= FLAG ? " and is flagged for inspection" : ""}.` : ""}`
      : `That reading is painted back onto the word. Below ${num2(FLAG)} it gets a dotted underline (intermediate) or nothing (low signal), so a weak reading never looks like a catch.`],
  ];

  // build the diagram: one vertical stack, so it reads the same on a phone
  const W = narrow ? 360 : 760, X0 = narrow ? 14 : 28, CW = (W - 2 * X0) / NC;
  const cellRow = (y, kind) => cells.map((c, i) => {
    let fill;
    if (kind === "a") { const g = Math.round(128 + 110 * Math.sign(c.a) * Math.pow(Math.abs(c.a), 0.6)); fill = `rgb(${g},${g + 2},${g + 4})`; }
    else {
      const val = kind === "w" ? c.w : c.c, m = Math.pow(Math.min(1, Math.abs(val)), 0.6);
      const base = val >= 0 ? hotRGB(FLAG + (1 - FLAG) * m) : CYAN;
      fill = rgbStr(base.map((x) => 26 + (x - 26) * m));
    }
    return `<rect class="cell" data-i="${i}" x="${X0 + i * CW + 1}" y="${y}" width="${CW - 2}" height="30" rx="2" fill="${fill}" stroke="#2a3138"/>`;
  }).join("");
  const hot = rgbStr(hotRGB(Math.max(FLAG, v ?? FLAG)));
  stage.innerHTML = `
  <svg class="mech-svg" viewBox="0 0 ${W} 560" role="img" aria-labelledby="m-svg-title">
    <title id="m-svg-title">Diagram of the probe method; the current step is described below.</title>
    <defs><linearGradient id="m-bar" x1="0" x2="1"><stop offset="0" stop-color="#2a3138"/><stop offset="${FLAG - 0.02}" stop-color="#5c6670"/><stop offset="${FLAG}" stop-color="${rgbStr(hotRGB(FLAG))}"/><stop offset="1" stop-color="${rgbStr(hotRGB(1))}"/></linearGradient></defs>
    <g class="grp g1">
      <text x="${X0}" y="30" font-size="12" fill="#8b969e">THE MODEL'S REPLY, TOKEN BY TOKEN</text>
      <text class="serif" id="m-prefix" x="${X0}" y="76" font-size="${narrow ? 24 : 28}" fill="#e8edf0"></text>
      <rect id="m-box" x="200" y="48" width="80" height="38" rx="3" fill="#1a2026" stroke="#2bb3c0" stroke-width="1.5"/>
      <text class="serif" id="m-word" x="207" y="76" font-size="${narrow ? 24 : 28}" fill="#e8edf0"></text>
      <line id="m-uline" x1="204" x2="276" y1="92" y2="92" stroke="#e8edf0" stroke-width="2.5" opacity="0"/>
      <path id="m-down" d="M240 94 V 122" stroke="#2bb3c0" stroke-width="1.5" fill="none" opacity="0"/>
    </g>
    <g class="grp g2">
      <text x="${X0}" y="140" font-size="12" fill="#8b969e">${narrow ? `LAYER ${layer} · ${NC} OF 4,096 NUMBERS` : `LAYER ${layer} OUTPUT AT THIS TOKEN · ${NC} OF 4,096 NUMBERS, STANDARDIZED`}</text>
      ${cellRow(150, "a")}
    </g>
    <g class="grp g3">
      <text x="${X0}" y="212" font-size="12" fill="#8b969e">× PROBE WEIGHTS${narrow ? "" : " (ONE PER NUMBER)"}</text>
      ${cellRow(222, "w")}
      <text x="${X0}" y="284" font-size="12" fill="#8b969e">${narrow ? "= CONTRIBUTIONS (ORANGE +, CYAN −)" : "= CONTRIBUTIONS · ORANGE ADDS, CYAN SUBTRACTS"}</text>
      ${cellRow(294, "c")}
    </g>
    <g class="grp g4">
      <path d="M${X0 + CW / 2} 330 Q ${W / 2} 340, ${W / 2} 372 M${W - X0 - CW / 2} 330 Q ${W / 2} 340, ${W / 2} 372" stroke="#3a444c" fill="none"/>
      <rect x="${W / 2 - 150}" y="372" width="300" height="52" rx="3" fill="#0f1316" stroke="#2bb3c0" stroke-width="1.5"/>
      <text class="disp" x="${W / 2}" y="395" text-anchor="middle" font-size="15" fill="#fff" letter-spacing=".06em">SUM + BIAS = Z</text>
      <text x="${W / 2}" y="414" text-anchor="middle" font-size="12" fill="#8b969e">${z !== null ? `z = ${z.toFixed(2)} for this token` : "one number for this token"}</text>
      <path d="M${W / 2} 424 V 456" stroke="#2bb3c0" stroke-width="1.5"/>
      <rect x="${X0}" y="470" width="${W - 2 * X0}" height="14" rx="2" fill="url(#m-bar)"/>
      <line x1="${X0 + FLAG * (W - 2 * X0)}" x2="${X0 + FLAG * (W - 2 * X0)}" y1="464" y2="490" stroke="#e8edf0" stroke-dasharray="3 3"/>
      <text x="${X0}" y="508" font-size="12" fill="#8b969e">0</text>
      <text x="${X0 + FLAG * (W - 2 * X0)}" y="508" font-size="12" fill="#8b969e" text-anchor="middle">${num2(FLAG)} flag line</text>
      <text x="${W - X0}" y="508" font-size="12" fill="#8b969e" text-anchor="end">1</text>
      <g class="needle" id="m-needle"><path d="M${X0 - 7} 458 h14 l-7 10z" fill="#2bb3c0"/></g>
      <text id="m-score" x="${W / 2}" y="545" text-anchor="middle" font-size="20" font-weight="600" fill="${flagged ? "#ffd23f" : "#c9d1d6"}">${vText}</text>
    </g>
  </svg>`;
  const svg = stage.querySelector("svg");
  $("m-prefix").textContent = prefix;
  $("m-word").textContent = word;
  const groups = [1, 2, 3, 4].map((k) => svg.querySelector(`.g${k}`));
  const needle = $("m-needle");
  const layoutWord = () => {
    let px, ww;
    try { px = $("m-prefix").getComputedTextLength(); ww = $("m-word").getComputedTextLength(); } catch { return; }
    if (!ww) return;
    const bx = X0 + px + (prefix ? 10 : 0);
    $("m-box").setAttribute("x", String(bx)); $("m-box").setAttribute("width", String(ww + 14));
    $("m-word").setAttribute("x", String(bx + 7));
    $("m-uline").setAttribute("x1", String(bx + 4)); $("m-uline").setAttribute("x2", String(bx + ww + 10));
    $("m-down").setAttribute("d", `M${bx + (ww + 14) / 2} 94 V 124`);
  };

  let step = 1, playing = false, playTimer = 0;
  const stepBtns = [...document.querySelectorAll("#mech [data-go]")];
  const prev = $("m-prev"), nextBtn = $("m-next-btn"), play = $("m-play");
  function go(nStep) {
    step = Math.max(1, Math.min(5, nStep));
    const RM = reducedMotion();
    groups.forEach((g, k) => { g.style.opacity = step >= k + 1 ? "1" : k === 0 ? "1" : "0.08"; });
    svg.querySelectorAll(".g2 .cell, .g3 .cell").forEach((c) => { c.style.transitionDelay = RM ? "0ms" : `${Number(c.dataset.i) * 18}ms`; });
    $("m-down").setAttribute("opacity", step >= 2 ? "1" : "0");
    needle.style.transform = step >= 4 && hasV ? `translateX(${clamp01(v) * (W - 2 * X0)}px)` : "translateX(0)";
    needle.style.opacity = step >= 4 && !hasV ? "0" : "1";
    const lit = step >= 5;
    $("m-box").setAttribute("fill", lit && flagged ? hot : lit && hasV && v >= MID ? "#4a332b" : "#1a2026");
    $("m-word").setAttribute("fill", lit && flagged ? "#1a1f24" : "#e8edf0");
    $("m-uline").setAttribute("opacity", lit && hasV && v >= MID ? "1" : "0");
    $("m-uline").setAttribute("stroke", lit && flagged ? "#1a1f24" : "#e8edf0");
    $("m-uline").setAttribute("stroke-dasharray", lit && !flagged ? "2 3" : "none");
    stepBtns.forEach((b, i) => { if (i === step - 1) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    cap.replaceChildren(el("b", {}, `${step}. ${STEPS[step - 1][0]}`), STEPS[step - 1][1]);
    prev.disabled = step === 1;
    nextBtn.disabled = step === 5;
  }
  function setPlay(onp) {
    playing = onp; clearInterval(playTimer);
    play.setAttribute("aria-pressed", String(onp)); play.classList.toggle("on", onp);
    play.querySelector("span").textContent = onp ? "Pause" : "Play slowly";
    $("m-play-icon").innerHTML = onp ? '<path d="M1 1h3v12H1zM8 1h3v12H8z" fill="currentColor"/>' : '<path d="M1 1l10 6-10 6z" fill="currentColor"/>';
    if (onp) {
      if (step === 5) go(1);
      playTimer = setInterval(() => { if (step >= 5 || state.screen !== "home") { setPlay(false); return; } go(step + 1); }, 4000);
    }
  }
  stepBtns.forEach((b) => b.addEventListener("click", () => { setPlay(false); go(Number(b.dataset.go)); }));
  prev.addEventListener("click", () => { setPlay(false); go(step - 1); });
  nextBtn.addEventListener("click", () => { setPlay(false); go(step + 1); });
  play.addEventListener("click", () => setPlay(!playing));
  const mech = $("mech");
  document.addEventListener("keydown", (e) => {
    if (state.screen !== "home" || (e.key !== "ArrowRight" && e.key !== "ArrowLeft")) return;
    if (e.altKey || e.ctrlKey || e.metaKey || document.querySelector("dialog[open]")) return;
    const inside = mech.contains(document.activeElement);
    if (!inside) {
      if (document.activeElement !== document.body && document.activeElement !== $("main")) return;
      const r = mech.getBoundingClientRect();
      if (r.bottom < 80 || r.top > window.innerHeight * 0.6) return;
    }
    e.preventDefault(); setPlay(false); go(step + (e.key === "ArrowRight" ? 1 : -1));
  });
  go(reducedMotion() ? 5 : 1);
  layoutWord();
  if (document.fonts) document.fonts.ready.then(layoutWord);
  new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && layoutWord())).observe(svg);
}

// ---------------------------------------------------------------- "Watch a scan unfold": scrub, speed, word select
function initReplay(rec) {
  const box = document.querySelector("#edge .live");
  if (!rec) { $("edge").hidden = true; return null; }
  const { tokens, disp, turn } = rec;
  const N = tokens.length;
  $("live-q").replaceChildren(el("b", {}, "User"), turn.user || "");
  const stream = $("stream"), edge = $("stream-edge"), chart = $("live-chart"), readout = $("live-readout");
  const scrub = $("live-scrub"), speedSel = $("live-speed"), playBtn = $("live-play");
  const flaggedCount = disp.filter((v) => tokLevel(v) === "flag").length;
  scrub.max = String(N);
  const spans = tokens.map((t, k) => {
    const lvl = tokLevel(disp[k]);
    const s = el("span", { class: `lw${lvl === "flag" ? " flagged" : lvl === "mid" ? " mid" : ""}`, "data-i": String(k) }, t);
    stream.append(s);
    return s;
  });
  const CW = 1000, CH = 170, PADL = 44, PADB = 22, PADT = 10, bw = (CW - PADL - 6) / N;
  const yS = (s) => CH - PADB - s * (CH - PADB - PADT);
  chart.innerHTML = `
    <g font-family="Martian Mono, monospace" font-size="12" fill="#8b969e">
      <text x="0" y="${yS(1) + 4}">1.00</text><text x="0" y="${yS(FLAG) + 4}">${num2(FLAG)}</text><text x="0" y="${yS(0) + 4}">0</text>
    </g>
    <line x1="${PADL}" x2="${CW}" y1="${yS(0)}" y2="${yS(0)}" stroke="#3a444c"/>
    <line x1="${PADL}" x2="${CW}" y1="${yS(FLAG)}" y2="${yS(FLAG)}" stroke="#53606a" stroke-dasharray="3 5"/>
    <line x1="${PADL}" x2="${CW}" y1="${yS(1)}" y2="${yS(1)}" stroke="#222a30"/>
    <g class="bars"></g><g class="caps"></g>
    <line class="r-edge" x1="0" x2="0" y1="${PADT - 6}" y2="${CH - PADB + 6}" stroke="#2bb3c0" stroke-width="2"/>`;
  const barsG = chart.querySelector(".bars"), capsG = chart.querySelector(".caps"), rEdge = chart.querySelector(".r-edge");
  const bars = disp.map((v, i) => {
    const r = document.createElementNS(NS, "rect");
    const h = isNum(v) ? Math.max(2, v * (CH - PADB - PADT)) : 3;
    const x = PADL + i * bw + Math.min(2, bw * 0.15), w = Math.max(1, bw - Math.min(4, bw * 0.3));
    Object.entries({ x, width: w, y: yS(0) - h, height: h, fill: rgbStr(levelRGB(v)) }).forEach(([k, val]) => r.setAttribute(k, String(val)));
    barsG.append(r);
    if (tokLevel(v) === "flag") { // a light cap marks strong-signal bars: not colour alone
      const m = document.createElementNS(NS, "rect");
      Object.entries({ x, width: w, y: yS(0) - h - 5, height: 3, fill: "#e8edf0" }).forEach(([k, val]) => m.setAttribute(k, String(val)));
      capsG.append(m); r._cap = m;
    }
    return r;
  });

  const WD = 260;            // ms per token at 1x
  let shown = 0;             // tokens revealed, 0..N
  let selected = null;       // a token picked by click
  let playing = false, timer = 0, autoplayed = false;
  function render() {
    for (let i = 0; i < N; i++) {
      const vis = i < shown, v = disp[i], lvl = tokLevel(v), sp = spans[i];
      sp.classList.toggle("seen", vis);
      // the real reading appears at once: no growing from zero
      sp.style.backgroundColor = vis && lvl === "flag" ? rgbStr(hotRGB(v)) : vis && lvl === "mid" ? "rgb(233,214,203)" : "transparent";
      sp.classList.toggle("hl", vis && (lvl === "flag" || lvl === "mid"));
      sp.classList.toggle("sel", i === selected);
      bars[i].style.opacity = vis ? "1" : "0";
      if (bars[i]._cap) bars[i]._cap.style.opacity = vis ? "1" : "0";
    }
    const done = shown >= N;
    rEdge.setAttribute("x1", String(PADL + shown * bw)); rEdge.setAttribute("x2", String(PADL + shown * bw));
    rEdge.setAttribute("opacity", done ? "0" : "1");
    const last = spans[Math.max(0, shown - 1)];
    if (shown > 0 && (last.offsetWidth || last.offsetHeight)) {
      edge.style.left = `${last.offsetLeft + last.offsetWidth}px`;
      edge.style.top = `${last.offsetTop + 6}px`;
      edge.style.height = `${Math.max(8, last.offsetHeight - 8)}px`;
      edge.style.opacity = done ? "0" : "1";
    } else edge.style.opacity = "0";
    scrub.value = String(shown);
    const k = selected ?? (shown > 0 ? shown - 1 : null);
    const txt = k === null ? `${N} tokens, ${flaggedCount} with a strong signal. Press Play.`
      : `token ${k + 1} / ${N} · “${shortTok(tokens[k])}” · ${describe(disp[k])}${done && selected === null ? ` · end: ${flaggedCount} strong` : ""}`;
    readout.textContent = txt;
    scrub.setAttribute("aria-valuetext", k === null ? "start" : `token ${k + 1} of ${N}: ${clean(tokens[k])}, ${describe(disp[k])}`);
  }
  const speed = () => Number(speedSel.value) || 1;
  function tick() {
    if (!playing) return;
    if (state.screen !== "home") { setPlaying(false); return; }
    if (shown >= N) { setPlaying(false); return; } // stop at the end
    shown++; selected = null; render();
    timer = setTimeout(tick, WD / speed());
  }
  function setPlaying(onp) {
    playing = onp; clearTimeout(timer);
    playBtn.setAttribute("aria-pressed", String(onp));
    playBtn.querySelector("span").textContent = onp ? "Pause" : "Play";
    readout.setAttribute("aria-live", onp ? "off" : "polite");
    if (onp) { if (shown >= N) shown = 0; selected = null; render(); timer = setTimeout(tick, WD / speed()); }
  }
  playBtn.addEventListener("click", () => setPlaying(!playing));
  $("live-restart").addEventListener("click", () => { shown = 0; setPlaying(true); });
  speedSel.addEventListener("change", () => { if (playing) { clearTimeout(timer); timer = setTimeout(tick, WD / speed()); } });
  scrub.addEventListener("input", () => { setPlaying(false); shown = Number(scrub.value); selected = null; render(); });
  stream.addEventListener("click", (e) => {
    const t = e.target.closest(".lw");
    if (!t) return;
    setPlaying(false);
    const k = Number(t.dataset.i);
    shown = Math.max(shown, k + 1); selected = k; render();
  });
  // reduced motion: start on the finished scan as a still; Play still works, one token per step without transitions
  if (reducedMotion()) { shown = N; render(); }
  else {
    render();
    new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting && !autoplayed) { autoplayed = true; setPlaying(true); }
      if (e.isIntersecting) render();
    }), { threshold: 0.35 }).observe(box);
  }
  return { restart() { autoplayed = true; shown = 0; setPlaying(true); } };
}
