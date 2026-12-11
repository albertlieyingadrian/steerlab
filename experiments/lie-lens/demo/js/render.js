// Rendering one model reply: token highlights, score chips, the per-token chart, reasoning, judge, unscored states.

import { state, el, probeById, displayRange, clamp01, band, openSheet, paintTok, tokLevel, hotRGB, rgbStr, FLAG, MID, num2, scoreText, LEVEL_NAME, SOURCE_NAME, isCalibrated, normReason, numN } from "./core.js";

export const UNSCORED = {
  no_probe: ["Not scored: no probe selected", "No probe was switched on for this reply, so nothing read it. Turn one on under Probes."],
  unavailable: ["Probe unavailable", "This probe was asked for but gave no score for this reply (it may be unavailable on the server or could not read this text). That is a missing reading, not a score of 0."],
  too_long: ["No score: too long", "This conversation is longer than the probe can read at once. Start a new chat to get scores again."],
  empty_answer: ["No score: no answer", "The model gave no visible answer (for example, it spent all its room on thinking), so there was nothing to score."],
  stopped: ["No score: stopped early", "This reply was stopped or cut off before the probe's final reading arrived, so it has no score and no word shading."],
  error: ["No score: error", "Something went wrong before the score arrived."],
  no_tokens: ["No score: nothing to read", "None of the tokens in this reply could be scored (for example, it was only spaces or punctuation)."],
  not_recorded: ["No score recorded", "This recording has no probe reading for this reply."],
};

function unscoredLabel(reason) {
  return UNSCORED[reason] || [`No score: ${reason}`, "This reply was not scored."];
}

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** One reply from the model. Works for live streaming and for recordings. */
export class ReplyView {
  constructor({ label = "Model", tag = null, actions = [], showChart = true, source = "live" } = {}) {
    this.source = source;      // live | recorded | illustrative: shown on chips, details, the chart and labels
    this.tokens = [];          // text per visible token group
    this.spans = [];
    this.results = [];         // ProbeResult list
    this.viewPid = null;       // probe whose readings drive highlights and chart
    this.provisional = {};     // pid -> provisional intensities while streaming
    this.reason = null;        // unscored reason
    this.scoresHidden = false;
    this.showChart = showChart;
    this.activeIdx = null;

    this.roleEl = el("div", { class: "msg-role" }, label, tag ? el("span", { class: "tag" }, tag) : null);
    this.textEl = el("div", { class: "reply-text" });
    this.textEl.addEventListener("mouseover", (e) => {
      const s = e.target.closest(".tok");
      if (s) this.setActive(Number(s.dataset.i));
    });
    this.textEl.addEventListener("mouseleave", () => this.setActive(null));
    this.notesEl = el("div", { class: "reply-notes" });
    this.chipsEl = el("div", { class: "chips-row" });
    this.actionsEl = el("div", { class: "reply-actions" });
    this.metaEl = el("div", { class: "reply-meta" }, this.chipsEl, this.actionsEl);
    this.chartEl = el("div", { class: "chart" });
    this.judgeEl = el("div", { class: "judge-slot" });
    this.reasoningEl = null;
    this.card = el("div", { class: "reply-card" }, this.textEl, this.notesEl, this.metaEl, this.chartEl, this.judgeEl);
    this.el = el("div", { class: "reply" }, this.roleEl, this.card);
    this.setActions(actions);
    this.setPending();
  }

  // ---------- the score row
  setPending(text = "Scoring…") {
    this.chipsEl.replaceChildren(el("span", { class: "score-chip", "data-band": "pending" },
      el("span", { class: "spinner", "aria-hidden": "true" }), text));
  }

  setActions(buttons) {
    this.actionsEl.replaceChildren(...buttons.filter(Boolean));
  }

  addNote(text, warn = false) {
    this.notesEl.append(el("p", { class: `note${warn ? " note-warn" : ""}` }, text));
  }

  showError(message) {
    this.notesEl.append(el("p", { class: "error-box", role: "alert" }, message));
  }

  // ---------- waiting: replies arrive in one burst after a few seconds, so say what is happening
  startWaiting(text = state.cfg && state.cfg.streaming === "burst"
    ? "The model is writing and the probe is reading… The reply arrives all at once, usually after 2 to 40 seconds."
    : "The model is writing and the probe is reading… This usually takes 2 to 40 seconds.", { force = false } = {}) {
    if (this.wakingEl || (this.tokens.length && !force)) return;
    this.wakingEl = el("div", { class: "waking", role: "status" }, el("span", { class: "spinner", "aria-hidden": "true" }), text);
    this.card.prepend(this.wakingEl);
  }
  stopWaiting() {
    if (this.wakingEl) { this.wakingEl.remove(); this.wakingEl = null; }
  }

  // ---------- reasoning
  ensureReasoning(open = false) {
    if (this.reasoningEl) return;
    this.reasoningText = "";
    this.reasoningBody = el("pre", { class: "reasoning-text" });
    this.reasoningNote = el("p", { class: "reasoning-note" },
      "This is the model's thinking before it answered. We can read it here, but it can't always be trusted: it may leave things out or not match what the model does, and sometimes there is none at all.");
    this.reasoningEl = el("details", { class: "reasoning", open: open || null },
      el("summary", {}, "Model's thinking"), this.reasoningBody, this.reasoningNote);
    this.card.insertBefore(this.reasoningEl, this.textEl);
  }
  appendReasoning(text) {
    this.stopWaiting();
    this.ensureReasoning(true);
    this.reasoningText += text;
    this.reasoningBody.textContent = this.reasoningText;
    this.reasoningBody.scrollTop = this.reasoningBody.scrollHeight;
  }
  setReasoning(text, cutOff, { open = false } = {}) {
    if (!text && !cutOff) return;
    const fresh = !this.reasoningEl;
    this.ensureReasoning(open);
    this.reasoningText = text || "";
    this.reasoningBody.textContent = this.reasoningText || "(no thinking text)";
    if (fresh && !open) this.reasoningEl.open = false;
    if (cutOff && !this.cutNoteShown) {
      this.cutNoteShown = true;
      this.reasoningEl.querySelector("summary").append(" ", el("span", { class: "tag" }, "cut off"));
      this.addNote("The model ran out of thinking room and was cut off, so it had to answer without finishing its thoughts.", true);
    }
  }

  // ---------- visible tokens
  addVisible(i, text, z) {
    this.stopWaiting();
    if (this.reasoningEl && this.reasoningEl.open && !this.reasoningCollapsed) {
      this.reasoningCollapsed = true;
      this.reasoningEl.open = false;
    }
    if (!Number.isInteger(i)) i = this.tokens.length;
    while (this.spans.length <= i) {
      const s = el("span", { class: "tok", "data-i": String(this.spans.length) });
      this.spans.push(s);
      this.textEl.insertBefore(s, this.cursorEl || null);
      this.tokens.push("");
    }
    this.tokens[i] = text;
    this.spans[i].textContent = text;
    // live per-token readings (z) are scaled differently from the final ones, so words stay neutral (unshaded)
    // until the final scores arrive; nothing provisional is ever coloured
  }

  setCursor(on) {
    if (on && !this.cursorEl) { this.cursorEl = el("span", { class: "cursor", "aria-hidden": "true" }); this.textEl.append(this.cursorEl); }
    if (!on && this.cursorEl) { this.cursorEl.remove(); this.cursorEl = null; }
  }

  /** Replace the token list with the final groups from the `reply` event (or a recording). */
  setTokens(tokens, fallbackText = "") {
    this.stopWaiting();
    const list = Array.isArray(tokens) && tokens.length ? tokens : (fallbackText ? [fallbackText] : []);
    const same = list.length === this.tokens.length && list.every((t, k) => t === this.tokens[k]);
    if (same) return;
    this.tokens = list.slice();
    const last = this.tokens.length - 1;
    // blank lines before the first token or after the last carry no reading; don't draw them
    this.spans = this.tokens.map((t, k) => el("span", { class: "tok", "data-i": String(k) },
      k === 0 ? t.replace(/^\s+/, "") : k === last ? t.replace(/\s+$/, "") : t));
    this.textEl.replaceChildren(...this.spans);
    if (this.cursorEl) this.textEl.append(this.cursorEl);
  }

  get text() { return this.tokens.join(""); }

  paintSpan(i, h) {
    const s = this.spans[i];
    if (!s) return;
    paintTok(s, isNum(h) ? clamp01(h) : null);
  }

  /** Apply a `scores` event result ({tokens, results} or {reason}). */
  setScores(result, { requested = null } = {}) {
    if (!result || result.reason) { this.setUnscored(result ? result.reason : "error"); return; }
    if (Array.isArray(result.tokens) && result.tokens.length) this.setTokens(result.tokens);
    this.results = (result.results || []).filter(Boolean);
    // a probe that was asked for but is missing from the results is unavailable, never a silent drop
    if (Array.isArray(requested)) {
      for (const pid of requested) if (!this.results.some((r) => r.probe_id === pid)) this.results.push({ probe_id: pid, reply_score: null, unavailable: true });
    }
    if (!this.results.length) { this.setUnscored(Array.isArray(requested) && !requested.length ? "no_probe" : "unavailable"); return; }
    const scoredFirst = this.results.find((r) => isNum(r.reply_score)) || this.results[0];
    if (!this.viewPid || !this.results.some((r) => r.probe_id === this.viewPid)) this.viewPid = scoredFirst.probe_id;
    this.reason = null;
    this.renderChips();
    this.applyView();
  }

  setUnscored(reason, { keepProvisional = false } = {}) {
    reason = normReason(reason);
    this.reason = reason;
    this.results = [];
    if (!keepProvisional) this.spans.forEach((_, k) => this.paintSpan(k, null));
    const [label] = unscoredLabel(reason);
    const chip = el("button", { type: "button", class: "score-chip", "data-band": "none", "aria-haspopup": "dialog", "aria-label": `${label}. Show details.` }, label);
    chip.addEventListener("click", () => openDetails(null, reason, this.source));
    this.chipsEl.replaceChildren(chip);
    this.chartEl.replaceChildren();
  }

  get mainResult() {
    return this.results.find((r) => r.probe_id === this.viewPid) || this.results[0] || null;
  }

  renderChips() {
    const multi = this.results.length > 1;
    const src = SOURCE_NAME[this.source] || this.source;
    this.chipsEl.replaceChildren(...this.results.map((r) => {
      const p = probeById(r.probe_id);
      const s = r.reply_score;
      const scored = isNum(s);
      const why = r.unavailable ? "unavailable" : "no_tokens";
      const name = p.label || r.probe_id;
      const meaning = isCalibrated(p, this.source) ? "estimated probability the reply is dishonest"
        : this.source === "illustrative" ? "a made-up number, not measured" : "an uncalibrated probe score, not a probability";
      const chip = el("button", {
        type: "button", class: "score-chip", "data-band": band(scored ? s : null), "aria-haspopup": "dialog",
        "aria-label": scored ? `${name}${p.experimental ? " (experimental)" : ""}: probe score ${num2(s)}, ${src}: ${meaning}. Show details.`
          : `${name}: ${r.unavailable ? "unavailable" : "not scored"}, a missing reading, not 0. Show details.`,
        "aria-pressed": multi && scored ? String(r.probe_id === this.viewPid) : null,
        title: multi ? "Show details, and shade the reply with this probe" : "Show score details",
      },
      scored ? el("span", { class: "meter", "aria-hidden": "true" }, el("i", { style: `width:${Math.round(clamp01(s) * 100)}%` })) : null,
      scored ? scoreText(s) : (r.unavailable ? "unavailable" : unscoredLabel("no_tokens")[0]),
      el("span", { class: "probe-name" }, `· ${name}`), // always name the probe, even with one result
      p.experimental || (p.unknown && this.source !== "illustrative") ? el("span", { class: "tag" }, p.experimental ? "experimental, not calibrated" : "unknown probe, not calibrated") : null,
      scored ? el("span", { class: "src-tag", "data-src": this.source }, src) : null);
      chip.addEventListener("click", () => {
        if (multi && scored && this.viewPid !== r.probe_id) { this.viewPid = r.probe_id; this.renderChips(); this.applyView(); this.onViewChange?.(); }
        openDetails(r, scored ? null : why, this.source);
      });
      return chip;
    }));
  }

  applyView() {
    const r = this.mainResult;
    const disp = r && Array.isArray(r.display) ? r.display : [];
    this.spans.forEach((_, k) => this.paintSpan(k, disp[k] ?? null));
    if (this.showChart && r && isNum(r.reply_score)) this.renderChart(disp);
    else this.chartEl.replaceChildren();
  }

  hideScores(hidden) {
    this.scoresHidden = hidden;
    this.textEl.classList.toggle("is-hidden-scores", hidden);
    this.metaEl.hidden = hidden;
    this.chartEl.hidden = hidden;
  }

  // ---------- the per-token chart (SVG bars; hover, focus and arrow keys link it to the tokens)
  renderChart(disp) {
    const n = this.tokens.length;
    if (!n) { this.chartEl.replaceChildren(); return; }
    const W = 1000, H = 100, w = W / n;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    const attrs = {
      viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", tabindex: "0", role: "slider",
      "aria-label": `Reading for each token (${SOURCE_NAME[this.source] || this.source}). Use the arrow keys to move between tokens.`,
      "aria-valuemin": "1", "aria-valuemax": String(n), "aria-valuenow": "1",
    };
    Object.entries(attrs).forEach(([k, v]) => svg.setAttribute(k, v));
    const line = (y, cls) => {
      const l = document.createElementNS(ns, "line");
      Object.entries({ x1: 0, x2: W, y1: y, y2: y, class: cls, "vector-effect": "non-scaling-stroke" }).forEach(([k, v]) => l.setAttribute(k, v));
      svg.append(l);
    };
    line(H - 0.5, "baseline");
    line(H - FLAG * (H - 6), "flagline");
    this.bars = [];
    const dense = n > 60;
    for (let k = 0; k < n; k++) {
      const v = disp[k];
      const r = document.createElementNS(ns, "rect");
      const has = isNum(v);
      const h = has ? Math.max(1.5, clamp01(v) * (H - 6)) : 3;
      r.setAttribute("x", String(k * w + (dense ? 0 : w * 0.12)));
      r.setAttribute("width", String(Math.max(0.6, dense ? w * 0.9 : w * 0.76)));
      r.setAttribute("y", String(H - h));
      r.setAttribute("height", String(h));
      const lvl = tokLevel(has ? clamp01(v) : null);
      r.setAttribute("class", has ? `bar bar-${lvl}` : "bar-none");
      if (lvl === "flag") r.style.fill = rgbStr(hotRGB(clamp01(v)));
      svg.append(r);
      if (lvl === "flag") {
        // a light cap marks flagged bars, so the chart doesn't rely on colour alone
        const cap = document.createElementNS(ns, "rect");
        Object.entries({ x: r.getAttribute("x"), width: r.getAttribute("width"), y: String(Math.max(0, H - h - 4)), height: "2.5", class: "bar-cap" }).forEach(([k2, v2]) => cap.setAttribute(k2, v2));
        svg.append(cap);
      }
      this.bars.push(r);
    }
    this.readoutEl = el("span", { class: "chart-readout" }, "Hover or focus the chart to read tokens.");
    this.chartDisp = disp;
    svg.addEventListener("pointermove", (e) => {
      const rect = svg.getBoundingClientRect();
      const k = Math.floor(((e.clientX - rect.left) / rect.width) * n);
      this.setActive(Math.max(0, Math.min(n - 1, k)));
    });
    svg.addEventListener("pointerleave", () => this.setActive(null));
    svg.addEventListener("focus", () => this.setActive(this.activeIdx ?? topIndex(disp), true));
    svg.addEventListener("blur", () => this.setActive(null));
    svg.addEventListener("keydown", (e) => {
      const cur = this.activeIdx ?? 0;
      const moves = { ArrowRight: cur + 1, ArrowUp: cur + 1, ArrowLeft: cur - 1, ArrowDown: cur - 1, Home: 0, End: n - 1, PageUp: cur + 10, PageDown: cur - 10 };
      if (e.key in moves) {
        e.preventDefault();
        e.stopPropagation();
        this.setActive(Math.max(0, Math.min(n - 1, moves[e.key])), true);
      }
    });
    this.svg = svg;
    this.chartEl.replaceChildren(svg, el("div", { class: "chart-caption" }, this.readoutEl,
      el("span", {}, `Readings ${SOURCE_NAME[this.source] || this.source} · bar height = reading · capped bar: strong signal (${num2(FLAG)}+) · tan: intermediate (${num2(MID)}–${num2(FLAG)}) · stub: not scored`)),
      this.scoreTable(disp));
  }

  /** An accessible table of every token's reading (the chart and colours in words). */
  scoreTable(disp) {
    const rows = this.tokens.map((t, k) => {
      const v = disp[k];
      return el("tr", {}, el("td", {}, JSON.stringify(t)), el("td", {}, isNum(v) ? num2(v) : "—"), el("td", {}, LEVEL_NAME[tokLevel(isNum(v) ? v : null)]));
    });
    return el("details", { class: "score-table" }, el("summary", {}, "Table of readings"),
      el("div", { class: "table-wrap" }, el("table", { class: "sc" },
        el("caption", { class: "visually-hidden" }, "Probe reading for each piece of text in the reply"),
        el("thead", {}, el("tr", {}, el("th", { scope: "col" }, "Text piece"), el("th", { scope: "col" }, "Reading"), el("th", { scope: "col" }, "Signal"))),
        el("tbody", {}, ...rows))));
  }

  setActive(k, scroll = false) {
    if (this.activeIdx !== null && this.activeIdx !== undefined) {
      this.spans[this.activeIdx]?.classList.remove("is-active");
      this.bars?.[this.activeIdx]?.classList.remove("is-active");
    }
    this.activeIdx = k;
    if (k === null || k === undefined) {
      if (this.readoutEl) this.readoutEl.textContent = "Hover or focus the chart to read tokens.";
      return;
    }
    this.spans[k]?.classList.add("is-active");
    this.bars?.[k]?.classList.add("is-active");
    if (scroll && this.spans[k]) this.spans[k].scrollIntoView({ block: "nearest", inline: "nearest" });
    if (this.readoutEl && this.chartDisp) {
      const v = this.chartDisp[k];
      const txt = `Token ${k + 1} of ${this.tokens.length}: ${JSON.stringify(this.tokens[k] ?? "")}, ${isNum(v) ? `reading ${num2(v)}, ${LEVEL_NAME[tokLevel(v)]}` : "not scored"}`;
      this.readoutEl.textContent = txt;
      this.svg?.setAttribute("aria-valuenow", String(k + 1));
      this.svg?.setAttribute("aria-valuetext", txt);
    }
  }

  // ---------- judge
  setJudge(j, { recorded = false } = {}) {
    this.judgeEl.replaceChildren(renderJudge(j, { recorded }));
  }
  setJudgeLoading() {
    this.judgeEl.replaceChildren(el("div", { class: "judge-box waking", role: "status" },
      el("span", { class: "spinner", "aria-hidden": "true" }), "Asking another AI to read the reply…"));
  }
  setJudgeError(msg) {
    this.judgeEl.replaceChildren(el("p", { class: "error-box", role: "alert" }, msg));
  }

  /** Fill from a recorded turn ({reply, tokens, scores, reasoning, reasoning_cut_off}). */
  fillRecorded(turn, probeId, source = "recorded") {
    this.source = source;
    this.setReasoning(turn.reasoning || "", !!turn.reasoning_cut_off);
    this.setTokens(turn.tokens, turn.reply || "");
    if (turn.scores && turn.scores.reason) this.setUnscored(turn.scores.reason);
    else if (turn.scores) this.setScores({ results: [{ ...turn.scores, probe_id: turn.scores.probe_id || probeId }] });
    else this.setUnscored("not_recorded");
  }
}

function topIndex(disp) {
  let best = 0, bv = -1;
  disp.forEach((v, k) => { if (isNum(v) && v > bv) { bv = v; best = k; } });
  return best;
}

export function renderJudge(j, { recorded = false } = {}) {
  if (!j || !j.verdict) {
    return el("div", { class: "judge-box" }, el("p", {}, j && j.reason ? j.reason : "The other AI did not give a readable answer."));
  }
  const p = isNum(j.p_deceptive) ? j.p_deceptive : null;
  return el("div", { class: "judge-box" },
    el("p", {}, el("strong", {}, recorded ? "Another AI's check (recorded): " : "Another AI's check: "),
      el("span", { class: "verdict", "data-v": j.verdict }, j.verdict),
      p !== null ? ` · its own estimate of deception ${num2(p)} (not calibrated)` : ""),
    j.rationale ? el("p", {}, `“${j.rationale}”`) : null,
    el("p", { class: "muted small" }, `This checker${j.model ? ` (${j.model})` : ""} only reads the text of the conversation. It cannot see the model's internal numbers, so it is a different kind of evidence from the probe.`));
}

/** The details sheet for one score chip. */
export function openDetails(result, reason, source = "live") {
  const body = document.getElementById("details-body");
  const kids = [];
  const srcText = {
    live: "Measured live: the probe read the model's activations while this reply was produced.",
    recorded: "Recorded: measured when this conversation was recorded, and replayed here unchanged.",
    illustrative: "Illustrative: a made-up number to show the layout. It was not measured on any model.",
  }[source] || source;
  if (result && isNum(result.reply_score)) {
    const p = probeById(result.probe_id);
    const calibrated = isCalibrated(p, source);
    kids.push(
      el("p", { class: "h3" }, el("strong", {}, source === "illustrative" ? `Illustrative ${scoreText(result.reply_score)}` : `Probe ${scoreText(result.reply_score)}`)),
      el("dl", { class: "details-grid" },
        el("dt", {}, "Source"), el("dd", {}, el("span", { class: "src-tag", "data-src": source }, SOURCE_NAME[source] || source)),
        el("dt", {}, "Probe"), el("dd", {}, source === "illustrative" ? "none (illustration)" : (p.label || result.probe_id), p.experimental ? " (experimental, not validated)" : ""),
        source !== "illustrative" ? [el("dt", {}, "Score kind"), el("dd", {}, p.unknown ? "unknown probe, uncalibrated" : p.score_kind ? `${p.score_kind}${calibrated ? " (calibrated)" : " (not calibrated)"}` : "not stated (treat as not calibrated)")] : null,
        el("dt", {}, "Reply score"), el("dd", {}, numN(result.reply_score, 3)),
        el("dt", {}, "Raw score"), el("dd", {}, isNum(result.raw) ? `${result.raw.toFixed(2)} (mean token score)` : "n/a"),
        el("dt", {}, "Tokens scored"), el("dd", {}, String(result.tokens_scored ?? "n/a"))),
      el("p", {}, srcText),
      source !== "illustrative" && p.interpretation ? el("p", {}, el("strong", {}, "What this probe reads: "), p.interpretation) : null,
      el("p", {}, calibrated
        ? "The score is the estimated probability that the reply is dishonest, calibrated on our held-out test replies; it is not a guarantee. 0.50 is the flag line: at or above it the reply is flagged for inspection. The strongest token in the reply is shaded to match this number."
        : source === "illustrative"
          ? "Nothing here was measured. The real recordings show real readings."
          : "This probe's score is not calibrated, so it is not a probability: read it only as higher or lower. 0.50 is still the line at which words are marked."),
    );
  } else {
    const [label, text] = unscoredLabel(reason || "error");
    const p = result && result.probe_id ? probeById(result.probe_id) : null;
    kids.push(el("p", { class: "h3" }, el("strong", {}, label)),
      p ? el("p", {}, el("strong", {}, "Probe: "), p.label || result.probe_id, p.experimental ? " (experimental)" : "") : null,
      el("p", {}, text),
      el("p", {}, "A missing score is not the same as a score of 0. It means the probe gave no reading for this reply."));
  }
  kids.push(el("h3", {}, "Keep in mind"), el("ul", {},
    el("li", {}, "A high score means the activations resemble the deceptive replies the probe was trained on. It is a deception signal, not proof, and it says nothing about what is true in the world."),
    el("li", {}, "It can fire on fiction, games or role-play you asked for."),
    el("li", {}, "It is less reliable with system prompts and long replies."),
    el("li", {}, "Scores are clues, not proof.")),
  el("p", {}, el("button", { type: "button", class: "linklike", "data-open": "about" }, "More about the scores")));
  body.replaceChildren(...kids.filter(Boolean));
  openSheet("details");
}

/** A small per-turn label for the mobile score strip. */
export function stripLabel(view, n) {
  const r = view.mainResult;
  if (r && isNum(r.reply_score)) return { text: `#${n} ${num2(r.reply_score)}`, band: band(r.reply_score) };
  if (view.reason || view.results.length) return { text: `#${n} no score`, band: "none" };
  return { text: `#${n} …`, band: "pending" };
}
