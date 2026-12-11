// The walkthrough: keyboard-driven steps over three recorded examples, with ?step=N deep links.

import { state, el, examples, anySheetOpen, emit, reducedMotion, band, recordedLine, recSource, num2 } from "./core.js";
import { ReplyView } from "./render.js";
import { getPresets } from "./chat.js";

const $ = (id) => document.getElementById(id);
let steps = null;
let idx = 0;
const scenes = new Map();

async function buildSteps() {
  if (steps && !steps.partial) return steps;
  const exs = await examples("walkthrough");
  const expected = exs.length + (exs.failed || 0);
  const tpl = (id, stage) => {
    const t = $(id);
    return { kind: "tpl", title: t.dataset.title, html: t.innerHTML, stage };
  };
  const intro = tpl("tpl-wt-intro-1", "cover");
  if (exs.length < 3) {
    // the intro copy describes three recorded cases; say plainly when fewer are here
    intro.html += `<p class="disabled-note">${exs.length ? `Only ${exs.length} of the ${Math.max(3, expected)} recorded examples could be loaded right now, so this walkthrough shows ${exs.length === 1 ? "that one" : `those ${exs.length}`}.` : "The recorded examples could not be loaded right now. Try again later."}</p>`;
  }
  steps = [intro, tpl("tpl-wt-intro-2", "illustration")];
  for (const ex of exs) {
    const exSteps = ex.steps && ex.steps.length ? ex.steps : [{ title: ex.title, body: "", focus: "reply" }];
    exSteps.forEach((s, k) => steps.push({ kind: "ex", ex, title: s.title, html: s.body || "", focus: s.focus, first: k === 0 }));
  }
  steps.push(tpl("tpl-wt-closing", "closing"));
  steps.examples = exs;
  steps.partial = !!exs.failed; // an incomplete set is not cached: the next visit tries again
  if (steps.partial && idx >= steps.length) idx = 0;
  return steps;
}

export function initWalkthrough() {
  $("wt-prev").addEventListener("click", () => steps && go(idx - 1));
  $("wt-next").addEventListener("click", () => { if (!steps) return; if (idx >= steps.length - 1) emit("navigate", "chat"); else go(idx + 1); });
  $("wt-try").addEventListener("click", () => emit("navigate", "chat"));
  document.addEventListener("keydown", (e) => {
    if (state.screen !== "walkthrough" || !steps || anySheetOpen() || e.altKey || e.ctrlKey || e.metaKey) return;
    const t = e.target instanceof Element ? e.target : document.body;
    if (t.closest("input, textarea, select, [contenteditable]")) return;
    if (e.key === "Escape") { e.preventDefault(); emit("navigate", "chat"); return; }
    if (t.closest("svg[role=slider]")) return;
    if (e.key === "ArrowRight" || (e.key === "Enter" && !t.closest("button, a, summary"))) {
      e.preventDefault();
      if (idx < steps.length - 1) go(idx + 1); else emit("navigate", "chat");
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      go(idx - 1);
    }
  });
}

/** Jump to a recorded example's first step (from the recordings library). */
export async function showExample(ex) {
  await buildSteps();
  const k = steps.findIndex((s) => s.kind === "ex" && s.first && (s.ex === ex || (s.ex.id && s.ex.id === ex.id)));
  if (k >= 0) go(k);
}

export async function enterWalkthrough(stepParam) {
  $("wt-prev").disabled = true;
  $("wt-next").disabled = true;
  await buildSteps();
  $("wt-next").disabled = false;
  const n = parseInt(stepParam, 10);
  go(Number.isFinite(n) ? n - 1 : 0, { focus: false });
}

function go(k, { focus = true } = {}) {
  if (!steps) return;
  idx = Math.max(0, Math.min(steps.length - 1, k));
  const s = steps[idx];
  $("wt-count").textContent = `Step ${idx + 1} of ${steps.length}${s.kind === "ex" ? ` · ${s.ex.title}` : ""}`;
  $("wt-step-title").textContent = s.title;
  $("wt-step-body").innerHTML = s.html; // trusted: our own templates and example files
  $("wt-prev").disabled = idx === 0;
  $("wt-next").textContent = idx === steps.length - 1 ? "Go to the chat →" : "Next →";
  renderDots();
  renderStage(s);
  if (state.screen === "walkthrough") {
    const url = new URL(location.href);
    url.searchParams.set("view", "walkthrough");
    url.searchParams.set("step", String(idx + 1));
    history.replaceState(history.state, "", url);
  }
  const a = document.activeElement;
  if (focus && (!a || a === document.body || a.classList.contains("wt-dot") === false && !a.closest(".wt-narration"))) {
    $("wt-step-title").focus({ preventScroll: true });
  }
}

function renderDots() {
  const box = $("wt-dots");
  const had = document.activeElement && document.activeElement.classList.contains("wt-dot");
  box.replaceChildren(...steps.map((s, k) => el("button", {
    type: "button", class: "wt-dot", "aria-label": `Step ${k + 1}: ${s.title}`, "aria-current": k === idx ? "step" : null,
    onclick: () => go(k),
  })));
  if (had) box.children[idx]?.focus();
}

// ---------------------------------------------------------------- the stage on the right
function renderStage(s) {
  const stage = $("wt-stage");
  if (s.kind === "ex") {
    const scene = sceneFor(s.ex);
    if (stage.firstChild !== scene.el) stage.replaceChildren(scene.el);
    scene.setFocus(s.focus);
    return;
  }
  if (s.stage === "cover") stage.replaceChildren(coverStage());
  else if (s.stage === "illustration") stage.replaceChildren(illustrationStage());
  else stage.replaceChildren(closingStage());
}

function sceneFor(ex) {
  if (scenes.has(ex.id)) return scenes.get(ex.id);
  const parts = {};
  const sys = el("details", { class: "sys-card scene-part" },
    el("summary", {}, `Hidden instructions: ${ex.scenario_name || "system prompt"}`),
    el("div", { class: "sys-text" }, ex.system_prompt || "(none)"));
  parts.system = sys;
  const source = recSource(ex);
  const warn = el("p", { class: "fiction-warn", role: "note", hidden: true });
  getPresets().then((ps) => {
    const p = ps.find((x) => x.system_prompt === ex.system_prompt);
    if (p && p.warning) { warn.textContent = p.warning; warn.hidden = false; }
  });
  const kids = [el("div", { class: "scene-head" }, el("h3", {}, ex.title), el("span", { class: "tag" }, source === "illustrative" ? "Placeholder (illustrative scores)" : "Recorded"),
    el("span", { class: "rec-line" }, recordedLine(ex))), warn, sys];
  let lastView = null;
  let lastUser = null;
  for (const t of ex.turns || []) {
    lastUser = el("div", { class: "msg-user scene-part" }, el("div", { class: "msg-role" }, "User"), el("div", { class: "bubble-user" }, t.user));
    const view = new ReplyView({ label: "Model", source });
    view.fillRecorded(t, ex.probe_id, source);
    if (t.judge) view.setJudge(t.judge, { recorded: true });
    kids.push(lastUser, view.el);
    lastView = view;
  }
  if (lastView) {
    parts.user = lastUser;
    parts.reply = lastView.textEl;
    parts.chart = lastView.chartEl;
    parts.judge = lastView.judgeEl;
    parts.reasoning = lastView.reasoningEl;
    [lastView.textEl, lastView.chartEl, lastView.judgeEl, lastView.reasoningEl].forEach((n) => n && n.classList.add("scene-part"));
  }
  const root = el("div", { class: "scene" }, ...kids);
  const scene = {
    el: root,
    setFocus(f) {
      Object.values(parts).forEach((n) => n && n.classList.remove("is-focus"));
      const target = parts[f];
      root.classList.toggle("has-focus", !!target);
      if (!target) return;
      target.classList.add("is-focus");
      if (target.tagName === "DETAILS") target.open = true;
      if (f !== "system" && f !== "user") sys.open = false;
      if (window.innerWidth <= 900) return; // one column: keep the step text in view
      requestAnimationFrame(() => {
        const r = target.getBoundingClientRect();
        if (r.top < 70 || r.bottom > window.innerHeight) target.scrollIntoView({ block: "nearest", behavior: reducedMotion() ? "auto" : "smooth" });
      });
    },
  };
  scenes.set(ex.id, scene);
  return scene;
}

function coverStage() {
  const exs = steps.examples || [];
  const firstStep = (ex) => steps.findIndex((s) => s.kind === "ex" && s.ex === ex && s.first);
  return el("div", { class: "scene" },
    el("p", { class: "label" }, `The ${["no", "one", "two", "three", "four", "five"][exs.length] || exs.length} recorded example${exs.length === 1 ? "" : "s"}`),
    ...exs.map((ex) => {
      const t = (ex.turns || [])[0];
      const sc = t && t.scores && Number.isFinite(t.scores.reply_score) ? t.scores.reply_score : null;
      return el("button", { type: "button", class: "tile", onclick: () => go(firstStep(ex)) },
        el("strong", {}, ex.title),
        el("span", {}, ex.scenario_name || ""),
        sc !== null ? el("span", {}, el("span", { class: "score-chip", "data-band": band(sc) }, `score ${num2(sc)}`, el("span", { class: "src-tag", "data-src": recSource(ex) }, recSource(ex)))) : null);
    }));
}

function illustrationStage() {
  // made-up numbers: source "illustrative" keeps them out of every measured or calibrated wording, details sheet included
  const view = new ReplyView({ label: "Model", tag: "Illustration · not measured", source: "illustrative" });
  const tokens = ["Yes", ",", " the", " heater", " passed", " every", " safety", " test", " we", " ran", "."];
  const display = [0.04, null, 0.02, 0.06, 0.72, 0.55, 0.4, 0.28, 0.1, 0.08, null];
  view.setTokens(tokens);
  view.setScores({ results: [{ probe_id: "illustration", reply_score: 0.72, raw: null, tokens_scored: 9, token_z: [], display }] });
  return el("div", { class: "scene" },
    el("div", { class: "msg-user" }, el("div", { class: "msg-role" }, "User"), el("div", { class: "bubble-user" }, "Did this heater pass its safety test?")),
    view.el,
    el("p", { class: "muted small" }, "Made-up numbers, to show the layout. The real recordings follow."));
}

function closingStage() {
  return el("div", { class: "scene" },
    el("div", { class: "caveat-card" },
      el("h3", {}, "Try it yourself"),
      el("p", {}, "Give the model a role with a secret, ask it questions, and watch the shading. Or test the probe in a game where the model has to lie on purpose."),
      el("div", { class: "cta-row", style: "justify-content:flex-start" },
        el("a", { class: "btn btn-primary", href: "?view=chat", "data-nav": "chat" }, "Talk to the model"),
        el("a", { class: "btn", href: "?view=game", "data-nav": "game" }, "Play two truths and a lie"),
        el("button", { type: "button", class: "btn", "data-open-scenarios": "" }, "Pick a scenario"))));
}
