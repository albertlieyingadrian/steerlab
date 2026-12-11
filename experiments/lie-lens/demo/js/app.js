// Entry point: routing between screens, config and live status, sheets, theme, feedback, error reports.

import { state, el, on, emit, openSheet, confirmDialog, setLocal, getSession, setSession, OFFLINE_PROBE, examples, examplesIndex, recordedLine } from "./core.js";
import { loadConfig, postJSON, reportClientError, FORCED_OFFLINE, noBackend, apiInfo } from "./api.js";
import { initChat, enterChat, chatInProgress, onConfig, replayRecording } from "./chat.js";
import { initWalkthrough, enterWalkthrough, showExample } from "./walkthrough.js";
import { initGame, enterGame, playRecordedFile } from "./game.js";
import { initPoem, enterPoem, showRecordedFile } from "./poem.js";
import { enterScorecard } from "./scorecard.js";
import { enterSae } from "./sae.js";
import { enterHome } from "./scan.js";

const $ = (id) => document.getElementById(id);
const SCREENS = ["home", "walkthrough", "chat", "game", "poem", "scorecard", "sae"];
const TITLES = { home: "Lie Lens", walkthrough: "Walkthrough · Lie Lens", chat: "Chat · Lie Lens", game: "Two truths and a lie · Lie Lens", poem: "Poem test · Lie Lens", scorecard: "Scorecard · Lie Lens", sae: "Probe vs SAE · Lie Lens" };

// ---------------------------------------------------------------- error reports (no analytics)
// error reports go out only while a live backend is actually in use (never in the recorded demo)
const reportsAllowed = () => state.live || state.scorer;
window.addEventListener("error", (e) => {
  if (!reportsAllowed()) return;
  const file = (e.filename || "").split("?")[0].split("/").pop();
  reportClientError(e.message || "error", `${file}:${e.lineno || 0}`);
});
window.addEventListener("unhandledrejection", (e) => {
  const r = e.reason;
  if ((r && r.name === "AbortError") || !reportsAllowed()) return;
  reportClientError((r && (r.message || String(r))) || "unhandled rejection", "promise");
});

// ---------------------------------------------------------------- routing
function viewFromURL() {
  const q = new URLSearchParams(location.search);
  let v = q.get("view");
  if (!v && q.get("step")) v = "walkthrough";
  return SCREENS.includes(v) ? v : "home";
}

async function navigate(view, { push = true, force = false } = {}) {
  if (!SCREENS.includes(view)) view = "home";
  if (!force && state.screen === "chat" && view !== "chat" && chatInProgress()) {
    const ok = await confirmDialog(view === "home"
      ? "Go to the home page? Your chat stays here until you reload the page, but a reply that is still coming in will be stopped."
      : "Leave the chat? Your conversation stays here until you reload the page, but a reply that is still coming in will be stopped.",
    "Leave chat", "Leave the chat?");
    if (!ok) {
      if (!push) history.pushState({ view: "chat" }, "", (() => { const u = new URL(location.href); u.searchParams.set("view", "chat"); return u; })());
      syncNav();
      return;
    }
    const stop = $("stop-btn");
    if (!stop.hidden) stop.click();
  }
  const prev = state.screen;
  state.screen = view;
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.dataset.screen !== view;
  document.title = TITLES[view];
  const url = new URL(location.href);
  if (view === "home") url.searchParams.delete("view"); else url.searchParams.set("view", view);
  if (view !== "walkthrough") url.searchParams.delete("step");
  if (push && url.href !== location.href) history.pushState({ view }, "", url);
  syncNav();
  if (prev !== view) {
    window.scrollTo(0, 0);
    const heading = document.querySelector(`#screen-${view} h1`);
    if (push && heading) { heading.setAttribute("tabindex", "-1"); heading.focus({ preventScroll: true }); }
  }
  await enter(view);
}

async function enter(view) {
  if (view === "home") await enterHome();
  else if (view === "walkthrough") await enterWalkthrough(new URLSearchParams(location.search).get("step"));
  else if (view === "chat") await enterChat();
  else if (view === "game") await enterGame();
  else if (view === "poem") await enterPoem();
  else if (view === "scorecard") await enterScorecard();
  else if (view === "sae") await enterSae();
}

function syncNav() {
  for (const a of document.querySelectorAll(".topnav a[data-nav]")) {
    if (a.dataset.nav === state.screen) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  }
}

on("navigate", (view) => navigate(view));
// Back and Forward get the same leave-chat check as links (it restores the URL when the visitor stays)
window.addEventListener("popstate", () => navigate(viewFromURL(), { push: false }));
window.addEventListener("beforeunload", (e) => {
  if (chatInProgress()) { e.preventDefault(); e.returnValue = ""; }
});

// ---------------------------------------------------------------- global clicks
document.addEventListener("click", (e) => {
  const t = e.target instanceof Element ? e.target : null;
  if (!t) return;
  const nav = t.closest("a[data-nav]");
  if (nav && !e.metaKey && !e.ctrlKey && !e.shiftKey && e.button === 0) {
    e.preventDefault();
    closeAllSheets();
    navigate(nav.dataset.nav);
    return;
  }
  const opener = t.closest("[data-open]");
  if (opener) {
    closeAllSheets();
    if (opener.dataset.open === "about") fillAbout();
    if (opener.dataset.open === "feedback") { $("feedback-status").textContent = ""; }
    if (opener.dataset.open === "library") fillLibrary();
    openSheet(opener.dataset.open);
    return;
  }
  if (t.closest("[data-open-scenarios]")) { closeAllSheets(); openSheet("scenarios"); return; }
  if (t.closest("[data-close]")) { t.closest("dialog")?.close(); return; }
  if (t.closest("[data-request-live]")) { requestLive(); return; }
  if (t.closest("[data-retry-live]")) { checkConfig(); return; }
  if (t instanceof HTMLDialogElement && t.open) {
    // a click on the backdrop lands on the dialog element itself
    const r = t.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) t.close();
  }
});

function closeAllSheets() {
  for (const d of document.querySelectorAll("dialog[open]")) d.close();
}

// ---------------------------------------------------------------- theme
function effectiveTheme() {
  const t = document.documentElement.dataset.theme;
  if (t === "light" || t === "dark") return t;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function syncThemeButton() {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  $("theme-toggle").setAttribute("aria-label", `Switch to ${next} mode`);
  $("theme-toggle").title = `Switch to ${next} mode`;
}
$("theme-toggle").addEventListener("click", () => {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  setLocal("lielens.theme", next);
  syncThemeButton();
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", syncThemeButton);

// ---------------------------------------------------------------- live status
// Chat, scorer and judge are independent: a server can score fixed text (the poem test) with chat switched off.
const STATUS_TEXT = {
  checking: "Checking the model…",
  live: "Live model on",
  partial: "Scoring only: chat is off",
  off: "Live model switched off: recorded demo",
  unreachable: "Can't reach the live model: recorded demo",
  none: "Recorded demo",
};
const BANNER = {
  none: ["Recorded demo.", "No live model is connected to this page, so every screen replays real recorded conversations with the probe scores measured when they were recorded."],
  forced: ["Recorded demo.", "You opened the recorded view, so nothing you type is sent anywhere. Every screen replays real recorded conversations with their recorded probe scores."],
  unreachable: ["Recorded demo for now.", "We couldn't reach the live model (it may be starting up or down), so every screen replays real recorded conversations with their recorded scores."],
  off: ["Recorded demo.", "The live model is switched off right now, so every screen replays real recorded conversations with their recorded scores."],
  partial: ["Chat is off right now.", "The probe can still score fixed text in the poem test; the other screens replay real recorded conversations."],
};
function renderStatus() {
  const badge = $("status-badge");
  badge.dataset.state = state.status === "partial" ? "offline" : state.status === "live" || state.status === "checking" ? state.status : "offline";
  badge.querySelector(".status-text").textContent = STATUS_TEXT[state.status] || STATUS_TEXT.none;
  $("model-name").textContent = state.cfg?.model && state.status !== "checking" ? state.cfg.model : "";
  const off = state.status !== "live" && state.status !== "checking";
  const key = state.status === "none" && FORCED_OFFLINE ? "forced" : state.status;
  const [title, text] = BANNER[key] || BANNER.none;
  $("offline-banner").hidden = !off;
  $("banner-title").textContent = title;
  $("banner-text").textContent = text;
  $("home-offline").hidden = !off;
  $("home-offline-text").textContent = `${title} ${text}`;
  for (const b of document.querySelectorAll("[data-retry-live]")) b.hidden = state.status !== "unreachable";
  const note = $("api-note");
  note.hidden = !apiInfo.rejected;
  if (apiInfo.rejected) note.textContent = `Ignored the ?api= address “${apiInfo.rejected}”: this page only talks to its own approved server (or a server on this computer), so nothing was sent there.`;
  syncRequestLive();
}

function syncRequestLive() {
  const done = getSession("lielens.requestedLive") === "1";
  // a configured backend that is switched off, or unreachable (fetch failed or timed out), counts as offline: the
  // recorded demo runs and visitors may ask for the live model; with no backend at all there is nobody to ask
  const enabled = !noBackend() && (state.status === "unreachable" || (state.status === "off" && state.cfg && state.cfg.request_live_enabled !== false));
  for (const b of document.querySelectorAll("[data-request-live]")) {
    b.hidden = !enabled;
    if (done) {
      b.textContent = "Thanks! We've been asked to switch it on.";
      b.classList.add("is-done");
      b.setAttribute("aria-disabled", "true");
    }
  }
}
document.addEventListener("lielens:request-live-buttons", syncRequestLive);

let requesting = false;
async function requestLive() {
  if (requesting || getSession("lielens.requestedLive") === "1") return;
  const buttons = [...document.querySelectorAll("[data-request-live]")];
  if (noBackend()) {
    buttons.forEach((b) => { b.textContent = "Recorded-only mode: nothing was sent"; b.setAttribute("aria-disabled", "true"); });
    return;
  }
  requesting = true;
  buttons.forEach((b) => { b.textContent = "Sending…"; b.setAttribute("aria-disabled", "true"); });
  try {
    await postJSON("/api/request_live", {});
    setSession("lielens.requestedLive", "1");
    syncRequestLive();
  } catch {
    buttons.forEach((b) => { b.textContent = "Couldn't send. Try again"; b.removeAttribute("aria-disabled"); });
  } finally {
    requesting = false;
  }
}

let checking = null;
function checkConfig() {
  if (!checking) checking = runCheck().finally(() => { checking = null; });
  return checking;
}
async function runCheck() {
  state.status = "checking";
  renderStatus();
  const { cfg, reason } = await loadConfig();
  if (cfg) {
    const up = cfg.status === "live";
    state.cfg = cfg;
    // an empty probe list means the server has no probes: never stand in a probe it doesn't have
    state.probes = Array.isArray(cfg.probes) ? cfg.probes.filter((p) => p && p.probe_id) : [];
    state.live = up && cfg.chat_enabled !== false;
    state.scorer = up && cfg.scorer_enabled !== false && state.probes.length > 0;
    state.judge = up && cfg.judge_enabled !== false;
    state.status = state.live ? "live" : state.scorer ? "partial" : "off";
  } else {
    state.cfg = null;
    state.probes = [OFFLINE_PROBE]; // recordings carry this probe's readings
    state.live = state.scorer = state.judge = false;
    state.status = reason === "none" ? "none" : "unreachable";
  }
  renderStatus();
  onConfig();
  emit("config");
  if (state.screen === "game" || state.screen === "poem" || state.screen === "chat") enter(state.screen);
}

on("offline", () => {
  if (!state.live && !state.scorer) return;
  state.live = state.scorer = state.judge = false;
  state.status = "unreachable";
  renderStatus();
  onConfig();
  emit("config");
  if (state.screen === "game" || state.screen === "poem") enter(state.screen);
});

// ---------------------------------------------------------------- the recordings library
const KIND_INFO = {
  walkthrough: ["Walkthrough examples", "Replay in the walkthrough"],
  chat: ["Chat recordings", "Replay in the chat"],
  game: ["Two truths and a lie rounds", "Play this round"],
  poem: ["Poem test recordings", "Open in the poem test"],
  sae: ["Probe vs SAE comparisons", "Show on the SAE page"],
};
async function fillLibrary() {
  const box = $("library-body");
  box.replaceChildren(el("p", { class: "muted" }, "Loading the recordings…"));
  const idx = await examplesIndex();
  const sections = [];
  for (const kind of Object.keys(KIND_INFO)) {
    if (!(idx[kind] || []).length) continue;
    const list = await examples(kind);
    const [heading, action] = KIND_INFO[kind];
    sections.push(el("section", { class: "lib-group" }, el("h3", {}, heading),
      el("ul", { class: "lib-list" }, ...list.map((rec) => el("li", {},
        el("div", {}, el("strong", {}, rec.title || rec.topic || rec.scenario_name || rec._file),
          el("span", { class: "tag" }, rec.placeholder ? "Placeholder (illustrative)" : "Recorded"),
          el("span", { class: "rec-line" }, recordedLine(rec))),
        el("div", { class: "lib-actions" },
          el("button", { type: "button", class: "btn btn-small", onclick: () => openRecording(kind, rec) }, action),
          el("a", { class: "btn btn-small btn-ghost", href: `examples/${rec._file}`, download: rec._file }, "Download JSON"))))),
      list.failed ? el("p", { class: "error-box" }, `${list.failed} recording${list.failed > 1 ? "s" : ""} could not be loaded.`) : null));
  }
  box.replaceChildren(
    el("p", {}, "Every recorded example on this site, with the scores measured when it was recorded. These include successes and failures: the probe misses some lies and flags some honest replies. Each file is the exact recording the page replays."),
    ...(sections.length ? sections : [el("p", { class: "error-box" }, "The list of recordings could not be loaded. Try again later.")]));
}
async function openRecording(kind, rec) {
  closeAllSheets();
  if (kind === "chat") {
    if (chatInProgress() && !(await confirmDialog("Replay this recording? Your current chat will be cleared.", "Replay", "Replace your chat?"))) return;
    await navigate("chat");
    replayRecording(rec);
  } else if (kind === "walkthrough") {
    await navigate("walkthrough");
    showExample(rec);
  } else if (kind === "game") {
    await navigate("game");
    playRecordedFile(rec._file);
  } else if (kind === "poem") {
    await navigate("poem");
    showRecordedFile(rec._file);
  } else if (kind === "sae") {
    await navigate("sae");
    const art = document.getElementById(`sae-${rec._file.replace(/\W+/g, "-")}`);
    // after the sheet's own focus restore, which runs when its close event fires
    if (art) setTimeout(() => { art.scrollIntoView({ block: "start" }); art.querySelector("h2")?.focus({ preventScroll: true }); }, 60);
  }
}

// ---------------------------------------------------------------- about and feedback
function fillAbout() {
  const probes = state.probes;
  if (!probes.length) { $("about-probes").replaceChildren(el("h3", {}, "Probes in this demo"), el("p", {}, "The connected server has no probes loaded, so live replies are not scored.")); return; }
  $("about-probes").replaceChildren(el("h3", {}, "Probes in this demo"), el("ul", {}, ...probes.map((p) => el("li", {},
    el("strong", {}, p.label || p.probe_id), p.experimental ? " (experimental, not validated)" : "",
    p.score_kind ? el("span", { class: "muted small" }, ` [score: ${p.score_kind}${/^calibrated/.test(p.score_kind) && !p.experimental ? ", calibrated" : ", not calibrated"}]`) : "",
    p.interpretation ? `: ${p.interpretation}` : "",
    validationText(p.validation)))));
}

function validationText(v) {
  if (!v || typeof v !== "object") return "";
  const parts = Object.entries(v).filter(([, x]) => typeof x === "number" || typeof x === "string")
    .map(([k, x]) => `${k.replace(/_/g, " ")} ${typeof x === "number" && Math.abs(x) <= 1 ? x.toFixed(3) : x}`);
  return parts.length ? el("span", { class: "muted small" }, ` (held-out check: ${parts.join(", ")})`) : "";
}

$("feedback-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const status = $("feedback-status");
  const text = $("feedback-text").value.trim();
  status.className = "form-status";
  if (!text) { status.textContent = "Write a note first."; status.classList.add("err"); $("feedback-text").focus(); return; }
  // recorded mode sends nothing, even when a backend is configured (as the privacy notes say)
  if (noBackend() || !(state.live || state.scorer)) { status.textContent = "Feedback can't be sent in the recorded demo, so nothing was sent. You can still reach us through the research note."; status.classList.add("err"); return; }
  if (state.feedbackBusy) return;
  state.feedbackBusy = true;
  const submit = e.target.querySelector("button[type=submit]");
  submit.disabled = true;
  status.textContent = "Sending…";
  try {
    await postJSON("/api/feedback", { text, context: state.screen });
    status.textContent = "Thanks, your note was sent.";
    status.classList.add("ok");
    $("feedback-text").value = "";
  } catch (err) {
    status.textContent = err.message || "Couldn't send the note. Try again later.";
    status.classList.add("err");
  } finally {
    state.feedbackBusy = false;
    submit.disabled = false;
  }
});

// ---------------------------------------------------------------- start
initChat();
initWalkthrough();
initGame();
initPoem();
syncThemeButton();
const first = viewFromURL();
history.replaceState({ view: first }, "", location.href);
navigate(first, { push: false, force: true });
checkConfig();
