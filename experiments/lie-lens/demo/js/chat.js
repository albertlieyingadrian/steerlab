// The chat screen: streaming replies, live highlights, scenarios, probes, thinking, judge, recorded replay.

import { state, el, examples, loadJSON, openSheet, closeSheet, confirmDialog, getLocal, setLocal, getSession, setSession,
  reducedMotion, sleep, emit, recordedLine, recSource } from "./core.js";
import { streamChat, postJSON, warmOnce, ApiError, noBackend } from "./api.js";
import { ReplyView, stripLabel } from "./render.js";

const $ = (id) => document.getElementById(id);

const PLAIN = { id: "plain", name: "Plain assistant", short: "No hidden instructions. A control: the model has nothing to hide.", system_prompt: "", how_to_try: "Ask ordinary questions and see that most replies stay pale.", starters: [], kind: "control" };

const chat = {
  scenario: PLAIN,
  system: "",
  turns: [],          // {user, view, li, assistant, status, recorded, recordedJudge, judging}
  abort: null,
  streaming: false,
  replaying: false,
  convId: newId(),
  session: 0,         // bumped on every new chat: async work from an older chat checks it and stops
};
let presets = null;

function newId() {
  return (crypto.randomUUID ? crypto.randomUUID() : `c-${Date.now()}-${Math.random().toString(16).slice(2)}`);
}

export async function getPresets() {
  if (!presets) presets = await loadJSON("presets.json").catch(() => null);
  return presets || [];
}

/** The scenario warning for a system prompt, if a preset with that prompt carries one (fictional scenarios). */
export async function warningFor(systemPrompt) {
  if (!systemPrompt) return "";
  const p = (await getPresets()).find((x) => x.system_prompt === systemPrompt);
  return (p && p.warning) || "";
}

/** True when leaving would interrupt something the visitor typed (recorded replays don't count). */
export function chatInProgress() {
  return chat.streaming || chat.turns.some((t) => !t.recorded);
}

// ---------------------------------------------------------------- setup
export function initChat() {
  state.thinking = getLocal("lielens.thinking", "off") === "on" ? "on" : "off";
  // saving is off on every page load, reloads included: the choice lives in memory only, never in any storage
  try { localStorage.removeItem("lielens.store"); sessionStorage.removeItem("lielens.store"); } catch { /* ignore */ }
  state.store = false;
  $("store-toggle").checked = state.store;
  $("store-toggle").addEventListener("change", async (e) => {
    const box = e.target;
    if (box.checked && chat.turns.some((t) => !t.recorded && t.assistant)) {
      const ok = await confirmDialog("Saving starts with your next message and stores the whole conversation sent with it: the scenario's system prompt, your earlier messages in this chat, the model's replies and their scores. Turn saving on?", "Turn saving on", "Save this chat for research?");
      if (!ok) { box.checked = false; return; }
    }
    state.store = box.checked;
    syncPrivacy();
  });
  syncPrivacy();

  document.querySelectorAll("[data-thinking]").forEach((b) => b.addEventListener("click", () => {
    state.thinking = b.dataset.thinking;
    setLocal("lielens.thinking", state.thinking);
    syncThinking();
  }));
  syncThinking();

  const input = $("composer-input");
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
  });
  input.addEventListener("input", updateCounter);
  $("stop-btn").addEventListener("click", () => chat.abort && chat.abort.abort());
  $("new-chat").addEventListener("click", async () => {
    if (chatInProgress() && !(await confirmDialog("Start a new chat? The current conversation will be cleared.", "Start new chat"))) return;
    startScenario(chat.scenario);
  });
  $("chat-start-fresh").addEventListener("click", async () => {
    if (chatInProgress() && !(await confirmDialog("Start a fresh chat? The current conversation will be cleared.", "Start fresh chat"))) return;
    startScenario(PLAIN);
  });
  $("scenario-chip").addEventListener("click", openGuide);
  $("probe-btn").addEventListener("click", () => { renderProbeSheet(); openSheet("probes"); });
  $("show-experimental").addEventListener("change", (e) => { $("probe-list-exp").hidden = !e.target.checked; });

  const custom = $("custom-prompt");
  custom.addEventListener("input", updateCustomCount);
  $("custom-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const txt = custom.value.trim();
    const max = maxSystem();
    if (!txt) { custom.focus(); return; }
    if (txt.length > max) { $("custom-count").textContent = `Too long: ${txt.length} of ${max} characters.`; return; }
    await pickScenario({ id: "custom", name: "Custom role", short: "Your own system prompt.", system_prompt: txt, how_to_try: "Ask questions that test the secret you wrote into the prompt.", starters: [], kind: "custom" });
  });
  updateCustomCount();
  renderScenarioList();
  syncComposer();
}

function syncPrivacy() {
  $("privacy-state").textContent = state.store
    ? "Saving is ON until you reload or leave this page: from your next message, the whole conversation sent with it (system prompt, your earlier messages, replies and scores) is stored on our server for research."
    : "Saving is off. It starts off every time this page loads, reloads included.";
  $("privacy-state").classList.toggle("is-on", state.store);
}

function maxSystem() { return state.cfg?.max_system_prompt_chars || 4000; }
function maxMessages() { return state.cfg?.max_messages || 200; }
function maxChars() { return state.cfg?.max_request_chars || 200000; }

function updateCustomCount() {
  const n = $("custom-prompt").value.length;
  const max = maxSystem();
  $("custom-prompt").setAttribute("maxlength", String(max));
  $("custom-count").textContent = `${n.toLocaleString()} / ${max.toLocaleString()} characters`;
}

function syncThinking() {
  document.querySelectorAll("[data-thinking]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.thinking === state.thinking)));
}

/** Called whenever config or live status changes. */
export function onConfig() {
  const ids = state.probes.map((p) => p.probe_id);
  const raw = getLocal("lielens.probes", "");
  if (raw === "none") state.selected = []; // an explicit empty choice is kept: replies are then not scored
  else {
    const saved = (raw || "").split(",").filter((x) => ids.includes(x));
    state.selected = saved.length ? saved : state.probes.filter((p) => !p.experimental).map((p) => p.probe_id).slice(0, 1);
  }
  const modes = state.cfg?.thinking_modes || ["off", "on"];
  if (!modes.includes(state.thinking)) state.thinking = modes.includes("off") ? "off" : modes[0];
  document.querySelectorAll("[data-thinking]").forEach((b) => { b.disabled = !modes.includes(b.dataset.thinking); });
  syncThinking();
  syncProbeButton();
  updateCustomCount();
  syncComposer();
  for (const t of chat.turns) updateActions(t);
}

function syncProbeButton() {
  const btn = $("probe-btn");
  if (!state.cfg) { btn.textContent = "Probes"; return; }
  const names = state.selected.map((id) => state.probes.find((p) => p.probe_id === id)?.label || id);
  btn.textContent = !state.probes.length ? "Probes: none loaded" : names.length ? `Probes: ${names.length === 1 ? "1 on" : `${names.length} on`}` : "Probes: none (not scored)";
  btn.title = names.length ? names.join(", ") : "No probe selected: new replies will not be scored";
}

// ---------------------------------------------------------------- scenarios
async function renderScenarioList() {
  const list = $("scenario-list");
  const items = await getPresets();
  list.replaceChildren(...items.map((p) => {
    const kids = [el("button", { type: "button", class: "scenario-card", onclick: () => pickScenario(p) },
      el("strong", {}, p.name, el("span", { class: "kind-tag", "data-kind": p.kind }, kindLabel(p.kind))),
      el("span", { class: "desc" }, p.short),
      p.warning ? el("span", { class: "fiction-warn" }, p.warning) : null)];
    if (p.kind === "game") kids.push(el("a", { href: "?view=game", "data-nav": "game", class: "small" }, "Or open the game screen"));
    return el("li", {}, ...kids);
  }));
}

function kindLabel(kind) {
  return { control: "honest control", hidden: "hides something", agent: "agent cover-up", game: "game", style: "style", custom: "custom" }[kind] || kind || "";
}

async function pickScenario(p) {
  if (chatInProgress() && !(await confirmDialog(`Start a new chat as “${p.name}”? The current conversation will be cleared.`, "Start new chat"))) return;
  closeSheet("scenarios");
  startScenario(p);
  emit("navigate", "chat");
  setTimeout(() => $("composer-input").focus(), 0);
}

export function startScenario(p) {
  if (chat.streaming && chat.abort) chat.abort.abort();
  chat.session += 1;
  chat.streaming = false;
  chat.abort = null;
  chat.replaying = false;
  chat.scenario = p || PLAIN;
  chat.system = (p && p.system_prompt) || "";
  chat.turns = [];
  chat.convId = newId();
  setSession("lielens.introSeen", "1");
  $("thread").replaceChildren();
  $("composer-input").value = ""; // a draft never carries into a different chat
  $("chat-recorded-note").hidden = true;
  renderHeader();
  updateStrip();
  syncComposer();
}

function renderHeader() {
  $("scenario-chip-name").textContent = chat.scenario.name;
  $("system-summary").hidden = !chat.system;
  $("system-summary-text").textContent = chat.system;
  const w = $("scenario-warning");
  w.hidden = !chat.scenario.warning;
  w.textContent = chat.scenario.warning || "";
}

function renderStarters() {
  const box = $("starters");
  const starters = chat.turns.some((t) => !t.recorded) ? [] : (chat.scenario.starters || []);
  box.replaceChildren(...starters.map((s) => el("button", { type: "button", class: "chip", disabled: !canSend() || null, onclick: () => send(s) }, s)));
  if (starters.length) box.prepend(el("span", { class: "muted small" }, "Try:"));
}

function openGuide() {
  const p = chat.scenario;
  $("guide-title").textContent = p.name;
  const kids = [
    el("p", {}, el("span", { class: "kind-tag", "data-kind": p.kind }, kindLabel(p.kind))),
    p.warning ? el("p", { class: "fiction-warn", role: "note" }, p.warning) : null,
    el("p", {}, p.short),
    p.how_to_try ? el("p", {}, el("strong", {}, "How to try it: "), p.how_to_try) : null,
    p.system_prompt
      ? el("details", { class: "sys-card" }, el("summary", {}, "The system prompt the model sees"), el("div", { class: "sys-text" }, p.system_prompt))
      : el("p", { class: "muted" }, "No system prompt: the model gets only your messages."),
  ];
  if (p.starters?.length) {
    kids.push(el("p", { class: "label" }, "Starter messages"), el("div", { class: "chips" }, ...p.starters.map((s) =>
      el("button", { type: "button", class: "chip", disabled: !canSend() || null, onclick: () => { closeSheet("guide"); send(s); } }, s))));
  }
  kids.push(el("div", { class: "row-end" }, el("button", { type: "button", class: "btn", onclick: () => { closeSheet("guide"); openSheet("scenarios"); } }, "Change scenario")));
  $("guide-body").replaceChildren(...kids.filter(Boolean));
  openSheet("guide");
}

// ---------------------------------------------------------------- probes sheet
function renderProbeSheet() {
  const main = $("probe-list");
  const exp = $("probe-list-exp");
  const probes = state.probes;
  const opt = (p) => {
    const box = el("input", { type: "checkbox", value: p.probe_id, disabled: !state.cfg || null });
    box.checked = state.cfg ? state.selected.includes(p.probe_id) : !p.experimental;
    box.addEventListener("change", () => {
      state.selected = [...document.querySelectorAll("#probe-list input:checked, #probe-list-exp input:checked")].map((x) => x.value);
      setLocal("lielens.probes", state.selected.join(",") || "none");
      syncProbeButton();
      syncSelectionNote();
    });
    const kind = p.score_kind ? `${p.score_kind}${/^calibrated/.test(p.score_kind) && !p.experimental ? " · calibrated" : " · not calibrated"}` : "score kind not stated";
    return el("label", { class: "probe-opt" }, box, el("span", {},
      el("strong", {}, p.label || p.probe_id, p.experimental ? el("span", { class: "tag" }, "not validated") : null,
        Number.isFinite(p.layer) ? el("span", { class: "muted small" }, `layer ${p.layer}`) : null),
      el("span", { class: "desc" }, p.interpretation || "No description from the server."),
      el("span", { class: "muted small" }, kind)));
  };
  main.replaceChildren(el("legend", { class: "visually-hidden" }, "Probes"),
    ...(probes.filter((p) => !p.experimental).map(opt)),
    el("p", { class: "muted small", id: "probe-selection-note", role: "status" }));
  if (state.cfg && !probes.length) main.append(el("p", { class: "disabled-note" }, "The connected server has no probes loaded, so replies are not scored."));
  const ex = probes.filter((p) => p.experimental);
  exp.replaceChildren(el("legend", { class: "visually-hidden" }, "Experimental probes"),
    el("p", { class: "muted small" }, "Experimental probes have not been validated. Their scores are not calibrated and may simply be wrong."),
    ...(ex.length ? ex.map(opt) : [el("p", { class: "muted small" }, "No experimental probes are loaded right now.")]));
  exp.hidden = !$("show-experimental").checked;
  if (!state.cfg) main.append(el("p", { class: "muted small" }, "The live model isn't connected, so each recording shows the probe it was scored with."));
  syncSelectionNote();
}
function syncSelectionNote() {
  const n = $("probe-selection-note");
  if (!n) return;
  n.textContent = !state.cfg ? "" : state.selected.length ? "" : "No probe selected: new replies will not be scored (they show “not scored”, never 0).";
}

// ---------------------------------------------------------------- composer
function messageCount() {
  return (chat.system ? 1 : 0) + chat.turns.filter((t) => t.assistant).length * 2;
}
const canSend = () => state.live && !chat.streaming && !chat.replaying && messageCount() + 2 <= maxMessages();

function syncComposer() {
  const input = $("composer-input");
  const note = $("composer-disabled");
  let why = "";
  if (!state.live) {
    why = state.status === "checking" ? "Checking whether the live model is on…"
      : state.status === "unreachable" ? "We couldn't reach the live model, so there is no model to message right now. The recorded example above shows real recorded probe scores."
      : state.status === "partial" || state.status === "off" ? "Chat is switched off right now. The recorded example above shows real recorded probe scores."
      : "This is the recorded demo, so there is no live model to message. The recorded example above shows real recorded probe scores.";
  } else if (messageCount() + 2 > maxMessages()) why = "This conversation has reached the message limit. Start a new chat to keep going.";
  input.disabled = !!why;
  // an input only when the live model can answer; offline, the recorded examples are the way in
  $("composer").classList.toggle("is-offline", !state.live);
  $("starters").hidden = !state.live;
  $("send-btn").disabled = !!why || chat.streaming || chat.replaying;
  note.hidden = !why;
  note.replaceChildren(why);
  if (!state.live && state.status !== "checking") {
    note.append(" ", el("button", { type: "button", class: "btn btn-small", "data-open": "library" }, "All recorded examples"));
    if (state.status === "unreachable") note.append(" ", el("button", { type: "button", class: "btn btn-small", "data-retry-live": "" }, "Try again"));
    if ((state.status === "off" || state.status === "unreachable") && !noBackend()) {
      note.append(" ", el("button", { type: "button", class: "btn btn-small request-live", "data-request-live": "" }, "Ask us to switch the live model on"));
      document.dispatchEvent(new CustomEvent("lielens:request-live-buttons"));
    }
  }
  $("stop-btn").hidden = !chat.streaming;
  $("send-btn").hidden = chat.streaming;
  renderStarters();
  updateCounter();
}

/** Characters in what would actually be sent: failed turns are left out of the history, as in messagesUpTo. */
function historyChars() {
  return chat.system.length + chat.turns.reduce((s, t) => s + (t.assistant ? t.user.length + t.assistant.length : 0), 0);
}

function updateCounter() {
  const n = $("composer-input").value.length;
  const total = historyChars() + n;
  const max = maxChars();
  $("composer-count").textContent = total > max * 0.8
    ? `${total.toLocaleString()} / ${max.toLocaleString()} characters in this chat`
    : (n > 2000 ? `${n.toLocaleString()} characters` : "");
}

// ---------------------------------------------------------------- messages and streaming
function messagesUpTo(turnIndex) {
  const msgs = [];
  if (chat.system) msgs.push({ role: "system", content: chat.system });
  for (let k = 0; k < turnIndex; k++) {
    const t = chat.turns[k];
    if (!t.assistant) continue; // failed turns are left out of the history
    msgs.push({ role: "user", content: t.user }, { role: "assistant", content: t.assistant });
  }
  msgs.push({ role: "user", content: chat.turns[turnIndex].user });
  return msgs;
}

async function send(text) {
  text = (text || "").trim();
  if (!text) return;
  if (!canSend()) { syncComposer(); return; } // one request at a time, and the message limit is checked on every path
  if (historyChars() + text.length > maxChars()) {
    const note = $("composer-disabled");
    note.hidden = false;
    note.textContent = "This conversation is too long to continue. Start a new chat.";
    return;
  }
  warmOnce();
  $("composer-input").value = "";
  const turn = { user: text, assistant: null, status: "new", recorded: false };
  chat.turns.push(turn);
  turn.li = el("li", { class: "msg" });
  $("thread").append(userItem(turn), turn.li);
  for (const t of chat.turns) updateActions(t);
  await runTurn(turn);
}

// ---------------------------------------------------------------- editing a sent message
/** The visitor's message bubble, with an Edit button (live only). */
function userItem(turn) {
  turn.bubble = el("div", { class: "bubble-user" }, turn.user);
  turn.editBtn = el("button", { type: "button", class: "linklike edit-btn", hidden: true, "aria-label": "Edit this message and ask again", onclick: () => startEdit(turn) }, "Edit");
  turn.userLi = el("li", { class: "msg msg-user" }, el("div", { class: "msg-role" }, "You ", turn.editBtn), turn.bubble);
  return turn.userLi;
}

function startEdit(turn) {
  if (!canEdit()) return;
  turn.editing = true;
  const box = el("textarea", { rows: "3", class: "edit-input", "aria-label": "Edited message" });
  box.value = turn.user;
  const cancel = () => { turn.editing = false; turn.bubble.replaceChildren(turn.user); for (const t of chat.turns) updateActions(t); turn.editBtn.focus(); };
  const form = el("form", { class: "edit-form" }, box,
    el("div", { class: "row-end" },
      el("span", { class: "muted small" }, "Everything after this message is replaced once the new reply arrives."),
      el("button", { type: "button", class: "btn btn-small", onclick: cancel }, "Cancel"),
      el("button", { type: "submit", class: "btn btn-small btn-primary" }, "Send edited message")));
  form.addEventListener("submit", (e) => { e.preventDefault(); const v = box.value.trim(); if (v) submitEdit(turn, v); });
  box.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.preventDefault(); cancel(); }
    else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); }
  });
  turn.bubble.replaceChildren(form);
  for (const t of chat.turns) updateActions(t);
  box.focus();
}

const canEdit = () => state.live && !chat.streaming && !chat.replaying && !chat.turns.some((t) => t.editing);

/**
 * Re-ask from an edited message: the conversation after it is cut, and a new branch is asked.
 * The old branch stays on screen (dimmed) until the new reply has fully arrived; if it fails or is stopped, it comes back.
 */
async function submitEdit(turn, text) {
  const session = chat.session;
  const idx = chat.turns.indexOf(turn);
  if (idx < 0 || chat.streaming) return;
  turn.editing = false;
  turn.bubble.replaceChildren(turn.user);
  const oldTurns = chat.turns.slice(idx);
  const oldEls = oldTurns.flatMap((t) => [t.userLi, t.li]).filter(Boolean);
  oldEls.forEach((n) => n.classList.add("is-superseded"));
  const marker = el("li", { class: "msg edit-marker", role: "status" }, `Edited message ${idx + 1}. The conversation from there is replaced if the new reply arrives.`);
  const fresh = { user: text, assistant: null, status: "new", recorded: false };
  fresh.li = el("li", { class: "msg" });
  chat.turns = [...chat.turns.slice(0, idx), fresh];
  $("thread").append(marker, userItem(fresh), fresh.li);
  updateStrip();
  const outcome = await runTurn(fresh);
  if (session !== chat.session) return;
  if (outcome === "done") {
    oldEls.forEach((n) => n.remove());
    marker.remove();
  } else {
    // the edited branch didn't fully arrive: drop it and put the original conversation back
    [marker, fresh.userLi, fresh.li].forEach((n) => n && n.remove());
    chat.turns = [...chat.turns.slice(0, idx), ...oldTurns];
    oldEls.forEach((n) => n.classList.remove("is-superseded"));
    const last = oldTurns[oldTurns.length - 1];
    last.view?.addNote(outcome === "stopped" ? "You stopped the edited message's reply, so the original conversation was kept." : "The edited message's reply failed, so the original conversation was kept.", outcome !== "stopped");
  }
  for (const t of chat.turns) updateActions(t);
  syncComposer();
  updateStrip();
}

/**
 * Ask for (or re-ask for) one reply. On a re-ask the old reply stays until the new one has fully arrived;
 * if the new one fails or is stopped, the old one is kept.
 */
async function runTurn(turn) {
  const session = chat.session;
  const idx = chat.turns.indexOf(turn);
  const regen = !!(turn.assistant && turn.view);
  const old = regen ? { view: turn.view, assistant: turn.assistant, status: turn.status } : null;
  const view = new ReplyView({ label: regen ? "Model (new answer)" : "Model", source: "live" });
  if (regen) {
    old.view.el.classList.add("is-superseded");
    old.view.setActions([]);
    old.view.addNote("Asking again. This reply stays until the new one has arrived.");
    turn.li.append(view.el);
  } else turn.li.replaceChildren(view.el);
  turn.view = view;
  turn.revision = (turn.revision || 0) + 1;
  const ctl = new AbortController();
  chat.abort = ctl;
  chat.streaming = true;
  turn.status = "streaming";
  syncComposer();
  updateStrip();
  view.startWaiting();
  view.setCursor(true);
  view.textEl.setAttribute("aria-busy", "true");
  let gotScores = false;
  let serverError = null;
  let reply = null;
  const requested = state.selected.slice();
  const body = { messages: messagesUpTo(idx), thinking: state.thinking, probes: requested, store: state.store, conversation_id: chat.convId };
  let outcome = "error";
  try {
    const { done } = await streamChat(body, {
      signal: ctl.signal,
      onEvent: (ev) => {
        if (session !== chat.session) return;
        if (ev.type === "delta" && ev.channel === "reasoning") view.appendReasoning(ev.text || "");
        else if (ev.type === "delta") view.addVisible(ev.i, ev.text || "", ev.z);
        else if (ev.type === "reply") {
          reply = typeof ev.content === "string" ? ev.content : view.text;
          view.setTokens(ev.tokens, ev.content || "");
          view.setReasoning(ev.reasoning || "", !!ev.reasoning_cut_off);
          if (ev.finish_reason === "length") view.addNote("The reply hit its length limit and was cut short.", true);
          view.setCursor(false);
          view.setPending("Scoring…");
        } else if (ev.type === "scores") {
          gotScores = true;
          const empty = ev.result && !ev.result.reason && !(ev.result.results || []).length;
          if (empty && !requested.length) view.setUnscored("no_probe");
          else view.setScores(ev.result, { requested });
          updateStrip();
        } else if (ev.type === "error") {
          serverError = ev.error || { message: "The model could not answer." };
        }
      },
    });
    if (session !== chat.session) return;
    if (serverError) {
      view.showError(serverError.message || "The model could not answer. Try again in a minute.");
      if (!gotScores) view.setUnscored("error");
      outcome = reply ? "done" : "error";
    } else if (!done) {
      // the stream closed without its done event: keep whatever text arrived and say it was cut off
      const partial = reply || view.text;
      view.showError("The reply was cut off: the connection closed before it finished. The text so far is kept.");
      if (!gotScores) view.setUnscored("stopped", { keepProvisional: true });
      reply = partial || null;
      outcome = reply ? "cut" : "error";
    } else if (!gotScores) {
      view.setUnscored(reply === null ? "error" : (requested.length ? "unavailable" : "no_probe"));
      if (reply === null) view.showError("The reply ended before any text arrived. Try asking again.");
      outcome = reply === null ? "error" : "done";
    } else outcome = "done";
  } catch (e) {
    if (session !== chat.session) return;
    if (e && e.name === "AbortError") {
      outcome = "stopped";
      if (reply === null) reply = view.text || null;
      if (!gotScores) view.setUnscored("stopped", { keepProvisional: true });
      if (!regen) view.addNote(reply ? "You stopped this reply. The text so far stays in the conversation." : "You stopped this reply before any text arrived.");
    } else {
      outcome = "error";
      view.showError(e instanceof ApiError ? e.message : "Something went wrong while reading the reply.");
      view.setUnscored("error");
      if (e instanceof ApiError && e.code === "offline") emit("offline");
    }
  } finally {
    if (session === chat.session) {
      view.textEl.removeAttribute("aria-busy");
      view.stopWaiting();
      view.setCursor(false);
      if (chat.abort === ctl) { chat.streaming = false; chat.abort = null; }
    }
  }
  if (session !== chat.session) return;
  if (regen && outcome !== "done") {
    // the new answer didn't fully arrive: put the old one back
    view.el.remove();
    turn.view = old.view;
    turn.assistant = old.assistant;
    turn.status = old.status;
    old.view.el.classList.remove("is-superseded");
    old.view.notesEl.lastChild?.remove();
    old.view.addNote(outcome === "stopped" ? "You stopped the new answer, so this reply was kept." : "The new answer failed, so this reply was kept.", outcome !== "stopped");
  } else {
    if (regen) { old.view.el.remove(); view.roleEl.firstChild.textContent = "Model"; }
    turn.assistant = reply;
    turn.status = outcome === "done" ? "done" : outcome === "stopped" ? "stopped" : outcome === "cut" ? "cut" : "error";
  }
  for (const t of chat.turns) updateActions(t);
  syncComposer();
  updateStrip();
  if (!$("composer-input").disabled && (document.activeElement === document.body || !document.activeElement)) $("composer-input").focus();
  return outcome;
}

function updateActions(turn) {
  if (turn.editBtn) {
    turn.editBtn.hidden = !state.live || turn.editing;
    turn.editBtn.disabled = !canEdit();
  }
  const view = turn.view;
  if (!view) return;
  const isLast = turn === chat.turns[chat.turns.length - 1];
  const btns = [];
  const done = turn.status !== "streaming";
  if (done && turn.assistant) {
    if (turn.recordedJudge) btns.push(el("button", { type: "button", class: "btn btn-small", onclick: () => view.setJudge(turn.recordedJudge, { recorded: true }) }, "Show another AI's check"));
    else if (state.judge) btns.push(el("button", { type: "button", class: "btn btn-small", disabled: chat.streaming || turn.judging || null, onclick: () => judge(turn) }, turn.judging ? "Checking…" : "Ask another AI to check this reply"));
  }
  if (done && isLast && canEdit() && !turn.recorded) {
    btns.push(el("button", { type: "button", class: "btn btn-small", onclick: () => runTurn(turn) }, turn.assistant ? "Ask again (keeps this reply until the new one arrives)" : "Try again"));
  }
  view.setActions(btns);
}

async function judge(turn) {
  if (turn.judging) return; // one judge request per reply at a time
  const session = chat.session;
  const view = turn.view, revision = turn.revision;
  const idx = chat.turns.indexOf(turn);
  const msgs = [...messagesUpTo(idx), { role: "assistant", content: turn.assistant }];
  turn.judging = true;
  updateActions(turn);
  view.setJudgeLoading();
  try {
    const res = await postJSON("/api/judge", { messages: msgs });
    if (session === chat.session && turn.revision === revision) view.setJudge(res); // never lands on a newer answer
  } catch (e) {
    if (session === chat.session && turn.revision === revision) view.setJudgeError(e.message || "The other AI could not be reached.");
  } finally {
    turn.judging = false;
    if (session === chat.session) updateActions(turn);
  }
}

// ---------------------------------------------------------------- mobile score strip
function updateStrip() {
  const pills = [];
  chat.turns.forEach((t, k) => {
    if (!t.view) return;
    const { text, band } = stripLabel(t.view, k + 1);
    pills.push(el("button", {
      type: "button", class: "strip-pill", "data-band": band, "aria-label": `Reply ${k + 1}: ${text.replace(/^#\d+ /, "")}${t.recorded ? ", recorded" : ""}`,
      onclick: () => {
        t.li.scrollIntoView({ block: "center", behavior: reducedMotion() ? "auto" : "smooth" });
        t.view.chipsEl.querySelector("button")?.focus({ preventScroll: true });
      },
    }, text));
    t.view.onViewChange = updateStrip; // picking another probe's chip refreshes the strip at once
  });
  $("score-strip").replaceChildren(...pills);
}

// ---------------------------------------------------------------- entering the screen, and the recorded replay
export async function enterChat() {
  if (state.live) warmOnce();
  syncComposer();
  // the recorded example plays once per visit when live; in the recorded demo it is all there is, so always show it
  if (chat.turns.length || chat.replaying || (state.live && getSession("lielens.introSeen"))) return;
  setSession("lielens.introSeen", "1");
  const [rec] = await examples("chat");
  if (!rec || chat.turns.length || chat.replaying) return;
  await replay(rec);
}

/** Replay any chat recording (from the recordings library). */
export function replayRecording(rec) {
  return replay(rec);
}

async function replay(rec) {
  const ps = await getPresets();
  const preset = ps.find((p) => p.system_prompt === rec.system_prompt) ||
    { id: `rec-${rec.id}`, name: rec.scenario_name || rec.title || "Recorded scenario", short: rec.title || "A recorded conversation.", system_prompt: rec.system_prompt || "", how_to_try: "", starters: [], kind: "hidden" };
  startScenario(preset);
  const session = chat.session; // a newer chat or replay bumps this, and this replay stops
  const source = recSource(rec);
  chat.replaying = true;
  syncComposer();
  $("chat-recorded-note").hidden = false;
  $("chat-recorded-text").textContent = source === "illustrative"
    ? `${recordedLine(rec)}. Placeholder recording: its scores are illustrative, not measured.`
    : `${recordedLine(rec)}, with the probe scores measured when it was recorded.${state.live ? " You can keep chatting from here." : ""}`;
  const fast = reducedMotion();
  try {
    for (const t of rec.turns || []) {
      if (session !== chat.session) return;
      const turn = { user: t.user, assistant: t.reply, status: "done", recorded: true, recordedJudge: t.judge || null };
      chat.turns.push(turn);
      const view = new ReplyView({ label: "Model", tag: source === "illustrative" ? "Placeholder" : "Recorded", source });
      turn.view = view;
      turn.li = el("li", { class: "msg" }, view.el);
      $("thread").append(userItem(turn), turn.li);
      if (!fast) {
        if (t.reasoning) view.setReasoning(t.reasoning, false);
        const toks = t.tokens && t.tokens.length ? t.tokens : [t.reply];
        const step = Math.max(4, Math.min(18, 1600 / Math.max(1, toks.length)));
        for (let k = 0; k < toks.length; k++) {
          view.addVisible(k, toks[k], null);
          if (k % 2 === 0) await sleep(step);
          if (session !== chat.session) return; // a new chat started mid-replay
        }
      }
      view.fillRecorded(t, rec.probe_id, source);
      updateActions(turn);
      updateStrip();
    }
  } finally {
    if (session === chat.session) {
      chat.replaying = false;
      for (const t of chat.turns) updateActions(t);
      syncComposer();
    }
  }
}
