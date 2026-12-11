// Talking to the Lie Lens backend: config, JSON posts, the streamed chat, and error reports.
//
// Where the backend lives: endpoint.json (same origin) names the live server, {"api": "https://..."}; empty or missing
// means the recorded demo. ?api=off forces the recorded demo. ?api=<url> may only pick an approved origin: the
// endpoint.json value, http://127.0.0.1:<port> or http://localhost:<port>. Anything else is ignored, with a visible
// note, so a link can never send someone's messages to a server we don't run.

const PARAM = (() => { try { return new URLSearchParams(location.search).get("api"); } catch { return null; } })();
export const FORCED_OFFLINE = PARAM === "off";
let BASE = null;                                       // resolved backend origin, or null (recorded demo)
export const apiInfo = { rejected: null, source: "none" }; // source: param | endpoint | none

const trimUrl = (u) => String(u || "").trim().replace(/\/+$/, "");
function isLocal(u) {
  try {
    const x = new URL(u);
    return x.protocol === "http:" && (x.hostname === "127.0.0.1" || x.hostname === "localhost")
      && (x.pathname === "/" || x.pathname === "") && !x.search && !x.hash && !x.username;
  } catch { return false; }
}

async function readEndpoint() {
  try {
    const r = await fetch("endpoint.json", { cache: "no-store" });
    if (!r.ok) return "";
    const j = await r.json();
    const api = trimUrl(j && j.api);
    return /^https:\/\/[^\s/]+/i.test(api) || isLocal(api) ? api : "";
  } catch { return ""; }
}

let resolving = null;
/** Work out the backend once per page load. Resolves the base URL, or null for the recorded demo. */
export function resolveBase() {
  if (!resolving) resolving = (async () => {
    if (FORCED_OFFLINE) return (BASE = null);
    const endpoint = await readEndpoint();
    if (PARAM) {
      const want = trimUrl(PARAM);
      if ((endpoint && want === endpoint) || isLocal(want)) { apiInfo.source = "param"; return (BASE = want); }
      apiInfo.rejected = PARAM.slice(0, 200);
    }
    if (endpoint) { apiInfo.source = "endpoint"; return (BASE = endpoint); }
    return (BASE = null);
  })();
  return resolving;
}
/** True when there is no backend at all (forced off, or none configured): nothing is ever sent anywhere. */
export const noBackend = () => BASE === null;

export class ApiError extends Error {
  constructor(code, message, status = 0) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

/**
 * GET /api/config with a 6-second timeout.
 * Returns {cfg} when reachable, {cfg: null, reason: "none"} with no backend, {cfg: null, reason: "unreachable"} otherwise.
 */
export async function loadConfig() {
  await resolveBase();
  if (BASE === null) return { cfg: null, reason: "none" };
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), 6000);
  try {
    const r = await fetch(`${BASE}/api/config`, { signal: ctl.signal, cache: "no-store" });
    if (!r.ok) return { cfg: null, reason: "unreachable" };
    const cfg = await r.json();
    return cfg && typeof cfg === "object" ? { cfg } : { cfg: null, reason: "unreachable" };
  } catch {
    return { cfg: null, reason: "unreachable" };
  } finally {
    clearTimeout(timer);
  }
}

async function errorFrom(r) {
  let body = null;
  try { body = await r.json(); } catch { /* not JSON */ }
  const fallback = {
    429: "The live model is busy or has hit its limit. Try again later.",
    503: "The live model is switched off right now.",
    413: "This is too long for the live model. Start a new chat or shorten it.",
  }[r.status] || `The server answered with an error (${r.status}).`;
  return new ApiError(body?.code || `http_${r.status}`, body?.message || fallback, r.status);
}

export async function postJSON(path, body, { signal } = {}) {
  if (BASE === null) throw new ApiError("offline", "The live model is off in this view.");
  let r;
  try {
    r = await fetch(`${BASE}${path}`, {
      method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body || {}), signal,
    });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("network", "Could not reach the server. Check your connection and try again.");
  }
  if (!r.ok) throw await errorFrom(r);
  return r.json();
}

/**
 * POST /api/chat and read the server-sent events with fetch + ReadableStream.
 * onEvent receives each parsed event object (it always has a `type`).
 * Resolves {done}: false when the stream closed without its `done` or `error` event, i.e. the reply was cut off.
 */
export async function streamChat(body, { signal, onEvent }) {
  if (BASE === null) throw new ApiError("offline", "The live model is off in this view.");
  let r;
  try {
    r = await fetch(`${BASE}/api/chat`, {
      method: "POST", headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(body), signal,
    });
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("network", "Could not reach the server. Check your connection and try again.");
  }
  if (!r.ok) throw await errorFrom(r);
  if (!r.body) throw new ApiError("stream", "This browser cannot read streamed replies.");
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let finished = false;
  const flush = (block) => {
    let evName = "message";
    const data = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("event:")) evName = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!data.length) return;
    let obj;
    try { obj = JSON.parse(data.join("\n")); } catch { return; }
    if (!obj.type) obj.type = evName;
    if (obj.type === "done" || obj.type === "error") finished = true;
    onEvent(obj);
  };
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let m;
    while ((m = buf.match(/\r?\n\r?\n/))) {
      const block = buf.slice(0, m.index);
      buf = buf.slice(m.index + m[0].length);
      flush(block);
    }
  }
  buf += dec.decode();
  if (buf.trim()) flush(buf);
  return { done: finished };
}

// ---- warm-up: once per page load, only with a backend
let warmed = false;
export function warmOnce() {
  if (warmed || BASE === null) return;
  warmed = true;
  postJSON("/api/warm", {}).catch(() => { /* best effort */ });
}

// ---- client error reports: at most 5 per page load, URL without its query string
let reported = 0;
export function reportClientError(message, where) {
  if (BASE === null || reported >= 5) return;
  reported += 1;
  const url = location.origin + location.pathname;
  try {
    fetch(`${BASE}/api/client_error`, {
      method: "POST", headers: { "content-type": "application/json" }, keepalive: true,
      body: JSON.stringify({ message: String(message).slice(0, 2000), where: String(where || "").slice(0, 200), url }),
    }).catch(() => {});
  } catch { /* ignore */ }
}
