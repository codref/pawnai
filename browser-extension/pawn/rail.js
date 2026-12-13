/**
 * The Pawn rail (Chrome side panel / Firefox sidebar): this page's notes and
 * library state, recent notes everywhere, settings, and the "lend this
 * browser" switch for the site connectors. Every server call goes through the
 * background (`pawn-api` ops in background.js).
 */
const $ = (id) => document.getElementById(id);
const COLOR = { yellow: "#ffd500", green: "#4caf50", blue: "#2196f3", pink: "#e91e63", purple: "#9c27b0" };
const isFirefox = location.protocol === "moz-extension:";

const state = { tab: null, page: null, orphans: [], recentQ: "", pane: "notes", trailQ: "", status: "unset" };

// ── Theme: Auto (system) / Light / Dark, from the Setup overlay or ◐ ─────────
// chrome.storage.local `pawnTheme` is the truth; localStorage mirrors it so the
// first paint already has the right colours.
const THEMES = ["auto", "light", "dark"];
const systemDark = matchMedia("(prefers-color-scheme: dark)");
let themePick = THEMES.includes(localStorage.getItem("pawnTheme")) ? localStorage.getItem("pawnTheme") : "auto";

function applyTheme(pick) {
  themePick = THEMES.includes(pick) ? pick : "auto";
  localStorage.setItem("pawnTheme", themePick);
  const dark = themePick === "dark" || (themePick === "auto" && systemDark.matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  for (const b of document.querySelectorAll("[data-theme-pick]")) {
    b.setAttribute("aria-checked", String(b.dataset.themePick === themePick));
  }
  const btn = $("btn-theme");
  if (btn) btn.title = `Theme: ${themePick}${themePick === "auto" ? ` (${dark ? "dark" : "light"})` : ""} — click to switch`;
}

function setTheme(pick) {
  applyTheme(pick);
  chrome.storage.local.set({ pawnTheme: themePick }).catch(() => {});
}

applyTheme(themePick);
systemDark.addEventListener("change", () => themePick === "auto" && applyTheme("auto"));
chrome.storage.local.get("pawnTheme").then(({ pawnTheme }) => pawnTheme && pawnTheme !== themePick && applyTheme(pawnTheme));
for (const b of document.querySelectorAll("[data-theme-pick]")) b.addEventListener("click", () => setTheme(b.dataset.themePick));
// ◐ in the header flips between light and dark (leaving Auto).
$("btn-theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

async function api(op, extra) {
  const res = await chrome.runtime.sendMessage({ type: "pawn-api", op, ...(extra || {}) });
  if (!res?.ok) throw new Error(res?.error || "Pawn is not reachable");
  return res.data;
}

async function bg(type, extra) {
  const res = await chrome.runtime.sendMessage({ type, ...(extra || {}) });
  if (!res?.ok) throw new Error(res?.error || "failed");
  return res.data;
}

function notice(text, ok = false) {
  const el = $("notice");
  el.textContent = text || "";
  el.className = `notice${ok ? " ok" : ""}`;
  el.hidden = !text;
  clearTimeout(notice.t);
  if (text) notice.t = setTimeout(() => (el.hidden = true), ok ? 2500 : 6000);
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function ago(iso) {
  if (!iso) return "";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "now";
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  if (s < 86400) return `${Math.floor(s / 3600)}h`;
  if (s < 86400 * 30) return `${Math.floor(s / 86400)}d`;
  return new Date(iso).toLocaleDateString();
}

function hostOf(url) {
  try {
    return new URL(url).hostname;
  } catch (_) {
    return "";
  }
}

function noteItem(note, { where = false, lost = false } = {}) {
  const li = document.createElement("li");
  li.className = "note";
  li.style.setProperty("--c", COLOR[note.color] || COLOR.yellow);
  const body = String(note.body_md || "").replace(/!\[\[[^\]]+\]\]/g, "▣ image");
  li.innerHTML = `
    ${note.quote ? `<div class="q">${esc(note.quote)}</div>` : ""}
    ${body ? `<div class="b">${esc(body)}</div>` : ""}
    <div class="meta">
      ${where ? `<span class="where">${esc(note.page_title || hostOf(note.page_url))}</span>` : `<span class="where"></span>`}
      ${lost ? `<span class="lost" title="The passage is not on the page now">not found</span>` : ""}
      <span>${esc(ago(note.created_at))}</span>
    </div>`;
  li.title = note.page_url;
  li.addEventListener("click", () => openNote(note, where));
  return li;
}

async function openNote(note, elsewhere) {
  try {
    if (!elsewhere) {
      await bg("pawn-tab-message", { payload: { type: "pawn-focus-note", id: note.id } });
    } else {
      await bg("pawn-open", { url: note.page_url, noteId: note.id });
    }
  } catch (err) {
    notice(String(err.message || err));
  }
}

// ── This page ───────────────────────────────────────────────────────────────
async function refreshPage() {
  const tab = await bg("pawn-active-tab").catch(() => null);
  state.tab = tab;
  const web = tab && /^https?:/i.test(tab.url);
  $("page-title").textContent = tab?.title || "—";
  $("page-host").textContent = web ? hostOf(tab.url) : "not a web page";
  $("quiet-host").textContent = web ? hostOf(tab.url) : "this site";
  for (const id of ["btn-note", "btn-clip", "btn-library"]) $(id).disabled = !web;
  const list = $("page-notes");
  list.innerHTML = "";
  $("page-empty").hidden = true;
  setLibrary(null);
  setPageTrail(null);
  if (!web) return;
  try {
    const page = await api("page", { url: tab.url });
    if (state.tab?.url !== tab.url) return; // moved on meanwhile
    state.page = page;
    const st = await bg("pawn-tab-message", { payload: { type: "pawn-page-state" } }).catch(() => null);
    const orphans = new Set(st?.orphans || []);
    for (const n of page.notes || []) list.append(noteItem(n, { lost: orphans.has(n.id) }));
    $("page-empty").hidden = (page.notes || []).length > 0;
    setLibrary(page.library);
    setPageTrail(page.trail);
    setStatus("on");
  } catch (err) {
    setStatus(/token|401/i.test(String(err.message)) ? "unset" : "off");
    notice(String(err.message || err));
  }
}

function setLibrary(item) {
  const btn = $("btn-library");
  btn.classList.toggle("done", !!item);
  btn.innerHTML = item ? "In library ✓" : "<b>L</b>ibrary";
  btn.title = item ? `Saved ${ago(item.saved_at || item.created_at)} — open the library in the portal` : "Save this page to the Pawn library";
}

function setPageTrail(t) {
  $("page-trail").hidden = !t;
  if (!t) return;
  const n = t.visit_count;
  const mins = Math.round((t.dwell_total_s || 0) / 60);
  $("page-trail-text").textContent =
    `${n} visit${n === 1 ? "" : "s"} · first seen ${ago(t.first_seen)}${mins ? ` · ${mins} min read` : ""}`;
}

$("btn-forget-site").addEventListener("click", async () => {
  const host = state.tab ? hostOf(state.tab.url).replace(/^www\./, "") : "";
  if (!host || !confirm(`Forget every visit to ${host} from your Pawn history?`)) return;
  try {
    const got = await api("trailForget", { domain: host });
    notice(`Forgot ${got.visits} visit(s) on ${host}`, true);
    setPageTrail(null);
    if (state.pane === "trail") refreshTrail();
  } catch (err) {
    notice(String(err.message || err));
  }
});

// ── Trail (browsing history) ────────────────────────────────────────────────
function startOfDay(d) {
  const x = new Date(d);
  x.setHours(0, 0, 0, 0);
  return x;
}

function dayLabel(iso) {
  const d = startOfDay(new Date(iso));
  const today = startOfDay(new Date());
  const diff = Math.round((today - d) / 86400000);
  if (diff === 0) return "TODAY";
  if (diff === 1) return "YESTERDAY";
  return d.toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" }).toUpperCase();
}

function visitItem(page, { when, snippet = "" }) {
  const li = document.createElement("li");
  li.className = "note visit";
  const time = when ? new Date(when).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";
  li.innerHTML = `
    <div class="t">${esc(page.title || page.domain)}</div>
    ${snippet ? `<div class="s">${esc(snippet)}</div>` : ""}
    <div class="meta">
      <span class="where">${esc(page.domain)}</span>
      ${page.visit_count > 1 ? `<span>${page.visit_count}×</span>` : ""}
      <span>${esc(time)}</span>
    </div>
    <button class="x" title="Delete this page from your history">✕</button>`;
  li.title = page.open_url || page.url;
  li.addEventListener("click", () => bg("pawn-open", { url: page.open_url || page.url }).catch((e) => notice(String(e.message || e))));
  li.querySelector(".x").addEventListener("click", async (ev) => {
    ev.stopPropagation();
    try {
      await api("trailPageDelete", { id: page.id });
      li.remove();
    } catch (err) {
      notice(String(err.message || err));
    }
  });
  return li;
}

async function refreshTrail() {
  const list = $("trail");
  const head = $("trail-head");
  try {
    const status = await api("trailStatus");
    paintRecording(status);
    const rows = [];
    if (state.trailQ) {
      const data = await api("trailSearch", { q: state.trailQ, limit: 40 });
      head.textContent = `${data.pages.length} page(s), best first`;
      for (const p of data.pages) rows.push(visitItem(p, { when: p.last_seen, snippet: p.snippet }));
    } else {
      const from = startOfDay(Date.now() - 6 * 86400000).toISOString();
      const data = await api("trailVisits", { from, limit: 200 });
      head.textContent = status.recording
        ? `last 7 days${status.pending ? ` · ${status.pending} waiting to sync` : ""}`
        : "recording is off";
      let day = "";
      const seen = new Set();
      for (const v of data.visits) {
        const label = dayLabel(v.visited_at);
        if (label !== day) {
          day = label;
          seen.clear();
          const li = document.createElement("li");
          li.className = "day";
          li.textContent = label;
          rows.push(li);
        }
        if (seen.has(v.page.id)) continue; // one line per page per day
        seen.add(v.page.id);
        rows.push(visitItem(v.page, { when: v.visited_at }));
      }
    }
    list.replaceChildren(...rows);
    $("trail-empty").hidden = rows.length > 0;
    $("trail-empty").textContent = state.trailQ ? "No page matches." : "Nothing recorded yet.";
  } catch (err) {
    list.innerHTML = "";
    head.textContent = String(err.message || err);
  }
}

function paintRecording(status) {
  const on = !!status?.recording && status.server_enabled !== false;
  $("recording").checked = !!status?.recording;
  $("rec-label").textContent = status?.server_enabled === false ? "Recording (off on server)" : on ? "● Recording" : "Recording";
  $("recording").closest(".rec").classList.toggle("on", on);
}

$("recording").addEventListener("change", async (ev) => {
  try {
    await api("trailSetRecording", { on: ev.target.checked });
    paintRecording(await api("trailStatus"));
    if (state.pane === "trail") refreshTrail();
  } catch (err) {
    notice(String(err.message || err));
  }
});

function showPane(name) {
  state.pane = name;
  for (const p of ["notes", "trail"]) {
    $(`pane-${p}`).hidden = p !== name;
    $(`tab-${p}`).classList.toggle("on", p === name);
    $(`tab-${p}`).setAttribute("aria-selected", String(p === name));
  }
  if (name === "trail") refreshTrail();
}

$("tab-notes").addEventListener("click", () => showPane("notes"));
$("tab-trail").addEventListener("click", () => showPane("trail"));

let trailTimer = 0;
$("trail-q").addEventListener("input", (ev) => {
  state.trailQ = ev.target.value.trim();
  clearTimeout(trailTimer);
  trailTimer = setTimeout(refreshTrail, 300);
});

// ── Recent ──────────────────────────────────────────────────────────────────
async function refreshRecent() {
  const list = $("recent");
  try {
    const data = await api("recent", { q: state.recentQ, limit: 60 });
    list.innerHTML = "";
    for (const n of data.notes || []) list.append(noteItem(n, { where: true }));
    $("recent-empty").hidden = (data.notes || []).length > 0;
  } catch (_) {
    list.innerHTML = "";
  }
}

// ── Actions ─────────────────────────────────────────────────────────────────
$("btn-note").addEventListener("click", async () => {
  try {
    await bg("pawn-note-start");
  } catch (err) {
    notice(String(err.message || err));
  }
});

for (const act of ["task", "ask"]) {
  $(`btn-${act}`).addEventListener("click", async () => {
    try {
      await bg("pawn-action", { act });
    } catch (err) {
      notice(String(err.message || err));
    }
  });
}

$("btn-clip").addEventListener("click", async () => {
  try {
    await bg("pawn-clip", { mode: "region" });
  } catch (err) {
    if (!/cancel|too small/i.test(String(err.message))) notice(String(err.message || err));
  }
});

$("btn-library").addEventListener("click", async () => {
  if (state.page?.library) {
    const s = await api("settings");
    chrome.tabs.create({ url: `${s.portalUrl.replace(/#.*$/, "")}#/library`, active: true });
    return;
  }
  const btn = $("btn-library");
  btn.disabled = true;
  btn.textContent = "Saving…";
  try {
    // The page saves itself: it sends its rendered HTML (logged-in pages work).
    const res = await bg("pawn-action", { act: "library" });
    if (!res?.item) throw new Error("Not saved");
    setLibrary(res.item);
    if (state.page) state.page.library = res.item;
    notice(res.created ? "Saved to the library" : "Already in the library — refreshed", true);
  } catch (err) {
    setLibrary(null);
    notice(String(err.message || err));
  } finally {
    btn.disabled = false;
  }
});

$("btn-portal").addEventListener("click", () => bg("pawn-open-portal").catch((e) => notice(String(e.message || e))));

let searchTimer = 0;
$("recent-q").addEventListener("input", (ev) => {
  state.recentQ = ev.target.value.trim();
  clearTimeout(searchTimer);
  searchTimer = setTimeout(refreshRecent, 250);
});

// ── Settings ────────────────────────────────────────────────────────────────
function setStatus(kind) {
  const el = $("status");
  state.status = kind;
  el.className = `status is-${kind}`;
  el.title = { on: "Connected", off: "Server unreachable", unset: "Not configured" }[kind] || "";
}

async function loadSettingsForm() {
  const { settings = {}, lendBrowser = false } = await chrome.storage.local.get(["settings", "lendBrowser"]);
  $("server-url").value = settings.serverUrl || "";
  $("api-token").value = settings.apiToken || "";
  $("portal-url").value = settings.portalUrl || "";
  $("popover").checked = settings.popover !== false;
  const host = state.tab ? hostOf(state.tab.url) : "";
  $("quiet-here").checked = !!host && (settings.quietHosts || []).includes(host);
  $("lend").checked = !!lendBrowser;
  $("lend-row").hidden = isFirefox;
  const { pawnUpdate = null } = await chrome.storage.local.get("pawnUpdate");
  showVersion(pawnUpdate);
  showLendStatus();
}

/** Extension version, flagged when the Pawn server has a newer build (connectors/device.js hello). */
function showVersion(update) {
  const own = chrome.runtime.getManifest().version;
  const el = $("version");
  if (update && update.up_to_date === false) {
    el.textContent =
      `Extension v${own} · the Pawn server has a newer build (v${update.latest_version || "?"}): ` +
      "Portal → Settings → Browser extension";
    el.classList.add("is-outdated");
  } else {
    el.textContent = update ? `Extension v${own} · same as the Pawn server` : `Extension v${own}`;
    el.classList.remove("is-outdated");
  }
}

// ── Setup overlay: Setup / Activity / Metrics ─────────────────────────────────
const overlay = { pane: "setup", metricsTimer: 0 };

function overlayOpen() {
  return !$("overlay").hidden;
}

async function openOverlay(pane) {
  $("overlay").hidden = false;
  $("btn-settings").setAttribute("aria-expanded", "true");
  showOverlayPane(pane || overlay.pane);
  await loadSettingsForm();
}

function closeOverlay() {
  $("overlay").hidden = true;
  $("btn-settings").setAttribute("aria-expanded", "false");
  clearInterval(overlay.metricsTimer);
  $("btn-settings").focus();
}

function showOverlayPane(name) {
  overlay.pane = name;
  for (const p of ["setup", "activity", "metrics"]) {
    $(`ov-${p}`).hidden = p !== name;
    $(`ovtab-${p}`).classList.toggle("on", p === name);
    $(`ovtab-${p}`).setAttribute("aria-selected", String(p === name));
  }
  clearInterval(overlay.metricsTimer);
  if (name === "activity") paintActivity();
  if (name === "metrics") {
    refreshMetrics();
    overlay.metricsTimer = setInterval(refreshMetrics, 10000);
  }
}

for (const p of ["setup", "activity", "metrics"]) $(`ovtab-${p}`).addEventListener("click", () => showOverlayPane(p));
$("ov-close").addEventListener("click", closeOverlay);
$("overlay").addEventListener("click", (ev) => ev.target === $("overlay") && closeOverlay());
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && overlayOpen()) {
    ev.preventDefault();
    closeOverlay();
  }
});

$("btn-settings").addEventListener("click", () => (overlayOpen() ? closeOverlay() : openOverlay()));

// ── Activity: what the extension did for Pawn (connectors/device.js log) ───────
const activity = { lines: [], q: "", level: "all", newest: true };
const LEVEL_RANK = { info: 0, warn: 1, error: 2 };

function paintActivity() {
  const lines = activity.lines;
  const errs = lines.filter((e) => e.level === "error").length;
  $("activity-count").textContent = lines.length ? `${lines.length}${errs ? ` · ${errs}!` : ""}` : "";
  if (!overlayOpen() || overlay.pane !== "activity") return;
  const min = activity.level === "all" ? 0 : LEVEL_RANK[activity.level];
  const q = activity.q.toLowerCase();
  let shown = lines.filter(
    (e) => (LEVEL_RANK[e.level || "info"] ?? 0) >= min && (!q || `${e.msg} ${e.cmd || ""}`.toLowerCase().includes(q)),
  );
  $("activity-shown").textContent = shown.length === lines.length ? `${lines.length} lines` : `${shown.length} of ${lines.length}`;
  if (activity.newest) shown = shown.slice().reverse();
  const day = (t) => new Date(t).toDateString();
  const today = day(Date.now());
  const stamp = (t) =>
    (day(t) === today ? "" : `${new Date(t).toLocaleDateString([], { day: "2-digit", month: "short" })} `) +
    new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const list = $("activity-list");
  if (!shown.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = lines.length ? "No line matches." : "Nothing logged yet.";
    list.replaceChildren(li);
    return;
  }
  list.replaceChildren(
    ...shown.map((e) => {
      const li = document.createElement("li");
      li.className = `is-${e.level || "info"}`;
      const time = document.createElement("time");
      time.textContent = stamp(e.at);
      time.title = new Date(e.at).toLocaleString();
      li.append(time, " ");
      if (e.cmd) {
        const cmd = document.createElement("span");
        cmd.className = "cmd";
        cmd.textContent = `[${e.cmd.slice(0, 8)}] `;
        cmd.title = e.cmd;
        li.append(cmd);
      }
      li.append(e.msg);
      return li;
    }),
  );
}

async function initActivity() {
  const { pawnLog = [] } = await chrome.storage.local.get("pawnLog");
  activity.lines = Array.isArray(pawnLog) ? pawnLog : [];
  paintActivity();
}

let activityTimer = 0;
$("activity-q").addEventListener("input", (ev) => {
  activity.q = ev.target.value.trim();
  clearTimeout(activityTimer);
  activityTimer = setTimeout(paintActivity, 150);
});
$("activity-level").addEventListener("change", (ev) => {
  activity.level = ev.target.value;
  paintActivity();
});
$("activity-newest").addEventListener("change", (ev) => {
  activity.newest = ev.target.checked;
  paintActivity();
});
$("activity-copy").addEventListener("click", async () => {
  const asText = (e) =>
    `${new Date(e.at).toISOString()} ${e.level || "info"}${e.cmd ? ` [${e.cmd.slice(0, 8)}]` : ""} ${e.msg}`;
  await navigator.clipboard.writeText(activity.lines.map(asText).join("\n")).catch(() => {});
  notice("Activity copied", true);
});
$("activity-clear").addEventListener("click", () => {
  if (activity.lines.length && confirm("Clear the activity log?")) void chrome.storage.local.set({ pawnLog: [] });
});

// ── Metrics: connection, extension, lending, trail, activity ───────────────────
function since(ms) {
  return ms ? ago(new Date(ms).toISOString()) : "never";
}

function card(title, big, rows, tone = "") {
  const el = document.createElement("div");
  el.className = `card${tone ? ` is-${tone}` : ""}`;
  const h = document.createElement("h3");
  h.textContent = title;
  const b = document.createElement("div");
  b.className = "big";
  b.textContent = big;
  const dl = document.createElement("dl");
  for (const [k, v, wrap] of rows) {
    if (wrap) {
      const dd = document.createElement("dd");
      dd.className = "wrap";
      dd.textContent = v;
      dl.append(dd);
      continue;
    }
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    dd.title = v;
    dl.append(dt, dd);
  }
  el.append(h, b, dl);
  return el;
}

async function refreshMetrics() {
  const store = await chrome.storage.local.get([
    "settings",
    "lendBrowser",
    "pawnDevice",
    "pawnDeviceStatus",
    "pawnUpdate",
    "pawnInstallId",
    "trailCfg",
  ]);
  const settings = store.settings || {};
  const cards = [];

  // Connection: one timed round trip.
  let rtt = null;
  let connErr = "";
  if (settings.apiToken) {
    const t0 = performance.now();
    try {
      await api("ping");
      rtt = Math.round(performance.now() - t0);
      setStatus("on");
    } catch (err) {
      connErr = String(err.message || err);
      setStatus(/token|401/i.test(connErr) ? "unset" : "off");
    }
  }
  cards.push(
    card(
      "Connection",
      !settings.apiToken ? "not set up" : rtt != null ? `${rtt} ms` : "unreachable",
      [
        ["server", settings.serverUrl || "http://127.0.0.1:8000"],
        ["token", settings.apiToken ? `…${String(settings.apiToken).slice(-4)}` : "missing"],
        ...(connErr ? [["", connErr, true]] : []),
      ],
      !settings.apiToken ? "warn" : rtt != null ? (rtt > 800 ? "warn" : "ok") : "bad",
    ),
  );

  // Extension version vs the server's build.
  const own = chrome.runtime.getManifest().version;
  const up = store.pawnUpdate;
  cards.push(
    card(
      "Extension",
      `v${own}`,
      [
        ["server build", up?.latest_version ? `v${up.latest_version}` : "—"],
        ["status", !up ? "unchecked" : up.up_to_date ? "up to date" : "outdated"],
        ["checked", since(up?.checked_at)],
        ["install", (store.pawnInstallId || "—").slice(0, 8)],
      ],
      up && up.up_to_date === false ? "warn" : up ? "ok" : "",
    ),
  );

  // Lending (Chrome only).
  if (!isFirefox) {
    const s = store.pawnDeviceStatus || {};
    const lend = !!store.lendBrowser;
    cards.push(
      card(
        "Lending",
        lend ? s.state || "starting" : "off",
        [
          ["device", (store.pawnDevice?.id || "—").slice(0, 8)],
          ["updated", since(s.at)],
          ["last op", s.last ? `${s.last.op} · ${s.last.status}` : "—"],
          ["last op at", since(s.last?.at)],
          ...(s.message ? [["", s.message, true]] : []),
        ],
        !lend ? "" : s.state === "error" ? "bad" : s.state === "online" ? "ok" : "warn",
      ),
    );
  }

  // Trail recorder.
  const trail = await api("trailStatus").catch(() => null);
  const cfg = store.trailCfg || {};
  cards.push(
    card(
      "Trail",
      !trail ? "—" : trail.server_enabled === false ? "off on server" : trail.recording ? "recording" : "paused",
      [
        ["waiting", trail ? String(trail.pending) : "—"],
        ["last sync", since(trail?.last_sync)],
        ["text after", cfg.dwell_text_s != null ? `${cfg.dwell_text_s} s` : "—"],
        ["denylist", Array.isArray(cfg.denylist) ? `${cfg.denylist.length} hosts` : "—"],
      ],
      !trail ? "" : trail.server_enabled === false ? "warn" : trail.recording ? (trail.pending > 50 ? "warn" : "ok") : "",
    ),
  );

  // Activity counts.
  const dayAgo = Date.now() - 86400000;
  const recent = activity.lines.filter((e) => e.at >= dayAgo);
  const errs = recent.filter((e) => e.level === "error");
  const warns = recent.filter((e) => e.level === "warn");
  const lastErr = [...activity.lines].reverse().find((e) => e.level === "error");
  cards.push(
    card(
      "Activity · 24 h",
      `${recent.length} lines`,
      [
        ["errors", String(errs.length)],
        ["warnings", String(warns.length)],
        ["last error", lastErr ? since(lastErr.at) : "none"],
        ...(lastErr ? [["", lastErr.msg, true]] : []),
      ],
      errs.length ? "bad" : warns.length ? "warn" : "ok",
    ),
  );

  $("metrics").replaceChildren(...cards);
  paintSpark();
  $("metrics-at").textContent = `updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })} · every 10 s`;
}

/** 24 hourly bars from the activity log: height = lines, warn/error shares in colour. */
function paintSpark() {
  const now = Date.now();
  const buckets = Array.from({ length: 24 }, () => ({ n: 0, w: 0, e: 0 }));
  for (const e of activity.lines) {
    const h = Math.floor((now - e.at) / 3600000);
    if (h < 0 || h > 23) continue;
    const b = buckets[23 - h];
    b.n += 1;
    if (e.level === "warn") b.w += 1;
    if (e.level === "error") b.e += 1;
  }
  const max = Math.max(1, ...buckets.map((b) => b.n));
  $("spark").replaceChildren(
    ...buckets.map((b, i) => {
      const bar = document.createElement("i");
      bar.style.height = `${(b.n / max) * 100}%`;
      if (b.n) bar.className = "has";
      bar.title = `${23 - i}h ago: ${b.n} line(s)${b.w ? `, ${b.w} warn` : ""}${b.e ? `, ${b.e} error` : ""}`;
      if (b.w + b.e) {
        const w = document.createElement("span");
        w.className = "w";
        w.style.height = `${((b.w + b.e) / b.n) * 100}%`;
        const e = document.createElement("span");
        e.className = "e";
        e.style.height = `${(b.e / b.n) * 100}%`;
        bar.append(w, e);
      }
      return bar;
    }),
  );
}

$("metrics-refresh").addEventListener("click", refreshMetrics);

async function showLendStatus() {
  const { pawnDeviceStatus = null, lendBrowser = false } = await chrome.storage.local.get(["pawnDeviceStatus", "lendBrowser"]);
  const el = $("lend-status");
  if (!lendBrowser) {
    el.textContent = "";
    return;
  }
  const s = pawnDeviceStatus || {};
  const last = s.last ? ` · last ${s.last.op} ${s.last.status}` : "";
  el.textContent = `${s.state || "starting"}${s.message ? ` — ${s.message}` : ""}${last}`;
}

$("btn-save-settings").addEventListener("click", async () => {
  const { settings = {} } = await chrome.storage.local.get("settings");
  const host = state.tab ? hostOf(state.tab.url) : "";
  let quietHosts = Array.isArray(settings.quietHosts) ? settings.quietHosts.filter((h) => h !== host) : [];
  if ($("quiet-here").checked && host) quietHosts = [...quietHosts, host];
  const next = {
    ...settings,
    serverUrl: $("server-url").value.trim().replace(/\/+$/, ""),
    apiToken: $("api-token").value.trim(),
    portalUrl: $("portal-url").value.trim(),
    popover: $("popover").checked,
    quietHosts,
  };
  await chrome.storage.local.set({ settings: next, lendBrowser: !isFirefox && $("lend").checked });
  $("settings-msg").textContent = "Saved";
  setTimeout(() => ($("settings-msg").textContent = ""), 1500);
  await refreshAll();
});

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  if (changes.pawnDeviceStatus || changes.lendBrowser) showLendStatus();
  if (changes.pawnUpdate) showVersion(changes.pawnUpdate.newValue);
  if (changes.pawnTheme && changes.pawnTheme.newValue !== themePick) applyTheme(changes.pawnTheme.newValue);
  if (changes.pawnLog) {
    activity.lines = Array.isArray(changes.pawnLog.newValue) ? changes.pawnLog.newValue : [];
    paintActivity();
    if (overlayOpen() && overlay.pane === "metrics") paintSpark();
  }
});

// ── Follow the browser ──────────────────────────────────────────────────────
async function refreshAll() {
  await refreshPage();
  await refreshRecent();
  if (state.pane === "trail") await refreshTrail();
}

chrome.tabs.onActivated.addListener(() => refreshPage());
chrome.tabs.onUpdated.addListener((_id, info, tab) => {
  if (tab.active && (info.status === "complete" || info.url || info.title)) {
    clearTimeout(refreshPage.t);
    refreshPage.t = setTimeout(refreshPage, 300);
  }
});
chrome.runtime.onMessage.addListener((msg) => {
  if (msg?.type === "pawn-notes-changed") refreshAll();
});

(async () => {
  const { settings = {} } = await chrome.storage.local.get("settings");
  await initActivity();
  if (!settings.apiToken) {
    setStatus("unset");
    await openOverlay("setup");
  }
  await refreshAll();
  await loadSettingsForm();
  paintRecording(await api("trailStatus").catch(() => null));
})();
