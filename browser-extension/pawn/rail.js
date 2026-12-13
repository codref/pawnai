/**
 * The Pawn rail (Chrome side panel / Firefox sidebar): this page's notes and
 * library state, recent notes everywhere, settings, and the "lend this
 * browser" switch for the site connectors. Every server call goes through the
 * background (`pawn-api` ops in background.js).
 */
const $ = (id) => document.getElementById(id);
const COLOR = { yellow: "#ffd500", green: "#4caf50", blue: "#2196f3", pink: "#e91e63", purple: "#9c27b0" };
const isFirefox = location.protocol === "moz-extension:";

const state = { tab: null, page: null, orphans: [], recentQ: "" };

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
    const st = await bg("pawn-tab-message", { payload: { type: "pawn-page-state" } }).catch(() => null);
    const res = await api("librarySave", { url: state.tab.url, selection: st?.selection || "" });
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

// ── Activity: what the extension did for Pawn (connectors/device.js log) ───────
const activity = { lines: [] };

function paintActivity() {
  const lines = activity.lines;
  $("activity-count").textContent = lines.length ? `(${lines.length})` : "";
  if (!$("activity").open) return;
  const stamp = (t) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  $("activity-list").replaceChildren(
    ...lines
      .slice(-150)
      .reverse()
      .map((e) => {
        const li = document.createElement("li");
        li.className = `is-${e.level || "info"}`;
        const time = document.createElement("time");
        time.textContent = stamp(e.at);
        time.title = new Date(e.at).toLocaleString();
        li.append(time, ` ${e.cmd ? `[${e.cmd.slice(0, 8)}] ` : ""}${e.msg}`);
        return li;
      })
  );
}

async function initActivity() {
  const { pawnLog = [] } = await chrome.storage.local.get("pawnLog");
  activity.lines = Array.isArray(pawnLog) ? pawnLog : [];
  paintActivity();
}

$("activity").addEventListener("toggle", paintActivity);
$("activity-copy").addEventListener("click", async () => {
  const asText = (e) =>
    `${new Date(e.at).toISOString()} ${e.level || "info"}${e.cmd ? ` [${e.cmd.slice(0, 8)}]` : ""} ${e.msg}`;
  await navigator.clipboard.writeText(activity.lines.map(asText).join("\n")).catch(() => {});
});
$("activity-clear").addEventListener("click", () => void chrome.storage.local.set({ pawnLog: [] }));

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

$("btn-settings").addEventListener("click", async () => {
  const panel = $("settings");
  panel.hidden = !panel.hidden;
  $("btn-settings").setAttribute("aria-expanded", String(!panel.hidden));
  if (!panel.hidden) await loadSettingsForm();
});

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
  if (changes.pawnLog) {
    activity.lines = Array.isArray(changes.pawnLog.newValue) ? changes.pawnLog.newValue : [];
    paintActivity();
  }
});

// ── Follow the browser ──────────────────────────────────────────────────────
async function refreshAll() {
  await refreshPage();
  await refreshRecent();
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
  if (!settings.apiToken) {
    setStatus("unset");
    $("settings").hidden = false;
    $("btn-settings").setAttribute("aria-expanded", "true");
  }
  await refreshAll();
  await loadSettingsForm();
  await initActivity();
})();
