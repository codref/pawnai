/**
 * Pawn Companion background: API client, context menus, keyboard commands,
 * region clips and the side panel / sidebar.
 *
 * Content scripts (content/companion.js) and the rail (rail.js) never call
 * the server themselves: they send {type: "pawn-api", op, ...} here, so the
 * token stays in one place and only the operations below can be reached.
 *
 * Chrome loads this as a service worker (and the site connectors from
 * connectors/device.js); Firefox as background.scripts, without connectors.
 */

if (typeof importScripts === "function") {
  try {
    importScripts("connectors/device.js");
  } catch (err) {
    console.warn("Pawn: connectors unavailable", err);
  }
}

const MENU_NOTE = "pawn-note";
const MENU_TASK = "pawn-task";
const MENU_ASK = "pawn-ask";
const MENU_LIBRARY = "pawn-library";
const MENU_CLIP = "pawn-clip";
/** Selection-bar actions the menus and commands start in the page. */
const PAGE_ACTIONS = { [MENU_NOTE]: "note", [MENU_TASK]: "task", [MENU_ASK]: "ask", [MENU_LIBRARY]: "library" };
const DEFAULT_SERVER = "http://127.0.0.1:8000";

let clipBusy = false;

// ── Settings / API ───────────────────────────────────────────────────────────

async function loadSettings() {
  const { settings = {} } = await chrome.storage.local.get("settings");
  const serverUrl = String(settings.serverUrl || DEFAULT_SERVER).replace(/\/+$/, "");
  return {
    serverUrl,
    apiToken: String(settings.apiToken || "").trim(),
    portalUrl: String(settings.portalUrl || `${serverUrl}/portal/`),
    popover: settings.popover !== false,
    quietHosts: Array.isArray(settings.quietHosts) ? settings.quietHosts : [],
  };
}

async function apiFetch(method, path, body) {
  const { serverUrl, apiToken } = await loadSettings();
  if (!apiToken) throw new Error("Set the server URL and API token in the Pawn rail settings");
  const headers = { Authorization: `Bearer ${apiToken}`, Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const resp = await fetch(`${serverUrl}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (resp.status === 204) return null;
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch (_) {
    data = null;
  }
  if (!resp.ok) {
    const detail = data && (data.detail || data.error);
    throw new Error(typeof detail === "string" ? detail : `HTTP ${resp.status}`);
  }
  return data;
}

const q = (params) => new URLSearchParams(params).toString();

/** The operations content scripts and the rail may ask for. */
const OPS = {
  settings: async () => {
    const s = await loadSettings();
    return {
      serverUrl: s.serverUrl,
      portalUrl: s.portalUrl,
      popover: s.popover,
      quietHosts: s.quietHosts,
      configured: !!s.apiToken,
    };
  },
  ping: async () => {
    await apiFetch("GET", `/v1/web/notes?${q({ limit: 1 })}`);
    return { ok: true };
  },
  page: (m) => apiFetch("GET", `/v1/web/page?${q({ url: m.url })}`),
  notesFor: (m) => apiFetch("GET", `/v1/web/notes?${q({ url: m.url })}`),
  recent: (m) => apiFetch("GET", `/v1/web/notes?${q({ q: m.q || "", limit: m.limit || 60 })}`),
  noteCreate: async (m) => {
    const note = await apiFetch("POST", "/v1/web/notes", m.note);
    notesChanged(note.page_url || m.note.url);
    return note;
  },
  noteUpdate: async (m) => {
    const note = await apiFetch("PATCH", `/v1/web/notes/${encodeURIComponent(m.id)}`, m.patch);
    notesChanged(note.page_url);
    return note;
  },
  noteDelete: async (m) => {
    await apiFetch("DELETE", `/v1/web/notes/${encodeURIComponent(m.id)}`);
    notesChanged(m.url || "");
    return { ok: true };
  },
  /** Save the page; `html` is the rendered page (logged-in pages work). */
  librarySave: (m) =>
    apiFetch("POST", "/v1/portal/library", {
      url: m.url,
      selection: m.selection || "",
      html: m.html || "",
      title: m.title || "",
      origin: { kind: "browser" },
    }),
  libraryLookup: (m) => apiFetch("GET", `/v1/portal/library/lookup?${q({ url: m.url })}`),
  /** A Day check from the page: {text, date: today|tomorrow|YYYY-MM-DD, source}. */
  taskCreate: (m) =>
    apiFetch("POST", "/v1/planner/checks", {
      text: m.text || "",
      date: m.date || "today",
      source: m.source || null,
    }),
  /** Ask Pawn: a portal chat about the page, then the portal on it. */
  ask: async (m) => {
    const quote = String(m.quote || "").trim();
    const origin = { kind: "web", ref: m.url, title: m.title || "" };
    if (quote) origin.quote = quote;
    if (m.html) origin.html = m.html;
    else if (m.page_text) origin.page_text = m.page_text;
    const title = quote ? `“${quote.slice(0, 50)}${quote.length > 50 ? "…" : ""}”` : m.title ? `Ask: ${m.title}` : "Ask about a page";
    const chat = await apiFetch("POST", "/v1/portal/chats", { title, origin });
    await openPortal(`#/chat/${encodeURIComponent(chat.id)}${m.question ? `?${q({ draft: m.question })}` : ""}`);
    return { id: chat.id };
  },
};

/** Focus the portal tab (or open one) on *hash*. */
async function openPortal(hash) {
  const { portalUrl } = await loadSettings();
  const base = portalUrl.replace(/#.*$/, "");
  const url = `${base}${hash || ""}`;
  const tabs = await chrome.tabs.query({});
  const tab = tabs.find((t) => String(t.url || "").split("#")[0] === base);
  if (tab?.id != null) {
    await chrome.tabs.update(tab.id, { url, active: true });
    if (tab.windowId != null) await chrome.windows.update(tab.windowId, { focused: true }).catch(() => {});
    return;
  }
  await chrome.tabs.create({ url, active: true });
}

/** Tell every page and the rail that notes changed (they refetch what they show). */
function notesChanged(url) {
  const msg = { type: "pawn-notes-changed", url: url || "" };
  chrome.runtime.sendMessage(msg).catch(() => {});
  chrome.tabs.query({}).then((tabs) => {
    for (const t of tabs) if (t.id != null && isPageUrl(t.url)) chrome.tabs.sendMessage(t.id, msg).catch(() => {});
  });
}

// ── Tabs ─────────────────────────────────────────────────────────────────────

function isPageUrl(url) {
  return /^https?:/i.test(url || "");
}

/** The focused web tab (the side panel's own window queries are unreliable). */
async function activeContentTab() {
  const focused = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  let tab = focused.find((t) => t.id != null && isPageUrl(t.url));
  if (tab) return tab;
  const active = await chrome.tabs.query({ active: true });
  tab = active.find((t) => t.id != null && isPageUrl(t.url));
  return tab || focused[0] || active[0] || null;
}

/** Ensure the companion runs in *tab* (tabs opened before install have none). */
async function ensureCompanion(tab) {
  if (!tab?.id || !isPageUrl(tab.url)) {
    throw new Error("Open an ordinary http(s) page first");
  }
  try {
    const pong = await chrome.tabs.sendMessage(tab.id, { type: "pawn-ping" });
    if (pong?.ok) return;
  } catch (_) {
    /* not injected yet */
  }
  await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["content/highlights.css"] });
  await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    files: ["content/anchoring.js", "content/companion.js"],
  });
}

async function openUi(tab) {
  if (tab?.id != null && chrome.sidePanel?.open) {
    try {
      await chrome.sidePanel.open({ tabId: tab.id });
      return;
    } catch (_) {
      /* fall through */
    }
  }
  if (chrome.sidebarAction?.open) {
    try {
      await chrome.sidebarAction.open();
    } catch (_) {
      /* View → Sidebar → Pawn Companion */
    }
  }
}

/** Open *url* (reuse a tab already on it), then focus note *noteId* there. */
async function openAt(url, noteId) {
  const tabs = await chrome.tabs.query({});
  const bare = (u) => String(u || "").split("#")[0];
  let tab = tabs.find((t) => bare(t.url) === bare(url));
  if (tab) {
    await chrome.tabs.update(tab.id, { active: true });
    if (tab.windowId != null) await chrome.windows.update(tab.windowId, { focused: true }).catch(() => {});
    if (noteId) chrome.tabs.sendMessage(tab.id, { type: "pawn-focus-note", id: noteId }).catch(() => {});
    return;
  }
  tab = await chrome.tabs.create({ url, active: true });
  if (noteId) {
    const { pawnFocus = {} } = await chrome.storage.session.get("pawnFocus");
    pawnFocus[tab.id] = noteId;
    await chrome.storage.session.set({ pawnFocus });
  }
}

async function takeFocus(tabId) {
  const { pawnFocus = {} } = await chrome.storage.session.get("pawnFocus");
  const id = pawnFocus[tabId] || "";
  if (id) {
    delete pawnFocus[tabId];
    await chrome.storage.session.set({ pawnFocus });
  }
  return id;
}

// ── Region clip ──────────────────────────────────────────────────────────────

/** Firefox may hold back host access until asked. */
async function ensureTabAccess(tab) {
  if (!chrome.permissions?.contains || !tab?.url) return;
  try {
    const all = await chrome.permissions.contains({ origins: ["<all_urls>"] });
    if (all) return;
    const origin = new URL(tab.url).origin + "/*";
    if (await chrome.permissions.contains({ origins: [origin] })) return;
    if (chrome.permissions.request && !(await chrome.permissions.request({ origins: ["<all_urls>"] }))) {
      throw new Error("Allow Pawn Companion to access websites (about:addons → Permissions)");
    }
  } catch (err) {
    if (/Allow Pawn/.test(String(err?.message))) throw err;
  }
}

/** Drag a region on a frozen screenshot (mode region) or take the whole
 *  visible area (mode visible); the page's note editor opens with the image. */
async function clip(mode) {
  if (clipBusy) throw new Error("A clip is already in progress");
  clipBusy = true;
  try {
    const tab = await activeContentTab();
    await ensureCompanion(tab);
    await ensureTabAccess(tab);
    let image;
    if (mode === "visible") {
      const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "jpeg", quality: 90 });
      image = { data_base64: String(dataUrl).split(",", 2)[1] || "", media_type: "image/jpeg" };
    } else {
      const dataUrl = await chrome.tabs.captureVisibleTab(tab.windowId, { format: "png" });
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content/region.js"] });
      const picked = await chrome.tabs.sendMessage(tab.id, { type: "pawn-region-pick", dataUrl });
      if (!picked?.ok) throw new Error(picked?.error || "Cancelled");
      image = { data_base64: picked.data_base64, media_type: "image/png" };
    }
    if (!image.data_base64) throw new Error("The clip came back empty");
    await chrome.tabs.sendMessage(tab.id, { type: "pawn-note-image", image });
    return { ok: true };
  } finally {
    clipBusy = false;
  }
}

/** Start a selection-bar action (note | task | ask | library) in the page. */
async function startAction(act) {
  const tab = await activeContentTab();
  await ensureCompanion(tab);
  const res = await chrome.tabs.sendMessage(tab.id, { type: "pawn-action", act });
  if (res && res.ok === false) throw new Error(res.error || `${act} failed`);
  return res?.data ?? null;
}

const startNote = () => startAction("note");

function benign(err) {
  return /cancelled|too small|already in progress/i.test(String(err?.message || err));
}

// ── Wiring ───────────────────────────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({ id: MENU_NOTE, title: "Pawn: note on selection", contexts: ["selection"] });
    chrome.contextMenus.create({ id: MENU_TASK, title: "Pawn: task from selection", contexts: ["selection"] });
    chrome.contextMenus.create({ id: MENU_ASK, title: "Pawn: ask about this", contexts: ["selection", "page"] });
    chrome.contextMenus.create({ id: MENU_LIBRARY, title: "Pawn: save page to library", contexts: ["selection", "page"] });
    chrome.contextMenus.create({ id: MENU_CLIP, title: "Pawn: clip a region", contexts: ["page", "image"] });
  });
  // Chrome: the toolbar button opens the rail.
  chrome.sidePanel?.setPanelBehavior?.({ openPanelOnActionClick: true }).catch(() => {});
});

if (!chrome.sidePanel?.setPanelBehavior) {
  chrome.action.onClicked.addListener((tab) => openUi(tab));
}

chrome.contextMenus.onClicked.addListener((info) => {
  const act = PAGE_ACTIONS[info.menuItemId];
  const run = info.menuItemId === MENU_CLIP ? clip("region") : act ? startAction(act) : null;
  run?.catch((err) => benign(err) || console.warn("Pawn:", err));
});

// Commands share the menu ids (pawn-note, pawn-task, pawn-ask, pawn-library, pawn-clip).
chrome.commands?.onCommand.addListener((command) => {
  const act = PAGE_ACTIONS[command];
  const run = command === MENU_CLIP ? clip("region") : act ? startAction(act) : null;
  run?.catch((err) => benign(err) || console.warn("Pawn:", err));
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  const reply = (promise) => {
    promise
      .then((data) => sendResponse({ ok: true, data }))
      .catch((err) => sendResponse({ ok: false, error: String(err?.message || err) }));
    return true;
  };
  switch (msg?.type) {
    case "pawn-api": {
      const op = OPS[msg.op];
      if (!op) {
        sendResponse({ ok: false, error: `unknown op ${msg.op}` });
        return false;
      }
      return reply(Promise.resolve().then(() => op(msg)));
    }
    case "pawn-clip":
      return reply(clip(msg.mode === "visible" ? "visible" : "region"));
    case "pawn-note-start":
      return reply(startNote());
    case "pawn-action":
      return reply(startAction(String(msg.act || "note")));
    case "pawn-open":
      return reply(openAt(String(msg.url || ""), String(msg.noteId || "")));
    case "pawn-open-portal":
      return reply(
        loadSettings().then((s) => chrome.tabs.create({ url: s.portalUrl, active: true }).then(() => true)),
      );
    case "pawn-focus-take":
      return reply(takeFocus(sender.tab?.id));
    case "pawn-active-tab":
      return reply(activeContentTab().then((t) => (t ? { id: t.id, url: t.url || "", title: t.title || "" } : null)));
    case "pawn-tab-message":
      // The rail talks to the page it sits beside (focus a note, read the selection).
      return reply(
        activeContentTab().then(async (t) => {
          if (!t?.id || !isPageUrl(t.url)) return null;
          await ensureCompanion(t);
          return chrome.tabs.sendMessage(t.id, msg.payload);
        }),
      );
    default:
      return false;
  }
});

// Browsing history recorder (Trail). Firefox loads it from background.scripts.
if (typeof importScripts === "function") {
  try {
    importScripts("trail.js");
  } catch (err) {
    console.warn("Pawn: trail unavailable", err);
  }
}
