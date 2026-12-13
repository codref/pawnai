/**
 * Trail: the browsing history recorder (docs/BROWSER_COMPANION.md#trail).
 *
 * Loaded after background.js (Chrome: importScripts at its end; Firefox:
 * background.scripts) and uses its loadSettings / apiFetch / isPageUrl.
 *
 * Every http(s) visit becomes {id, url, title, visited_at, left_at, dwell_s}:
 * dwell only counts while the tab is in front, its window focused and the
 * user not idle. Visits are sent in batches (open ones too, so the history is
 * live; the server is idempotent by visit id) and kept in a local queue while
 * the server is away. Once a visit's dwell passes web_trail.dwell_text_s the
 * page is asked for its rendered HTML once and sent for search.
 *
 * Never recorded: incognito tabs, non-http pages, the Pawn server and portal,
 * hosts on the server's denylist, and anything while Recording is off.
 */

const TRAIL_ALARM = "pawn-trail";
const TRAIL_QUEUE_MAX = 2000;
const TRAIL_BATCH = 200;
const TRAIL_CFG_TTL_MS = 10 * 60 * 1000;
const TRAIL_IDLE_S = 120;

/** In-memory mirror of chrome.storage.session.pawnTrail (the worker may sleep). */
let trail = null;
let trailLoading = null;
let trailTimer = 0;

function trailNow() {
  return Date.now();
}

async function trailState() {
  if (trail) return trail;
  if (!trailLoading) {
    trailLoading = chrome.storage.session.get("pawnTrail").then(({ pawnTrail }) => {
      trail = pawnTrail && typeof pawnTrail === "object" ? pawnTrail : {};
      trail.open = trail.open || {};
      trail.front = trail.front ?? null;
      trail.idle = !!trail.idle;
      return trail;
    });
  }
  return trailLoading;
}

function trailSave() {
  if (trail) chrome.storage.session.set({ pawnTrail: trail }).catch(() => {});
}

/** Server-side switch, dwell threshold and denylist (cached). */
async function trailConfig(force = false) {
  const { trailCfg } = await chrome.storage.local.get("trailCfg");
  if (!force && trailCfg && trailNow() - (trailCfg.fetched || 0) < TRAIL_CFG_TTL_MS) return trailCfg;
  try {
    const got = await apiFetch("GET", "/v1/web/trail/config");
    const next = { ...got, fetched: trailNow() };
    await chrome.storage.local.set({ trailCfg: next });
    return next;
  } catch (_) {
    return trailCfg || { enabled: true, dwell_text_s: 20, denylist: [], fetched: 0 };
  }
}

async function trailRecording() {
  const { settings = {} } = await chrome.storage.local.get("settings");
  return settings.recording !== false && !!String(settings.apiToken || "").trim();
}

function trailHostDenied(host, patterns) {
  host = String(host || "").toLowerCase().replace(/^\.+|\.+$/g, "");
  if (!host) return true;
  for (const raw of patterns || []) {
    const pat = String(raw || "").trim().toLowerCase();
    if (!pat) continue;
    if (pat.startsWith("*.") && (host === pat.slice(2) || host.endsWith(pat.slice(1)))) return true;
    if (host === pat) return true;
    if (pat.includes("*") || pat.includes("?")) {
      const re = new RegExp(`^${pat.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".")}$`);
      if (re.test(host)) return true;
    }
  }
  return false;
}

function trailOrigin(url) {
  try {
    return new URL(url).origin;
  } catch (_) {
    return "";
  }
}

/** Whether *tab* (on *url*) may be recorded at all. */
async function trailAllowed(tab, url) {
  if (!tab || tab.incognito || !isPageUrl(url)) return false;
  if (!(await trailRecording())) return false;
  const cfg = await trailConfig();
  if (cfg.enabled === false) return false;
  const s = await loadSettings();
  const origin = trailOrigin(url);
  if (origin && (origin === trailOrigin(s.serverUrl) || origin === trailOrigin(s.portalUrl))) return false;
  let host = "";
  try {
    host = new URL(url).hostname;
  } catch (_) {
    return false;
  }
  return !trailHostDenied(host, cfg.denylist);
}

function trailBare(url) {
  return String(url || "").split("#")[0];
}

function trailDwellMs(v, at = trailNow()) {
  return v.activeMs + (v.activeSince ? Math.max(0, at - v.activeSince) : 0);
}

function trailRecord(v, at = trailNow()) {
  return {
    id: v.id,
    url: v.url,
    title: v.title || "",
    visited_at: new Date(v.start).toISOString(),
    left_at: v.left ? new Date(v.left).toISOString() : null,
    dwell_s: Math.round(trailDwellMs(v, at) / 1000),
    referrer: v.referrer || "",
    transition: v.transition || "",
    device: v.device || "",
  };
}

async function trailEnqueue(records) {
  if (!records.length) return;
  const { trailQueue = [] } = await chrome.storage.local.get("trailQueue");
  const byId = new Map(trailQueue.map((r) => [r.id, r]));
  for (const r of records) byId.set(r.id, r);
  const next = [...byId.values()].slice(-TRAIL_QUEUE_MAX);
  await chrome.storage.local.set({ trailQueue: next });
}

/** Close the open visit of *tabId* (navigated away, closed). */
async function trailClose(tabId, at = trailNow()) {
  const st = await trailState();
  const v = st.open[tabId];
  if (!v) return;
  if (v.activeSince) {
    v.activeMs += Math.max(0, at - v.activeSince);
    v.activeSince = null;
  }
  v.left = at;
  delete st.open[tabId];
  trailSave();
  await trailEnqueue([trailRecord(v, at)]);
}

/** Start a visit in *tab* on *url* (closing the previous one there). */
async function trailOpen(tab, url) {
  const st = await trailState();
  const prev = st.open[tab.id];
  if (prev && trailBare(prev.url) === trailBare(url)) {
    if (tab.title) prev.title = tab.title;
    trailSave();
    return;
  }
  const referrer = prev?.url || "";
  if (prev) await trailClose(tab.id);
  if (!(await trailAllowed(tab, url))) return;
  let opener = "";
  if (!referrer && tab.openerTabId != null) {
    opener = (await chrome.tabs.get(tab.openerTabId).catch(() => null))?.url || "";
  }
  const front = st.front === tab.id && !st.idle;
  st.open[tab.id] = {
    id: crypto.randomUUID(),
    url,
    title: tab.title || "",
    start: trailNow(),
    activeMs: 0,
    activeSince: front ? trailNow() : null,
    left: null,
    referrer: isPageUrl(referrer || opener) ? referrer || opener : "",
    transition: referrer ? "link" : opener ? "new_tab" : "",
    device: navigator.userAgent.includes("Firefox") ? "firefox" : "chrome",
    textSent: false,
  };
  trailSave();
  trailSchedule();
}

/** Move "in front" to *tabId* (null: nothing is: window blurred, user idle). */
async function trailFront(tabId) {
  const st = await trailState();
  const at = trailNow();
  for (const [id, v] of Object.entries(st.open)) {
    const on = tabId != null && Number(id) === tabId && !st.idle;
    if (!on && v.activeSince) {
      v.activeMs += Math.max(0, at - v.activeSince);
      v.activeSince = null;
    } else if (on && !v.activeSince) {
      v.activeSince = at;
    }
  }
  st.front = tabId;
  trailSave();
  await trailCheckText();
  trailSchedule();
}

/** While the worker is awake, check the dwell threshold when it would pass. */
async function trailSchedule() {
  clearTimeout(trailTimer);
  const st = await trailState();
  const v = st.front != null ? st.open[st.front] : null;
  if (!v || v.textSent || !v.activeSince) return;
  const cfg = await trailConfig();
  const left = Number(cfg.dwell_text_s || 20) * 1000 - trailDwellMs(v);
  trailTimer = setTimeout(() => trailCheckText().catch(() => {}), Math.max(1000, left + 250));
}

/** Send the page text of visits that passed the dwell threshold (once each). */
async function trailCheckText() {
  const st = await trailState();
  const cfg = await trailConfig();
  const need = Number(cfg.dwell_text_s || 20) * 1000;
  for (const [tabId, v] of Object.entries(st.open)) {
    if (v.textSent || trailDwellMs(v) < need) continue;
    v.textSent = true;
    trailSave();
    try {
      const got = await chrome.tabs.sendMessage(Number(tabId), { type: "pawn-page-content" });
      if (!got?.ok) continue;
      await apiFetch("POST", "/v1/web/pages/text", {
        url: v.url,
        title: v.title || "",
        html: got.html || "",
        text: got.page_text || "",
      });
    } catch (err) {
      // No content script there (a PDF, a store page) or no readable text: skip it.
      if (!/no readable text|not recorded/i.test(String(err?.message))) console.debug("Pawn trail text:", err);
    }
  }
}

/** Send closed visits from the queue plus snapshots of the open ones. */
async function trailFlush() {
  if (!(await trailRecording())) return;
  const st = await trailState();
  const { trailQueue = [] } = await chrome.storage.local.get("trailQueue");
  const open = Object.values(st.open).map((v) => trailRecord(v));
  const all = [...trailQueue, ...open];
  if (!all.length) return;
  for (let i = 0; i < all.length; i += TRAIL_BATCH) {
    const batch = all.slice(i, i + TRAIL_BATCH);
    try {
      await apiFetch("POST", "/v1/web/visits", { visits: batch });
    } catch (err) {
      if (/off \(web_trail/i.test(String(err?.message))) {
        // Turned off on the server: drop what is pending, stop until it is on again.
        await chrome.storage.local.set({ trailQueue: [] });
        await trailConfig(true);
      }
      return; // server away: keep the queue
    }
    const sent = new Set(batch.map((r) => r.id));
    const { trailQueue: now = [] } = await chrome.storage.local.get("trailQueue");
    await chrome.storage.local.set({ trailQueue: now.filter((r) => !sent.has(r.id)) });
  }
  await chrome.storage.local.set({ trailLastSync: trailNow() });
}

/** Recording switched off: close everything open, forget unsent visits. */
async function trailStop() {
  const st = await trailState();
  st.open = {};
  trailSave();
  await chrome.storage.local.set({ trailQueue: [] });
}

async function trailSync() {
  const tabs = await chrome.tabs.query({});
  for (const t of tabs) if (t.id != null && isPageUrl(t.url) && t.status === "complete") await trailOpen(t, t.url);
  const [front] = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  await trailFront(front?.id ?? null);
}

// ── Wiring ───────────────────────────────────────────────────────────────────

chrome.alarms.create(TRAIL_ALARM, { periodInMinutes: 1 });
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name !== TRAIL_ALARM) return;
  trailCheckText()
    .then(trailFlush)
    .catch((err) => console.debug("Pawn trail:", err));
});

chrome.tabs.onUpdated.addListener((tabId, info, tab) => {
  if (info.url || info.status === "complete") {
    const url = info.url || tab.url;
    if (isPageUrl(url)) trailOpen(tab, url).catch(() => {});
    else trailClose(tabId).catch(() => {});
  } else if (info.title) {
    trailState().then((st) => {
      if (st.open[tabId]) {
        st.open[tabId].title = info.title;
        trailSave();
      }
    });
  }
});

chrome.tabs.onRemoved.addListener((tabId) => trailClose(tabId).catch(() => {}));
chrome.tabs.onActivated.addListener(({ tabId }) => trailFront(tabId).catch(() => {}));

chrome.windows.onFocusChanged.addListener(async (windowId) => {
  if (windowId === chrome.windows.WINDOW_ID_NONE) return trailFront(null).catch(() => {});
  const [tab] = await chrome.tabs.query({ active: true, windowId });
  trailFront(tab?.id ?? null).catch(() => {});
});

if (chrome.idle?.onStateChanged) {
  chrome.idle.setDetectionInterval(TRAIL_IDLE_S);
  chrome.idle.onStateChanged.addListener(async (state) => {
    const st = await trailState();
    st.idle = state !== "active";
    trailSave();
    if (st.idle) await trailFront(null);
    else await trailSync();
  });
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local" || !changes.settings) return;
  const was = changes.settings.oldValue?.recording !== false;
  const now = changes.settings.newValue?.recording !== false;
  if (was && !now) trailStop().catch(() => {});
  if (!was && now) trailSync().catch(() => {});
});

chrome.runtime.onStartup?.addListener(() => trailSync().catch(() => {}));
chrome.runtime.onInstalled.addListener(() => trailSync().catch(() => {}));

/** Rail ops (background.js routes `pawn-api` ops through OPS). */
Object.assign(OPS, {
  trailStatus: async () => {
    const { trailQueue = [], trailLastSync = 0 } = await chrome.storage.local.get(["trailQueue", "trailLastSync"]);
    const cfg = await trailConfig();
    return {
      recording: await trailRecording(),
      server_enabled: cfg.enabled !== false,
      pending: trailQueue.length,
      last_sync: trailLastSync || null,
    };
  },
  trailSetRecording: async (m) => {
    const { settings = {} } = await chrome.storage.local.get("settings");
    await chrome.storage.local.set({ settings: { ...settings, recording: !!m.on } });
    return { recording: !!m.on };
  },
  trailSearch: (m) =>
    apiFetch("GET", `/v1/web/search?${q({ q: m.q || "", limit: m.limit || 30 })}`),
  trailVisits: (m) => {
    const params = { limit: m.limit || 150 };
    if (m.from) params.from = m.from;
    if (m.to) params.to = m.to;
    if (m.q) params.q = m.q;
    return apiFetch("GET", `/v1/web/visits?${q(params)}`);
  },
  trailForget: async (m) => {
    const body = {};
    if (m.domain) body.domain = m.domain;
    if (m.from) body.from = m.from;
    if (m.to) body.to = m.to;
    // Unsent visits on that site go too.
    if (m.domain) {
      const { trailQueue = [] } = await chrome.storage.local.get("trailQueue");
      const d = String(m.domain).toLowerCase();
      const keep = trailQueue.filter((r) => {
        let h = "";
        try {
          h = new URL(r.url).hostname.toLowerCase();
        } catch (_) {
          /* keep */
        }
        return !(h === d || h.endsWith(`.${d}`) || h === `www.${d}`);
      });
      await chrome.storage.local.set({ trailQueue: keep });
      const st = await trailState();
      for (const [tabId, v] of Object.entries(st.open)) {
        const h = trailOrigin(v.url).replace(/^https?:\/\/(www\.)?/, "").replace(/:\d+$/, "");
        if (h === d || h.endsWith(`.${d}`)) delete st.open[tabId];
      }
      trailSave();
    }
    return apiFetch("POST", "/v1/web/forget", body);
  },
  trailPageDelete: (m) => apiFetch("DELETE", `/v1/web/pages/${encodeURIComponent(m.id)}`),
});
