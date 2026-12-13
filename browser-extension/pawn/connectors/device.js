/**
 * Pawn device: lend this browser to Pawn for site connectors.
 *
 * Loaded by background.js (Chrome service worker, importScripts). When the
 * user turns on "Lend this browser to Pawn" in the side panel, the extension
 * registers itself as a Pawn device (kind desktop, platform pawn-extension,
 * capability "connector"), reports presence every 30 s and holds the
 * device command stream (SSE over fetch). Each `connector` command runs one
 * operation of connectors/outlook.main.js or connectors/copilot.main.js in a
 * tab and posts the JSON result. See docs/CONNECTORS.md.
 *
 * Storage (chrome.storage.local):
 *   lendBrowser: bool                 the user's switch
 *   pawnDevice: {id, token, server}   registration (per server URL)
 *   pawnDeviceStatus: {state, at, message, last}
 */
const PawnDevice = (() => {
  const ALARM = "pawn-device";
  const PLATFORM = "pawn-extension";
  const OUTLOOK_URL = "https://outlook.cloud.microsoft/calendar/view/week";
  const COPILOT_HOME = "https://copilot.cloud.microsoft/";
  const COPILOT_IDLE_MS = 10 * 60 * 1000;

  let streamAbort = null;
  let streaming = false;
  const queues = { outlook: Promise.resolve(), copilot: Promise.resolve() };

  // ── Settings / status ──────────────────────────────────────────────────────
  async function settings() {
    const { settings = {}, lendBrowser = false, pawnDevice = null } = await chrome.storage.local.get([
      "settings",
      "lendBrowser",
      "pawnDevice",
    ]);
    return {
      serverUrl: String(settings.serverUrl || "http://127.0.0.1:8000").replace(/\/+$/, ""),
      apiToken: String(settings.apiToken || "").trim(),
      lend: !!lendBrowser,
      device: pawnDevice,
    };
  }

  async function setStatus(stateName, message, extra) {
    const { pawnDeviceStatus = {} } = await chrome.storage.local.get("pawnDeviceStatus");
    await chrome.storage.local.set({
      pawnDeviceStatus: { ...pawnDeviceStatus, state: stateName, message: message || "", at: Date.now(), ...(extra || {}) },
    });
  }

  async function http(method, url, token, body) {
    const headers = { Accept: "application/json" };
    if (token) headers.Authorization = `Bearer ${token}`;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const resp = await fetch(url, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      const err = new Error(`${method} ${url.replace(/^https?:\/\/[^/]+/, "")}: HTTP ${resp.status} ${text.slice(0, 200)}`);
      err.status = resp.status;
      throw err;
    }
    const ct = resp.headers.get("content-type") || "";
    return ct.includes("application/json") ? resp.json() : {};
  }

  /** Register once per server; returns {id, token, server}. */
  async function ensureDevice(cfg) {
    if (cfg.device && cfg.device.id && cfg.device.server === cfg.serverUrl) {
      try {
        await http("GET", `${cfg.serverUrl}/v1/devices/${cfg.device.id}`, cfg.device.token);
        return cfg.device;
      } catch (err) {
        if (err.status !== 401 && err.status !== 404) throw err;
      }
    }
    if (!cfg.apiToken) throw new Error("Set the API token in settings first");
    const platform = await chrome.runtime.getPlatformInfo().catch(() => ({ os: "" }));
    const reg = await http("POST", `${cfg.serverUrl}/v1/devices/register`, cfg.apiToken, {
      name: `Chrome ${platform.os || ""} (Pawn extension)`.replace(/\s+/g, " ").trim(),
      kind: "desktop",
      platform: PLATFORM,
    });
    const device = { id: reg.device_id, token: reg.device_token, server: cfg.serverUrl };
    await http("PUT", `${cfg.serverUrl}/v1/devices/${device.id}`, device.token, { capabilities: ["connector"] });
    await chrome.storage.local.set({ pawnDevice: device });
    return device;
  }

  async function presence(cfg, device) {
    await http("POST", `${cfg.serverUrl}/v1/devices/${device.id}/presence`, device.token, { state: "active" });
  }

  // ── Command stream ─────────────────────────────────────────────────────────
  async function streamLoop(cfg, device) {
    if (streaming) return;
    streaming = true;
    streamAbort = new AbortController();
    try {
      const resp = await fetch(`${cfg.serverUrl}/v1/devices/${device.id}/commands/stream`, {
        headers: { Authorization: `Bearer ${device.token}`, Accept: "text/event-stream" },
        signal: streamAbort.signal,
      });
      if (!resp.ok || !resp.body) throw new Error(`stream HTTP ${resp.status}`);
      await setStatus("online", "Lending this browser to Pawn");
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        // Any extension API call keeps the MV3 service worker alive.
        chrome.runtime.getPlatformInfo().catch(() => {});
        buf += dec.decode(value, { stream: true });
        let cut;
        while ((cut = buf.indexOf("\n\n")) >= 0) {
          const block = buf.slice(0, cut);
          buf = buf.slice(cut + 2);
          let event = "message";
          const data = [];
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) data.push(line.slice(5).trim());
          }
          if (event === "cmd" && data.length) {
            let payload = null;
            try {
              payload = JSON.parse(data.join("\n"));
            } catch (_) {
              payload = null;
            }
            for (const cmd of (payload && payload.commands) || []) handle(cfg, device, cmd);
          }
        }
      }
    } catch (err) {
      if (!(err && err.name === "AbortError")) await setStatus("error", String(err.message || err));
    } finally {
      streaming = false;
      streamAbort = null;
    }
  }

  function handle(cfg, device, cmd) {
    const name = (cmd.args && cmd.args.connector) || "";
    const lane = queues[name] ? name : "outlook";
    // One operation at a time per site: they share tabs.
    queues[lane] = queues[lane].then(() => runAndReport(cfg, device, cmd)).catch(() => {});
  }

  async function runAndReport(cfg, device, cmd) {
    const base = `${cfg.serverUrl}/v1/devices/${device.id}/commands/${cmd.id}`;
    let body;
    try {
      if (cmd.tool !== "connector") throw new Error(`this browser only runs connector commands, not ${cmd.tool}`);
      const progress = (result) => http("POST", `${base}/progress`, device.token, result).catch(() => {});
      const result = await runConnector(cmd.args || {}, progress);
      body = { status: "ok", result };
    } catch (err) {
      body = { status: "error", message: String((err && err.message) || err).slice(0, 900) };
    }
    await setStatus("online", "", { last: { op: `${cmd.args && cmd.args.connector}.${cmd.args && cmd.args.op}`, status: body.status, at: Date.now() } });
    try {
      await http("POST", `${base}/result`, device.token, body);
    } catch (err) {
      await setStatus("error", `could not post a result: ${err.message || err}`);
    }
  }

  // ── Tabs ───────────────────────────────────────────────────────────────────
  function waitComplete(tabId, ms) {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        chrome.tabs.onUpdated.removeListener(listener);
        reject(new Error("the page did not finish loading"));
      }, ms);
      function listener(id, info) {
        if (id === tabId && info.status === "complete") {
          clearTimeout(timer);
          chrome.tabs.onUpdated.removeListener(listener);
          resolve();
        }
      }
      chrome.tabs.onUpdated.addListener(listener);
      chrome.tabs.get(tabId).then((t) => {
        if (t && t.status === "complete") {
          clearTimeout(timer);
          chrome.tabs.onUpdated.removeListener(listener);
          resolve();
        }
      }).catch(() => {});
    });
  }

  function checkSignIn(tab, what) {
    const url = String((tab && (tab.url || tab.pendingUrl)) || "");
    if (/login\.microsoftonline\.com|login\.live\.com|\/login|signin/i.test(url)) {
      throw new Error(`${what} is not signed in in this browser: sign in there and try again`);
    }
  }

  /** Call api[method](arg) in the page's MAIN world (injecting the script if missing). */
  async function pageCall(tabId, key, file, method, arg) {
    const run = async () => {
      const [res] = await chrome.scripting.executeScript({
        target: { tabId },
        world: "MAIN",
        func: async (k, m, a) => {
          const api = window[Symbol.for(k)];
          if (!api) return { missing: true };
          try {
            return { ok: true, value: await api[m](a) };
          } catch (e) {
            return { ok: false, error: String((e && e.message) || e) };
          }
        },
        args: [key, method, arg === undefined ? null : arg],
      });
      return (res && res.result) || { ok: false, error: "no result from the page" };
    };
    let out = await run();
    if (out.missing) {
      await chrome.scripting.executeScript({ target: { tabId }, world: "MAIN", files: [file] });
      out = await run();
    }
    if (out.missing) throw new Error("connector script could not load in the page");
    if (!out.ok) throw new Error(out.error || "connector failed");
    return out.value;
  }

  async function withFreshTab(url, what, fn) {
    const tab = await chrome.tabs.create({ url, active: false });
    try {
      await waitComplete(tab.id, 60000);
      const now = await chrome.tabs.get(tab.id);
      checkSignIn(now, what);
      return await fn(tab.id);
    } finally {
      chrome.tabs.remove(tab.id).catch(() => {});
    }
  }

  // Copilot keeps one tab between questions (the thread stays open).
  async function copilotTab(target) {
    const { pawnCopilotTab = null } = await chrome.storage.session.get("pawnCopilotTab");
    let tab = null;
    if (pawnCopilotTab) tab = await chrome.tabs.get(pawnCopilotTab).catch(() => null);
    const want = new URL(target);
    if (!tab) {
      tab = await chrome.tabs.create({ url: target, active: false });
      await chrome.storage.session.set({ pawnCopilotTab: tab.id });
      await waitComplete(tab.id, 60000);
    } else {
      const have = new URL(tab.url || "about:blank");
      const samePlace =
        have.hostname === want.hostname &&
        (want.pathname === "/" ? !/\/chat\/conversation\//.test(have.pathname) : have.pathname === want.pathname);
      if (!samePlace) {
        await chrome.tabs.update(tab.id, { url: target });
        await new Promise((r) => setTimeout(r, 300));
        await waitComplete(tab.id, 60000);
      }
    }
    checkSignIn(await chrome.tabs.get(tab.id), "Copilot");
    chrome.alarms.create("pawn-copilot-idle", { when: Date.now() + COPILOT_IDLE_MS });
    return tab.id;
  }

  async function closeCopilotTab() {
    const { pawnCopilotTab = null } = await chrome.storage.session.get("pawnCopilotTab");
    if (pawnCopilotTab) chrome.tabs.remove(pawnCopilotTab).catch(() => {});
    await chrome.storage.session.remove("pawnCopilotTab");
  }

  // ── Connectors ─────────────────────────────────────────────────────────────
  async function runConnector(call, progress) {
    const { connector, op } = call;
    const args = call.args || {};
    if (connector === "outlook") {
      const file = "connectors/outlook.main.js";
      const key = "pawn.connector.outlook";
      const method = { health: "health", "calendar.range": "range", "calendar.event": "event" }[op];
      if (!method) throw new Error(`outlook has no op ${op}`);
      return withFreshTab(OUTLOOK_URL, "Outlook", (tabId) => pageCall(tabId, key, file, method, args));
    }
    if (connector === "copilot") {
      const file = "connectors/copilot.main.js";
      const key = "pawn.connector.copilot";
      if (op === "health") {
        const tabId = await copilotTab(COPILOT_HOME);
        return pageCall(tabId, key, file, "health", {});
      }
      if (op !== "ask") throw new Error(`copilot has no op ${op}`);
      const target =
        !args.new_chat && args.conversation_id
          ? `https://copilot.cloud.microsoft/chat/conversation/${encodeURIComponent(args.conversation_id)}`
          : COPILOT_HOME;
      const tabId = await copilotTab(target);
      const { token } = await pageCall(tabId, key, file, "start", { text: args.text });
      const until = Date.now() + 1000 * Math.max(20, Number(args.timeout_s) || 180);
      let lastSent = "";
      let lastAt = 0;
      while (Date.now() < until) {
        await new Promise((r) => setTimeout(r, 1000));
        chrome.runtime.getPlatformInfo().catch(() => {});
        const st = await pageCall(tabId, key, file, "status", { token });
        if (st.done) return st.result;
        if (st.text && st.text !== lastSent && Date.now() - lastAt > 2500) {
          lastSent = st.text;
          lastAt = Date.now();
          progress({ text: st.text.slice(0, 20000), conversation_id: st.conversation_id || "" });
        }
      }
      return pageCall(tabId, key, file, "partial", { token });
    }
    throw new Error(`unknown connector ${connector}`);
  }

  // ── Lifecycle ──────────────────────────────────────────────────────────────
  async function tick() {
    const cfg = await settings();
    if (!cfg.lend) {
      if (streamAbort) streamAbort.abort();
      await setStatus("off", "");
      return;
    }
    try {
      const device = await ensureDevice(cfg);
      await presence(cfg, device);
      if (!streaming) streamLoop(cfg, device);
    } catch (err) {
      await setStatus("error", String(err.message || err));
    }
  }

  function start() {
    chrome.alarms.create(ALARM, { periodInMinutes: 0.5 });
    tick();
  }

  chrome.alarms.onAlarm.addListener((alarm) => {
    if (alarm.name === ALARM) tick();
    if (alarm.name === "pawn-copilot-idle") closeCopilotTab();
  });
  chrome.runtime.onStartup.addListener(start);
  chrome.runtime.onInstalled.addListener(start);
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    if (changes.lendBrowser || changes.settings) {
      if (streamAbort) streamAbort.abort();
      tick();
    }
  });
  start();

  return { tick, runConnector };
})();
