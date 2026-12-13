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
 *   pawnLog: [{at, level, msg, cmd?}]  activity log (side panel → Activity;
 *                                      the last lines go with each hello)
 */
const PawnDevice = (() => {
  const ALARM = "pawn-device";
  const PLATFORM = "pawn-extension";
  const OUTLOOK_URL = "https://outlook.cloud.microsoft/calendar/view/week";
  const COPILOT_HOME = "https://copilot.cloud.microsoft/";
  const COPILOT_IDLE_MS = 10 * 60 * 1000;

  let streamAbort = null;
  let streaming = false;
  /** Page script API versions this worker expects (bump with the script). */
  const PAGE_API = { "pawn.connector.copilot": 4, "pawn.connector.outlook": 1 };
  const queues = { outlook: Promise.resolve(), copilot: Promise.resolve() };

  // ── Activity log ───────────────────────────────────────────────────────────
  // What the extension does for Pawn, in plain lines: commands, tabs, page
  // retries, Copilot's progress, results. Never question or answer text.
  const LOG_MAX = 300;
  let logBuf = null;
  let logReady = null;
  let logTimer = null;
  function loadLog() {
    if (!logReady) {
      logReady = chrome.storage.local.get("pawnLog").then((v) => {
        logBuf = Array.isArray(v.pawnLog) ? v.pawnLog : [];
        return logBuf;
      });
    }
    return logReady;
  }
  /** Add a line. `cmd` is the device command id (shortened in the panel). */
  function log(msg, level = "info", cmd = "") {
    const entry = { at: Date.now(), level, msg: String(msg).slice(0, 500) };
    if (cmd) entry.cmd = String(cmd).slice(0, 40);
    (level === "error" ? console.warn : console.log)("[pawn]", entry.msg);
    loadLog().then((buf) => {
      buf.push(entry);
      if (buf.length > LOG_MAX) buf.splice(0, buf.length - LOG_MAX);
      clearTimeout(logTimer);
      logTimer = setTimeout(() => chrome.storage.local.set({ pawnLog: buf }).catch(() => {}), 250);
    });
  }
  const errText = (err) => String((err && err.message) || err);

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
      log("connected to Pawn: waiting for commands");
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
      if (!(err && err.name === "AbortError")) {
        await setStatus("error", String(err.message || err));
        log(`command stream dropped: ${errText(err)}`, "error");
      }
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
    const op = `${(cmd.args && cmd.args.connector) || cmd.tool}.${(cmd.args && cmd.args.op) || ""}`;
    const say = (msg, level) => log(msg, level, cmd.id);
    const t0 = Date.now();
    say(`${op}: started`);
    let body;
    try {
      if (cmd.tool !== "connector") throw new Error(`this browser only runs connector commands, not ${cmd.tool}`);
      const progress = (result) => http("POST", `${base}/progress`, device.token, result).catch(() => {});
      const result = await runConnector(cmd.args || {}, progress, say);
      body = { status: "ok", result };
      say(`${op}: done in ${Math.round((Date.now() - t0) / 1000)} s${summarize(result)}`);
    } catch (err) {
      body = { status: "error", message: String((err && err.message) || err).slice(0, 900) };
      say(`${op}: failed after ${Math.round((Date.now() - t0) / 1000)} s: ${body.message}`, "error");
    }
    await setStatus("online", "", { last: { op: `${cmd.args && cmd.args.connector}.${cmd.args && cmd.args.op}`, status: body.status, at: Date.now() } });
    try {
      await http("POST", `${base}/result`, device.token, body);
    } catch (err) {
      await setStatus("error", `could not post a result: ${err.message || err}`);
      say(`could not send the result to Pawn: ${errText(err)}`, "error");
    }
  }

  /** A few words about a result for the log (sizes and flags, no content). */
  function summarize(r) {
    if (!r || typeof r !== "object") return "";
    const bits = [];
    if (typeof r.text === "string") bits.push(`answer ${r.text.length} chars`);
    if (r.needs_input) bits.push(`Copilot waits for you${r.buttons && r.buttons.length ? ` (${r.buttons.join(", ")})` : ""}`);
    else if (r.partial) bits.push("ran out of time");
    if (Array.isArray(r.events)) bits.push(`${r.events.length} events`);
    if (r.signed_in === false) bits.push("not signed in");
    return bits.length ? `: ${bits.join(", ")}` : "";
  }

  // ── Tabs ───────────────────────────────────────────────────────────────────
  /** Chrome refuses tab edits for a moment while a tab or group moves: retry. */
  async function tabEdit(fn) {
    for (let i = 0; ; i++) {
      try {
        return await fn();
      } catch (err) {
        if (i >= 8 || !/cannot be edited right now|user may be dragging/i.test(String(err && err.message))) throw err;
        await new Promise((r) => setTimeout(r, 250 * (i + 1)));
      }
    }
  }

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
  async function pageCall(tabId, key, file, method, arg, timeoutMs = 45000) {
    const once = async () => {
      const [res] = await chrome.scripting.executeScript({
        target: { tabId },
        world: "MAIN",
        func: async (k, m, a, want) => {
          const api = window[Symbol.for(k)];
          if (!api) return { missing: true };
          // A tab open since before an extension update keeps the old script.
          if (want && api.version !== want) return { stale: true };
          try {
            return { ok: true, value: await api[m](a) };
          } catch (e) {
            return { ok: false, error: String((e && e.message) || e) };
          }
        },
        args: [key, method, arg === undefined ? null : arg, PAGE_API[key] || 0],
      });
      return (res && res.result) || { ok: false, error: "no result from the page" };
    };
    // A page blocked by a dialog never answers executeScript: give up instead.
    const run = () => {
      if (!timeoutMs) return once();
      let timer;
      return Promise.race([
        once().finally(() => clearTimeout(timer)),
        new Promise((_, reject) => {
          timer = setTimeout(
            () => reject(new Error("the page stopped responding (a dialog may be open in the Pawn tab)")),
            timeoutMs,
          );
        }),
      ]);
    };
    // The page may still navigate right after "complete" (sign-in hops, the
    // app's own redirect): the frame goes away under executeScript. Retry.
    let out;
    for (let attempt = 0; ; attempt++) {
      try {
        out = await run();
        break;
      } catch (err) {
        const gone = /frame with id \d+ was removed|frame was removed|no frame with id|cannot access contents of the page|tab was closed/i;
        // Never repeat a send: the question may already have gone.
        if (method === "start" || attempt >= 3 || !gone.test(String(err && err.message))) {
          log(`page ${method}: ${errText(err)}`, "error");
          throw err;
        }
        log(`page ${method}: ${errText(err)}; retrying (${attempt + 1}/3)`, "warn");
        await new Promise((r) => setTimeout(r, 800));
        await waitComplete(tabId, 30000).catch(() => {});
      }
    }
    if (out.stale) {
      log(`the tab runs an older ${file} than this extension: reloading it`, "warn");
      await tabEdit(() => chrome.tabs.reload(tabId));
      await new Promise((r) => setTimeout(r, 300));
      await waitComplete(tabId, 60000);
      out = await run();
    }
    if (out.missing) {
      log(`injecting ${file} into the tab`);
      await chrome.scripting.executeScript({ target: { tabId }, world: "MAIN", files: [file] });
      out = await run();
    }
    if (out.missing) throw new Error("connector script could not load in the page");
    if (!out.ok) throw new Error(out.error || "connector failed");
    return out.value;
  }

  // Every tab Pawn opens goes in one "Pawn" tab group per window, so it is
  // clear which tabs the agent is using: "Pawn · working" while an operation
  // runs, "Pawn · needs you" (red) when Copilot waits for the user.
  const GROUP_LOOK = {
    idle: { title: "Pawn", color: "purple" },
    busy: { title: "Pawn · working", color: "blue" },
    needs: { title: "Pawn · needs you", color: "red", collapsed: false },
  };

  // One at a time, so two operations starting together share one group.
  let groupChain = Promise.resolve();
  function groupTab(tabId, look = "busy") {
    const next = groupChain.then(() => groupTabNow(tabId, look));
    groupChain = next.catch(() => {});
    return next;
  }

  async function groupTabNow(tabId, look) {
    if (!chrome.tabGroups || !chrome.tabs.group) return;
    try {
      const tab = await chrome.tabs.get(tabId);
      const { pawnGroups = {} } = await chrome.storage.session.get("pawnGroups");
      let gid = pawnGroups[tab.windowId];
      if (gid != null) gid = await chrome.tabGroups.get(gid).then((g) => g.id).catch(() => null);
      if (gid == null) {
        gid = await tabEdit(() => chrome.tabs.group({ tabIds: tabId, createProperties: { windowId: tab.windowId } }));
        pawnGroups[tab.windowId] = gid;
        await chrome.storage.session.set({ pawnGroups });
      } else if (tab.groupId !== gid) {
        await tabEdit(() => chrome.tabs.group({ tabIds: tabId, groupId: gid }));
      }
      await tabEdit(() => chrome.tabGroups.update(gid, GROUP_LOOK[look] || GROUP_LOOK.idle));
    } catch (_) {
      /* grouping is cosmetic */
    }
  }

  async function withFreshTab(url, what, fn) {
    log(`opening a ${what} tab`);
    const tab = await tabEdit(() => chrome.tabs.create({ url, active: false }));
    await groupTab(tab.id, "busy");
    try {
      await waitComplete(tab.id, 60000);
      const now = await chrome.tabs.get(tab.id);
      checkSignIn(now, what);
      return await fn(tab.id);
    } finally {
      tabEdit(() => chrome.tabs.remove(tab.id)).catch(() => {});
      settleGroup();
    }
  }

  /** Back to "Pawn" once nothing runs (the Copilot tab may stay). */
  async function settleGroup() {
    const { pawnCopilotTab = null } = await chrome.storage.session.get("pawnCopilotTab");
    if (pawnCopilotTab) groupTab(pawnCopilotTab, "idle");
  }

  // Copilot keeps one tab between questions (the thread stays open).
  async function copilotTab(target) {
    const { pawnCopilotTab = null } = await chrome.storage.session.get("pawnCopilotTab");
    let tab = null;
    if (pawnCopilotTab) tab = await chrome.tabs.get(pawnCopilotTab).catch(() => null);
    const want = new URL(target);
    if (!tab) {
      log(`opening a Copilot tab (${want.pathname})`);
      tab = await tabEdit(() => chrome.tabs.create({ url: target, active: false }));
      await chrome.storage.session.set({ pawnCopilotTab: tab.id });
      await groupTab(tab.id, "busy");
      await waitComplete(tab.id, 60000);
    } else {
      const have = new URL(tab.url || "about:blank");
      const samePlace =
        have.hostname === want.hostname &&
        // Home: a new chat, never an open conversation or a Cowork task.
        (want.pathname === "/" ? /^\/(home\/?)?$/.test(have.pathname) : have.pathname === want.pathname);
      if (!samePlace) {
        log(`moving the Copilot tab from ${have.pathname} to ${want.pathname}`);
        await tabEdit(() => chrome.tabs.update(tab.id, { url: target }));
        await new Promise((r) => setTimeout(r, 300));
        await waitComplete(tab.id, 60000);
      }
    }
    checkSignIn(await chrome.tabs.get(tab.id), "Copilot");
    await groupTab(tab.id, "busy");
    chrome.alarms.create("pawn-copilot-idle", { when: Date.now() + COPILOT_IDLE_MS });
    return tab.id;
  }

  async function closeCopilotTab() {
    const { pawnCopilotTab = null } = await chrome.storage.session.get("pawnCopilotTab");
    if (pawnCopilotTab) {
      log("closing the idle Copilot tab");
      tabEdit(() => chrome.tabs.remove(pawnCopilotTab)).catch(() => {});
    }
    await chrome.storage.session.remove("pawnCopilotTab");
  }

  // ── Connectors ─────────────────────────────────────────────────────────────
  async function runConnector(call, progress, say = log) {
    const { connector, op } = call;
    const args = call.args || {};
    if (connector === "outlook") {
      const file = "connectors/outlook.main.js";
      const key = "pawn.connector.outlook";
      const method = { health: "health", "calendar.range": "range", "calendar.event": "event" }[op];
      if (!method) throw new Error(`outlook has no op ${op}`);
      const limit = method === "health" ? 45000 : 0; // range/event: the server's deadline applies
      return withFreshTab(OUTLOOK_URL, "Outlook", (tabId) => pageCall(tabId, key, file, method, args, limit));
    }
    if (connector === "copilot") {
      const file = "connectors/copilot.main.js";
      const key = "pawn.connector.copilot";
      if (op === "health") {
        const tabId = await copilotTab(COPILOT_HOME);
        try {
          return await pageCall(tabId, key, file, "health", {}, 30000);
        } finally {
          groupTab(tabId, "idle");
        }
      }
      if (op !== "ask") throw new Error(`copilot has no op ${op}`);
      const target =
        !args.new_chat && args.conversation_id
          ? `https://copilot.cloud.microsoft/chat/conversation/${encodeURIComponent(args.conversation_id)}`
          : COPILOT_HOME;
      const tabId = await copilotTab(target);
      try {
        const { token, mode } = await pageCall(tabId, key, file, "start", { text: args.text }, 60000);
        say(`question sent to Copilot (${args.text ? String(args.text).length : 0} chars${mode === "switched" ? ", switched Cowork → Chat" : ""})`);
        const t0 = Date.now();
        const until = t0 + 1000 * Math.max(20, Number(args.timeout_s) || 180);
        let lastSent = "";
        let lastAt = 0;
        let lastLog = t0;
        while (Date.now() < until) {
          await new Promise((r) => setTimeout(r, 1000));
          chrome.runtime.getPlatformInfo().catch(() => {});
          if (!(await chrome.tabs.get(tabId).catch(() => null))) {
            await chrome.storage.session.remove("pawnCopilotTab");
            throw new Error("the Copilot tab was closed while Copilot was answering; ask again");
          }
          let st;
          try {
            st = await pageCall(tabId, key, file, "status", { token }, 20000);
          } catch (err) {
            if (/unknown ask/.test(String(err && err.message))) {
              throw new Error("the Copilot tab was reloaded or moved while Copilot was answering; ask again");
            }
            throw err;
          }
          if (!st.done && Date.now() - lastLog >= 15000) {
            lastLog = Date.now();
            const d = st.diag || {};
            const c = d.counts || {};
            say(
              `Copilot after ${Math.round((Date.now() - t0) / 1000)} s: answer ${(st.text || "").length} chars, ` +
                `${c["1"] || 0} updates, ${c["6"] || 0} pings, last update ${d.quiet_s == null ? "never" : `${d.quiet_s} s ago`}, ` +
                `page ${d.path || "?"}${d.mode ? ` (${d.mode})` : ""}`,
            );
          }
          if (st.done) {
            if (st.result && st.result.needs_input) {
              await groupTab(tabId, "needs");
              // Keep the tab while the user answers Copilot there.
              chrome.alarms.create("pawn-copilot-idle", { when: Date.now() + 3 * COPILOT_IDLE_MS });
            } else {
              await groupTab(tabId, "idle");
            }
            return st.result;
          }
        if (st.text && st.text !== lastSent && Date.now() - lastAt > 2500) {
          lastSent = st.text;
          lastAt = Date.now();
            progress({ text: st.text.slice(0, 20000), conversation_id: st.conversation_id || "" });
          }
        }
        say(`gave up waiting for Copilot after ${Math.round((Date.now() - t0) / 1000)} s`, "warn");
        const d = await pageCall(tabId, key, file, "diag", {}, 10000).catch(() => null);
        if (d) say(`Copilot page: ${d.path} (${d.mode || "no mode switch"}), frames ${JSON.stringify(d.counts)}, last update ${d.quiet_s == null ? "never" : `${d.quiet_s} s ago`}`);
        return await pageCall(tabId, key, file, "partial", { token }, 20000);
      } finally {
        // Unless Copilot now waits for the user, the group goes back to idle.
        const g = await chrome.tabs.get(tabId).catch(() => null);
        if (g && g.groupId !== -1) {
          const grp = await chrome.tabGroups.get(g.groupId).catch(() => null);
          if (grp && grp.title === GROUP_LOOK.busy.title) groupTab(tabId, "idle");
        }
      }
    }
    throw new Error(`unknown connector ${connector}`);
  }

  // ── Version report (portal: Settings → Browser extension) ──────────────────
  async function installId() {
    const { pawnInstallId } = await chrome.storage.local.get("pawnInstallId");
    if (pawnInstallId) return pawnInstallId;
    const id = crypto.randomUUID();
    await chrome.storage.local.set({ pawnInstallId: id });
    return id;
  }

  const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");

  /** Same rule as pawn_server/core/extension_dist.py: sha256 of "path\0sha256(bytes)\n" lines. */
  async function filesHash(files) {
    const lines = [];
    for (const path of [...files].sort()) {
      let bytes;
      try {
        bytes = await (await fetch(chrome.runtime.getURL(path))).arrayBuffer();
      } catch (_) {
        bytes = new ArrayBuffer(0);
      }
      lines.push(`${path}\0${hex(await crypto.subtle.digest("SHA-256", bytes))}\n`);
    }
    return hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(lines.join(""))));
  }

  function browserName() {
    const brands = (navigator.userAgentData && navigator.userAgentData.brands) || [];
    const main = brands.find((b) => !/Not.?A.?Brand|Chromium/i.test(b.brand)) || brands[0];
    return main ? `${main.brand} ${main.version}` : navigator.userAgent.slice(0, 120);
  }

  /** New on every service worker start: a reload that took changes it. */
  const BOOT_ID = crypto.randomUUID();

  /** Reload the extension; remember the attempt so the next report says what happened. */
  async function reloadSelf() {
    log("Pawn asked for a reload: reloading the extension");
    await chrome.storage.local.set({ pawnLog: await loadLog() });
    const attempt = { at: Date.now(), from: chrome.runtime.getManifest().version, boot: BOOT_ID, error: "" };
    await chrome.storage.local.set({ pawnReload: attempt });
    try {
      chrome.runtime.reload();
    } catch (err) {
      attempt.error = String((err && err.message) || err).slice(0, 300);
      await chrome.storage.local.set({ pawnReload: attempt });
    }
  }

  async function hello(cfg) {
    if (!cfg.apiToken) return;
    const { pawnReload = null } = await chrome.storage.local.get("pawnReload");
    const { pawnHashCache = null } = await chrome.storage.session.get("pawnHashCache");
    const platform = await chrome.runtime.getPlatformInfo().catch(() => ({ os: "" }));
    const body = {
      install_id: await installId(),
      version: chrome.runtime.getManifest().version,
      hash: (pawnHashCache && pawnHashCache.hash) || "",
      browser: browserName(),
      platform: platform.os || "",
      lend: cfg.lend,
      device_id: (cfg.device && cfg.device.server === cfg.serverUrl && cfg.device.id) || "",
      server_url: cfg.serverUrl,
      // Last reload attempt: {at, from, error}. Same version after it = Chrome ignored it.
      last_reload: pawnReload,
      boot_id: BOOT_ID,
      // Activity log tail, shown in the portal (Settings → Browser extension).
      log: (await loadLog()).slice(-80),
    };
    const res = await http("POST", `${cfg.serverUrl}/v1/extension/hello`, cfg.apiToken, body);
    // The file list comes from the server: hash our own copies of the same files.
    const key = (res.files || []).join("|");
    if (!pawnHashCache || pawnHashCache.key !== key) {
      const hash = await filesHash(res.files || []);
      await chrome.storage.session.set({ pawnHashCache: { key, hash } });
      if (hash !== body.hash) {
        // Report the real hash now; a reload the server asked for still happens.
        await hello(cfg);
        if (res.reload) await reloadSelf();
        return;
      }
    }
    const { pawnUpdate: before = null } = await chrome.storage.local.get("pawnUpdate");
    if (!res.up_to_date && (!before || before.up_to_date || before.latest_version !== res.latest_version)) {
      log(`the Pawn server has a newer build (v${res.latest_version || "?"}) than this one (v${body.version})`, "warn");
    }
    await chrome.storage.local.set({
      pawnUpdate: {
        up_to_date: !!res.up_to_date,
        latest_version: res.latest_version || "",
        version: body.version,
        checked_at: Date.now(),
      },
    });
    if (res.reload) await reloadSelf();
  }

  // ── Lifecycle ──────────────────────────────────────────────────────────────
  // Log state changes only, not every 30 s tick.
  let lastTick = "";
  let lastHelloErr = "";
  function noteTick(state) {
    if (state === lastTick) return;
    lastTick = state;
    if (state === "off") log("lending is off: Pawn cannot use this browser");
    else if (state !== "ok") log(`cannot reach Pawn: ${state}`, "error");
  }

  async function tick() {
    const cfg = await settings();
    hello(cfg).then(
      () => (lastHelloErr = ""),
      (err) => {
        if (errText(err) !== lastHelloErr) log(`version check failed: ${(lastHelloErr = errText(err))}`, "warn");
      },
    );
    if (!cfg.lend) {
      if (streamAbort) streamAbort.abort();
      await setStatus("off", "");
      noteTick("off");
      return;
    }
    try {
      const device = await ensureDevice(cfg);
      await presence(cfg, device);
      noteTick("ok");
      if (!streaming) streamLoop(cfg, device);
    } catch (err) {
      await setStatus("error", String(err.message || err));
      noteTick(errText(err));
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
  loadLog().then(() => log(`extension v${chrome.runtime.getManifest().version} started`));
  chrome.runtime.onInstalled.addListener(start);
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "local") return;
    // The side panel's Clear empties the stored log.
    if (changes.pawnLog && Array.isArray(changes.pawnLog.newValue) && !changes.pawnLog.newValue.length && logBuf) {
      logBuf.length = 0;
    }
    if (changes.lendBrowser || changes.settings) {
      if (streamAbort) streamAbort.abort();
      tick();
    }
  });
  start();

  return { tick, runConnector };
})();
