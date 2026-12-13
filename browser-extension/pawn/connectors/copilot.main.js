/**
 * Pawn connector: Microsoft 365 Copilot (copilot.cloud.microsoft).
 *
 * Runs in the page's MAIN world from document_start. Copilot's answers come
 * over a SignalR JSON hub (wss://substrate.office.com/m365Copilot/Chathub/…,
 * frames split by 0x1E) opened at page load. We wrap the
 * MessageEvent.prototype.data getter and read only frames of sockets whose URL
 * is that hub:
 *
 *   type 1, target "update"  partial answer (bot text is cumulative)
 *   type 2 (stream item)     final turn: messages, conversationId, throttling
 *   type 3                   completion (end marker)
 *
 * Questions are sent the way a person does: text into the message box, then
 * the Send button, always in Chat mode: Copilot's composer also offers
 * "Cowork" (an agent that runs tasks, takes actions and does not answer over
 * this hub), and it remembers the last mode used. Only the answer's text, source links, suggestions and the
 * thread id leave the page. See docs/CONNECTORS.md.
 */
(() => {
  const KEY = Symbol.for("pawn.connector.copilot");
  if (window[KEY]) return;

  const HUB_RE = /\/m365Copilot\/Chathub/i;
  const state = {
    seen: new WeakSet(),
    seq: 0,
    partial: { seq: 0, text: "", conversationId: "", requestId: "" },
    finals: [], // {seq, item}
    completions: 0,
    frames: 0,
    counts: {}, // frames by type, for the extension's activity log
    // Last answer frame (types 1-3). SignalR pings (type 6) every 15 s do not
    // count: they arrive while Copilot waits for the user too.
    lastFrameAt: 0,
    // Last bot message of any kind (cards, confirmations), for "needs you".
    other: { seq: 0, text: "", kind: "" },
  };

  function botAnswer(messages) {
    const bots = (messages || []).filter(
      (m) => m && m.author === "bot" && !m.messageType && typeof m.text === "string"
    );
    return bots.length ? bots[bots.length - 1] : null;
  }

  // Status messages Copilot shows while it works ("In progress…", "Searching
  // your calendar", loaders, internal search steps). They are not questions to
  // the user, even when no frame follows for a while (a calendar or file lookup
  // can take 10-30 s before the answer streams).
  const PROGRESS_TYPE_RE = /progress|loader|internal|search|query|status|generat|thinking|reasoning|disengaged|typing/i;
  const PROGRESS_TEXT_RE =
    /^(in progress|in corso|working|thinking|reasoning|searching|generating|looking|reading|checking|analy[sz]ing|loading|caricamento|ricerca|sto |cerco|wird|suche|recherche|buscando)\b|(…|\.\.\.)\s*$/i;

  function isProgress(m, text) {
    return PROGRESS_TYPE_RE.test(String(m.messageType || "")) || PROGRESS_TEXT_RE.test(norm(text));
  }

  /** Text of a bot message that is not the plain answer (a card, a confirmation). */
  function otherBot(messages) {
    const bots = (messages || []).filter((m) => m && m.author === "bot" && m.messageType);
    for (let i = bots.length - 1; i >= 0; i--) {
      const m = bots[i];
      const parts = [];
      if (typeof m.text === "string" && m.text.trim()) parts.push(m.text);
      const walk = (node, depth) => {
        if (!node || depth > 8 || parts.join(" ").length > 2000) return;
        if (Array.isArray(node)) return node.forEach((n) => walk(n, depth + 1));
        if (typeof node !== "object") return;
        if (typeof node.text === "string" && node.text.trim()) parts.push(node.text);
        if (typeof node.title === "string" && node.title.trim()) parts.push(`[${node.title}]`);
        for (const k of ["body", "items", "columns", "actions", "content"]) if (node[k]) walk(node[k], depth + 1);
      };
      walk(m.adaptiveCards, 0);
      const text = parts.join(" ").replace(/\s+/g, " ").trim();
      if (text && isProgress(m, text)) continue;
      if (text) return { text: text.slice(0, 2000), kind: String(m.messageType).slice(0, 60) };
    }
    return null;
  }

  function onFrame(f) {
    state.frames += 1;
    const k = String(f.type);
    state.counts[k] = (state.counts[k] || 0) + 1;
    if (f.type === 1 || f.type === 2 || f.type === 3) state.lastFrameAt = Date.now();
    if (f.type === 1 && f.target === "update") {
      const a = (f.arguments && f.arguments[0]) || {};
      const bot = botAnswer(a.messages);
      const other = otherBot(a.messages);
      state.seq += 1;
      if (other) state.other = { seq: state.seq, ...other };
      if (bot) state.partial = { seq: state.seq, text: bot.text, conversationId: a.conversationId || "", requestId: a.requestId || "" };
    } else if (f.type === 2 && f.item && Array.isArray(f.item.messages)) {
      state.seq += 1;
      state.finals.push({ seq: state.seq, item: f.item });
      if (state.finals.length > 20) state.finals.shift();
    } else if (f.type === 3) {
      state.seq += 1;
      state.completions += 1;
    }
  }

  const desc = Object.getOwnPropertyDescriptor(MessageEvent.prototype, "data");
  if (desc && desc.get) {
    Object.defineProperty(MessageEvent.prototype, "data", {
      configurable: true,
      enumerable: desc.enumerable,
      get() {
        const v = desc.get.call(this);
        try {
          const t = this.target;
          if (typeof v === "string" && t instanceof WebSocket && HUB_RE.test(t.url || "") && !state.seen.has(this)) {
            state.seen.add(this);
            for (const part of v.split("\u001e")) {
              if (!part) continue;
              let f;
              try {
                f = JSON.parse(part);
              } catch (_) {
                continue;
              }
              if (f && typeof f === "object") onFrame(f);
            }
          }
        } catch (_) {
          /* never break the page */
        }
        return v;
      },
    });
  }

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function waitFor(fn, ms) {
    const until = Date.now() + ms;
    while (Date.now() < until) {
      const v = fn();
      if (v) return v;
      await sleep(250);
    }
    return null;
  }

  function messageBox() {
    return (
      document.querySelector('[role="textbox"][contenteditable="true"][aria-label]') ||
      document.querySelector('[role="textbox"][contenteditable="true"]') ||
      document.querySelector("textarea")
    );
  }

  function sendButton() {
    return [...document.querySelectorAll("button[aria-label]")].find((b) =>
      /^(send|invia|senden|envoyer|enviar)$/i.test((b.getAttribute("aria-label") || "").trim())
    );
  }

  const ACTION_RE = /^(confirm|allow|approve|accept|continue|yes|flag|conferma|consenti|approva|continua|s[iì]|best[aä]tigen|zulassen|ja|confirmer|autoriser|oui|confirmar|permitir|s[ií])$/i;

  /** True while Copilot shows its Stop button: it is still answering. */
  function busy() {
    return [...document.querySelectorAll("button[aria-label]")].some((b) => {
      const label = norm(b.getAttribute("aria-label") || "");
      return (
        /^(stop|interrompi|ferma|arr[eê]ter|detener|anhalten|beenden)\b/i.test(label) &&
        !b.disabled &&
        b.offsetParent !== null
      );
    });
  }

  /** Buttons Copilot shows when it waits for the user (confirm an action …). */
  function pendingActions() {
    const scope = [...document.querySelectorAll('[data-testid*="message"], [role="article"], [class*="message"]')].slice(-3);
    const box = messageBox();
    const composer = box && (box.closest("form") || box.parentElement?.parentElement?.parentElement);
    const seen = new Set();
    for (const root of scope) {
      for (const b of root.querySelectorAll("button")) {
        if (composer && composer.contains(b)) continue;
        const label = norm(b.getAttribute("aria-label") || b.textContent || "");
        if (label && label.length <= 30 && ACTION_RE.test(label) && !b.disabled && b.offsetParent !== null) seen.add(label);
      }
    }
    return [...seen].slice(0, 6);
  }

  /** Composer mode: "chat", "cowork", or "" when the page shows no switch. */
  function composerMode() {
    const on = document.querySelector('[role="radiogroup"] button[data-mode][aria-checked="true"]');
    return on ? String(on.getAttribute("data-mode") || "") : "";
  }

  /** Pick Chat in the composer's Chat | Cowork switch (no-op without one). */
  async function useChatMode() {
    const chat = () => document.querySelector('[role="radiogroup"] button[data-mode="chat"]');
    const b = chat();
    if (!b) return location.pathname.startsWith("/cowork") ? "cowork" : "";
    if (b.getAttribute("aria-checked") === "true") return "chat";
    b.click();
    const ok = await waitFor(() => {
      const now = chat();
      return now && now.getAttribute("aria-checked") === "true";
    }, 4000);
    if (!ok) throw new Error("Copilot is in Cowork mode and Pawn could not switch it to Chat");
    await sleep(300);
    return "switched";
  }

  function conversationFromUrl() {
    const m = location.pathname.match(/\/chat\/conversation\/([A-Za-z0-9-]+)/);
    return m ? m[1] : "";
  }

  const norm = (s) => String(s || "").replace(/[​-‍﻿]/g, "").replace(/\s+/g, " ").trim();

  function shapeFinal(item, extra) {
    const bot = botAnswer(item.messages) || {};
    // Answers built from cards (an agenda, a people card) may carry no plain
    // text: fall back to the card's text rather than returning nothing.
    const card = bot.text ? null : otherBot(item.messages);
    const attributions = (bot.sourceAttributions || []).slice(0, 30).map((s) => ({
      title: String(s.providerDisplayName || "").slice(0, 300),
      url: String(s.seeMoreUrl || "").slice(0, 1000),
      type: String(s.sourceType || s.type || "").slice(0, 60),
      cited: !!s.isCitedInResponse,
    }));
    const suggestions = (bot.suggestedResponses || [])
      .map((s) => String((s && s.text) || "").slice(0, 300))
      .filter(Boolean)
      .slice(0, 6);
    const t = item.throttling || {};
    return {
      conversation_id: item.conversationId || conversationFromUrl(),
      request_id: item.requestId || "",
      chat_name: String(item.defaultChatName || "").slice(0, 200),
      turn_state: item.turnState || "",
      text: String(bot.text || (card && card.text) || ""),
      attributions,
      suggestions,
      throttling: {
        used: Number.isFinite(t.numUserMessagesInConversation) ? t.numUserMessagesInConversation : null,
        max: Number.isFinite(t.maxNumUserMessagesInConversation) ? t.maxNumUserMessagesInConversation : null,
      },
      method: "tap",
      ...extra,
    };
  }

  const asks = new Map(); // token -> {text, seq, sentAt}

  const api = {
    version: 4,

    /** What the page has seen, for the extension's activity log (no content). */
    diag() {
      return {
        path: location.pathname.slice(0, 80),
        mode: composerMode(),
        frames: state.frames,
        counts: { ...state.counts },
        quiet_s: state.lastFrameAt ? Math.round((Date.now() - state.lastFrameAt) / 1000) : null,
      };
    },

    async health() {
      const box = await waitFor(messageBox, 20000);
      return {
        signed_in: !!box && /copilot\.cloud\.microsoft$|m365\.cloud\.microsoft$/i.test(location.hostname),
        host: location.hostname,
        conversation_id: conversationFromUrl(),
        hub_frames: state.frames,
        mode: composerMode(),
        method: "tap",
      };
    },

    /** Type the question and send it. Returns a token for status(). */
    async start(args) {
      let box = await waitFor(messageBox, 30000);
      if (!box) throw new Error("Copilot's message box did not appear (not signed in?)");
      const mode = await useChatMode();
      if (mode === "cowork") throw new Error("the Copilot tab shows a Cowork task, not a chat");
      // The switch may re-render the composer.
      if (mode === "switched" || !box.isConnected) box = (await waitFor(messageBox, 5000)) || box;
      await sleep(300);
      const text = String(args.text || "");
      box.focus();
      if (box.isContentEditable) {
        document.execCommand("selectAll", false);
        document.execCommand("insertText", false, text);
      } else {
        const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set;
        setter.call(box, text);
        box.dispatchEvent(new Event("input", { bubbles: true }));
      }
      await sleep(400);
      const seq = state.seq;
      const btn = await waitFor(() => {
        const b = sendButton();
        return b && !b.disabled && b.getAttribute("aria-disabled") !== "true" ? b : null;
      }, 5000);
      if (btn) btn.click();
      else box.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, bubbles: true }));
      const token = Math.random().toString(36).slice(2);
      asks.set(token, { text: norm(text), seq, sentAt: Date.now() });
      // Did it go? The box empties when Copilot takes the message.
      const went = await waitFor(() => norm(box.textContent || box.value || "") === "" || state.seq > seq, 8000);
      if (!went) throw new Error("Copilot did not take the question (send button not found?)");
      // Never wait on a Cowork task: it runs actions and answers elsewhere.
      await sleep(1500);
      if (location.pathname.startsWith("/cowork")) {
        asks.delete(token);
        throw new Error(
          "Copilot started a Cowork task instead of answering in Chat; it is in the Pawn tab, check it there"
        );
      }
      return { token, mode };
    },

    /** Progress of an ask: {done, text, result?}. */
    status(args) {
      const ask = asks.get(args.token);
      if (!ask) throw new Error("unknown ask");
      const final = state.finals.find(
        (f) =>
          f.seq > ask.seq &&
          (f.item.messages || []).some((m) => m.author === "user" && norm(m.text) === ask.text)
      ) || state.finals.find((f) => f.seq > ask.seq);
      if (final) {
        asks.delete(args.token);
        return { done: true, result: shapeFinal(final.item, {}) };
      }
      const partial = state.partial.seq > ask.seq ? state.partial.text : "";
      // Copilot stops streaming when it waits for the user (it wants to take
      // an action, or asks a question in a card). Say so instead of waiting.
      // While the Stop button shows, Copilot is still working (tool calls
      // and card rendering can go quiet for a while): never call that waiting.
      const quietMs = Date.now() - Math.max(state.lastFrameAt, ask.sentAt);
      const working = busy();
      const buttons = quietMs > 5000 && !working ? pendingActions() : [];
      const asked = state.other.seq > ask.seq && !working ? state.other : null;
      if (
        (buttons.length && quietMs > 5000) ||
        (asked && quietMs > 20000) ||
        (!working && quietMs > (args.stall_ms || 75000))
      ) {
        asks.delete(args.token);
        return {
          done: true,
          result: {
            ...api.partial({ token: null }),
            text: partial,
            conversation_id: state.partial.conversationId || conversationFromUrl(),
            needs_input: true,
            waiting_for: asked ? asked.text : "",
            waiting_kind: asked ? asked.kind : "",
            buttons,
            quiet_s: Math.round(quietMs / 1000),
          },
        };
      }
      return {
        done: false,
        text: partial,
        conversation_id: state.partial.conversationId || conversationFromUrl(),
        diag: api.diag(),
      };
    },

    /** Best answer so far when the wait runs out. */
    partial(args) {
      const ask = asks.get(args.token);
      const text = ask && state.partial.seq > ask.seq ? state.partial.text : "";
      return {
        conversation_id: state.partial.conversationId || conversationFromUrl(),
        text,
        partial: true,
        attributions: [],
        suggestions: [],
        throttling: {},
        method: "tap",
      };
    },
  };

  Object.defineProperty(window, KEY, { value: api, configurable: false, enumerable: false });
})();
