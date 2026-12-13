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
 * the Send button. Only the answer's text, source links, suggestions and the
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
  };

  function botAnswer(messages) {
    const bots = (messages || []).filter(
      (m) => m && m.author === "bot" && !m.messageType && typeof m.text === "string"
    );
    return bots.length ? bots[bots.length - 1] : null;
  }

  function onFrame(f) {
    state.frames += 1;
    if (f.type === 1 && f.target === "update") {
      const a = (f.arguments && f.arguments[0]) || {};
      const bot = botAnswer(a.messages);
      state.seq += 1;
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

  function conversationFromUrl() {
    const m = location.pathname.match(/\/chat\/conversation\/([A-Za-z0-9-]+)/);
    return m ? m[1] : "";
  }

  const norm = (s) => String(s || "").replace(/[​-‍﻿]/g, "").replace(/\s+/g, " ").trim();

  function shapeFinal(item, extra) {
    const bot = botAnswer(item.messages) || {};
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
      text: String(bot.text || ""),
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
    version: 1,

    async health() {
      const box = await waitFor(messageBox, 20000);
      return {
        signed_in: !!box && /copilot\.cloud\.microsoft$|m365\.cloud\.microsoft$/i.test(location.hostname),
        host: location.hostname,
        conversation_id: conversationFromUrl(),
        hub_frames: state.frames,
        method: "tap",
      };
    },

    /** Type the question and send it. Returns a token for status(). */
    async start(args) {
      const box = await waitFor(messageBox, 30000);
      if (!box) throw new Error("Copilot's message box did not appear (not signed in?)");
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
      return { token };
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
      return { done: false, text: partial, conversation_id: state.partial.conversationId || conversationFromUrl() };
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
