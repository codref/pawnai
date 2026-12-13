/**
 * Pawn Companion in the page: the selection bar, the note editor, note cards
 * and the highlights of notes already dropped here.
 *
 * Select text → a small bar appears (N = note, T = task, A = ask, L = library,
 * C = clip, Esc = away). Task makes a Day check, Ask opens a portal chat on
 * the passage, Library saves the page (its rendered HTML, so logged-in pages
 * work) with the passage as the highlight. A note
 * is a portal annotation on the page (POST /v1/web/notes through the
 * background): the text-quote anchor is measured on document.body's
 * textContent with the portal's own anchoring code (content/anchoring.js),
 * and painted back with the CSS Custom Highlight API, so the page's DOM is
 * never wrapped. Click a highlight to read, edit or delete its note.
 *
 * Everything this script draws lives in one shadow root, so page CSS cannot
 * reach it and it cannot reach the page.
 */
(() => {
  if (window.__pawnCompanion) return;
  window.__pawnCompanion = true;

  const A = globalThis.PawnAnchoring;
  const CONTEXT = 32;
  const COLORS = ["yellow", "green", "blue", "pink", "purple"];
  const QUOTE_SHOWN = 280;
  const QUOTE_MAX = 4000;
  /** The server takes at most this much page HTML; past it the text is sent. */
  const HTML_MAX = 2_000_000;
  const TEXT_MAX = 200_000;
  const KEYS = { n: "note", t: "task", a: "ask", l: "library", c: "clip" };

  const state = {
    settings: { popover: true, quietHosts: [], portalUrl: "", serverUrl: "" },
    notes: [],
    entries: [], // {note, range}
    orphans: [],
    activeId: "",
    href: location.href,
    range: null, // the selection the bar / editor is about
    color: "yellow",
  };

  // ── Background calls ──────────────────────────────────────────────────────
  async function api(op, extra) {
    const res = await chrome.runtime.sendMessage({ type: "pawn-api", op, ...(extra || {}) });
    if (!res?.ok) throw new Error(res?.error || "Pawn is not reachable");
    return res.data;
  }

  // ── Shadow UI ─────────────────────────────────────────────────────────────
  const host = document.createElement("pawn-companion");
  host.style.cssText = "all: initial; position: fixed; inset: 0 auto auto 0; z-index: 2147483647;";
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `<style>${css()}</style>
    <div class="bar" hidden>
      <button data-act="note" title="Note on this (N)"><b>N</b>ote</button>
      <button data-act="task" title="Make it a Day check (T)"><b>T</b>ask</button>
      <button data-act="ask" title="Ask Pawn about this in the portal (A)"><b>A</b>sk</button>
      <button data-act="library" title="Save the page to the library, this passage highlighted (L)"><b>L</b>ibrary</button>
      <button data-act="clip" title="Clip a region (C)"><b>C</b>lip</button>
    </div>
    <div class="card" hidden></div>
    <div class="toast" hidden></div>`;
  const bar = root.querySelector(".bar");
  const card = root.querySelector(".card");
  const toast = root.querySelector(".toast");
  // Keys typed in our UI must not reach the page's shortcuts.
  for (const t of ["keydown", "keyup", "keypress"]) host.addEventListener(t, (ev) => ev.stopPropagation());
  host.addEventListener("mousedown", (ev) => ev.stopPropagation());
  host.addEventListener("mouseup", (ev) => ev.stopPropagation());
  (document.body || document.documentElement).appendChild(host);

  bar.addEventListener("mousedown", (ev) => ev.preventDefault()); // keep the selection
  bar.addEventListener("click", (ev) => {
    const act = ev.target.closest("button")?.dataset.act;
    if (act) runAction(act, state.range);
  });

  /** One of the bar's actions on *range* (null: the page as a whole). */
  function runAction(act, range) {
    bar.hidden = true;
    if (act === "note") openEditor({ range });
    else if (act === "task") openTask(range);
    else if (act === "ask") openAsk(range);
    else if (act === "library") return saveToLibrary(range);
    else if (act === "clip") clipRegion();
    return Promise.resolve(null);
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  }

  function place(el, rect, { below = true } = {}) {
    el.hidden = false;
    const w = el.offsetWidth;
    const h = el.offsetHeight;
    const vw = document.documentElement.clientWidth;
    const vh = window.innerHeight;
    let x = rect ? rect.left : (vw - w) / 2;
    let y = rect ? (below ? rect.bottom + 8 : rect.top - h - 8) : 72;
    if (rect && y + h > vh - 8) y = rect.top - h - 8;
    x = Math.max(8, Math.min(x, vw - w - 8));
    y = Math.max(8, Math.min(y, vh - h - 8));
    el.style.left = `${x}px`;
    el.style.top = `${y}px`;
  }

  function flash(text, kind = "ok") {
    toast.textContent = text;
    toast.className = `toast ${kind}`;
    toast.hidden = false;
    clearTimeout(flash.t);
    flash.t = setTimeout(() => (toast.hidden = true), 2200);
  }

  // ── Selection → bar ───────────────────────────────────────────────────────
  function editable(node) {
    const el = node?.nodeType === 1 ? node : node?.parentElement;
    return !!el?.closest?.("input, textarea, select, [contenteditable=''], [contenteditable='true']");
  }

  function quiet() {
    return !state.settings.popover || state.settings.quietHosts.includes(location.hostname);
  }

  function currentRange() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
    const range = sel.getRangeAt(0);
    if (range.toString().trim().length < 2) return null;
    if (editable(range.commonAncestorContainer)) return null;
    if (!document.body.contains(range.commonAncestorContainer)) return null;
    return range.cloneRange();
  }

  function onSelectionDone() {
    if (!card.hidden) return;
    const range = currentRange();
    if (!range || quiet()) {
      bar.hidden = true;
      return;
    }
    state.range = range;
    const rects = range.getClientRects();
    const last = rects[rects.length - 1] || range.getBoundingClientRect();
    place(bar, { left: last.right - 40, right: last.right, top: last.top, bottom: last.bottom });
  }

  document.addEventListener("mouseup", (ev) => {
    if (ev.button !== 0) return;
    setTimeout(onSelectionDone, 10);
  });
  document.addEventListener("keyup", (ev) => {
    if (ev.shiftKey || ev.key === "Shift") setTimeout(onSelectionDone, 10);
  });
  document.addEventListener("selectionchange", () => {
    if (!bar.hidden && !currentRange()) bar.hidden = true;
  });
  window.addEventListener("scroll", () => (bar.hidden = true), { passive: true, capture: true });
  document.addEventListener(
    "keydown",
    (ev) => {
      if (bar.hidden || ev.ctrlKey || ev.metaKey || ev.altKey || editable(document.activeElement)) return;
      const k = ev.key.toLowerCase();
      if (KEYS[k] || k === "escape") {
        ev.preventDefault();
        ev.stopPropagation();
        if (KEYS[k]) runAction(KEYS[k], state.range);
        else bar.hidden = true;
      }
    },
    true,
  );

  // ── Anchors ───────────────────────────────────────────────────────────────
  function offsetIn(rootNode, node, offset) {
    const r = document.createRange();
    r.selectNodeContents(rootNode);
    try {
      r.setEnd(node, offset);
    } catch (_) {
      return 0;
    }
    return r.toString().length;
  }

  /** Same selector the portal stores (lib/targets.ts anchorFor), on body. */
  function anchorFor(range) {
    const exact = range.toString();
    if (!exact.trim()) return null;
    const body = document.body;
    const text = body.textContent || "";
    const start = body.contains(range.startContainer) ? offsetIn(body, range.startContainer, range.startOffset) : 0;
    const end = Math.min(text.length, start + exact.length);
    return {
      exact,
      prefix: text.slice(Math.max(0, start - CONTEXT), start),
      suffix: text.slice(end, end + CONTEXT),
      start,
      end,
    };
  }

  // ── Editor ────────────────────────────────────────────────────────────────
  /** opts: {range?, image?, note?} — a new note on a passage / image, or an edit. */
  function openEditor(opts) {
    bar.hidden = true;
    const editing = opts.note || null;
    const anchor = editing ? null : opts.range ? anchorFor(opts.range) : null;
    const quote = editing ? editing.quote : anchor?.exact || "";
    const image = opts.image || null;
    state.color = editing?.color || state.color;
    const rect = opts.range ? opts.range.getBoundingClientRect() : null;

    card.innerHTML = `
      <header><span class="tag">${editing ? "EDIT NOTE" : image ? "CLIP" : "NOTE"}</span><span class="host">${esc(location.hostname)}</span></header>
      ${quote ? `<blockquote>${esc(quote.length > QUOTE_SHOWN ? quote.slice(0, QUOTE_SHOWN) + "…" : quote)}</blockquote>` : ""}
      ${image ? `<img class="shot" alt="" src="data:${esc(image.media_type)};base64,${image.data_base64}">` : ""}
      <textarea rows="3" placeholder="${quote || image ? "Why it matters… #tags" : "Note on this page… #tags"}"></textarea>
      <footer>
        <span class="dots">${COLORS.map((c) => `<i class="dot ${c}${c === state.color ? " on" : ""}" data-color="${c}" title="${c}"></i>`).join("")}</span>
        <span class="err"></span>
        <button class="ghost" data-act="cancel">Esc</button>
        <button class="go" data-act="save">Save ⏎</button>
      </footer>`;
    const ta = card.querySelector("textarea");
    const err = card.querySelector(".err");
    ta.value = editing?.body_md || "";
    place(card, rect);
    ta.focus();

    let busy = false;
    const close = () => {
      card.hidden = true;
      card.innerHTML = "";
    };
    const save = async () => {
      if (busy) return;
      const body = ta.value.trim();
      if (!editing && !anchor && !image && !body) {
        err.textContent = "write something";
        return;
      }
      busy = true;
      err.textContent = "";
      card.classList.add("busy");
      try {
        if (editing) {
          await api("noteUpdate", { id: editing.id, patch: { body_md: body, color: state.color } });
        } else {
          await api("noteCreate", {
            note: { url: location.href, title: document.title, anchor, body_md: body, color: state.color, image },
          });
          window.getSelection()?.removeAllRanges();
        }
        close();
        flash(editing ? "NOTE UPDATED" : "NOTED // PAWN");
        await loadNotes();
      } catch (e) {
        err.textContent = String(e.message || e);
      } finally {
        busy = false;
        card.classList.remove("busy");
      }
    };
    card.onclick = (ev) => {
      const dot = ev.target.closest(".dot");
      if (dot) {
        state.color = dot.dataset.color;
        card.querySelectorAll(".dot").forEach((d) => d.classList.toggle("on", d === dot));
        return;
      }
      const act = ev.target.closest("button")?.dataset.act;
      if (act === "cancel") close();
      if (act === "save") save();
    };
    card.onkeydown = (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        close();
      } else if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        save();
      }
    };
  }

  // ── Page content for the server ───────────────────────────────────────────
  /** The rendered page: HTML when it fits the server's cap, else its text. */
  function pageContent() {
    let html = "";
    try {
      html = document.documentElement.outerHTML;
    } catch (_) {
      html = "";
    }
    if (html && html.length <= HTML_MAX) return { html };
    return { page_text: (document.body?.innerText || "").slice(0, TEXT_MAX) };
  }

  function quoteOf(range) {
    return (range ? range.toString() : "").trim().slice(0, QUOTE_MAX);
  }

  function quoteBlock(quote) {
    return quote ? `<blockquote>${esc(quote.length > QUOTE_SHOWN ? quote.slice(0, QUOTE_SHOWN) + "…" : quote)}</blockquote>` : "";
  }

  /** Shared shell for the Task / Ask cards: Enter submits, Esc closes. */
  function openCard({ tag, quote, rect, inner, placeholder, submit }) {
    card.innerHTML = `
      <header><span class="tag">${tag}</span><span class="host">${esc(location.hostname)}</span></header>
      ${quoteBlock(quote)}
      <textarea rows="2" placeholder="${esc(placeholder)}"></textarea>
      ${inner || ""}
      <footer>
        <span class="err"></span>
        <button class="ghost" data-act="cancel">Esc</button>
        <button class="go" data-act="save">${tag === "ASK PAWN" ? "Open ⏎" : "Add ⏎"}</button>
      </footer>`;
    const ta = card.querySelector("textarea");
    const err = card.querySelector(".err");
    place(card, rect);
    ta.focus();
    let busy = false;
    const close = () => {
      card.hidden = true;
      card.innerHTML = "";
    };
    const go = async () => {
      if (busy) return;
      busy = true;
      err.textContent = "";
      card.classList.add("busy");
      try {
        await submit(ta.value.trim());
        close();
      } catch (e) {
        err.textContent = String(e.message || e);
      } finally {
        busy = false;
        card.classList.remove("busy");
      }
    };
    card.onkeydown = (ev) => {
      if (ev.key === "Escape") {
        ev.preventDefault();
        close();
      } else if (ev.key === "Enter" && !ev.shiftKey && ev.target === ta) {
        ev.preventDefault();
        go();
      }
    };
    return { close, go, err, ta };
  }

  function localDay(offset) {
    const d = new Date();
    d.setDate(d.getDate() + offset);
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
  }

  // ── Task: a Day check ─────────────────────────────────────────────────────
  function openTask(range) {
    const quote = quoteOf(range);
    let day = "today";
    const ui = openCard({
      tag: "TASK",
      quote,
      rect: range ? range.getBoundingClientRect() : null,
      placeholder: quote ? "What to check (empty: the passage)…" : "What to check…",
      inner: `<div class="chips">
          <button class="chip on" data-day="today">Today</button>
          <button class="chip" data-day="tomorrow">Tomorrow</button>
          <input class="chip date" type="date" min="${localDay(0)}" title="Pick a date">
        </div>`,
      submit: async (text) => {
        if (!text && !quote) throw new Error("write something");
        await api("taskCreate", {
          text: text || quote,
          date: day,
          source: { url: location.href, title: document.title, quote },
        });
        window.getSelection()?.removeAllRanges();
        flash(`CHECK // ${day.toUpperCase()}`);
      },
    });
    const chips = card.querySelectorAll(".chip");
    const pick = (value, el) => {
      day = value;
      chips.forEach((c) => c.classList.toggle("on", c === el));
    };
    card.onclick = (ev) => {
      const chip = ev.target.closest("button.chip");
      if (chip) {
        pick(chip.dataset.day, chip);
        card.querySelector(".date").value = "";
        ui.ta.focus();
        return;
      }
      const act = ev.target.closest("button")?.dataset.act;
      if (act === "cancel") ui.close();
      if (act === "save") ui.go();
    };
    const dateInput = card.querySelector(".date");
    dateInput.addEventListener("change", () => {
      if (dateInput.value) pick(dateInput.value, dateInput);
    });
  }

  // ── Ask: a portal chat on the passage ─────────────────────────────────────
  function openAsk(range) {
    const quote = quoteOf(range);
    const ui = openCard({
      tag: "ASK PAWN",
      quote,
      rect: range ? range.getBoundingClientRect() : null,
      placeholder: "Your question (optional, you can write it in the portal)…",
      submit: async (question) => {
        await api("ask", { url: location.href, title: document.title, quote, question, ...pageContent() });
        window.getSelection()?.removeAllRanges();
        flash("ASKING // PORTAL");
      },
    });
    card.onclick = (ev) => {
      const act = ev.target.closest("button")?.dataset.act;
      if (act === "cancel") ui.close();
      if (act === "save") ui.go();
    };
  }

  // ── Library: save the page ────────────────────────────────────────────────
  async function saveToLibrary(range) {
    const selection = quoteOf(range);
    flash("SAVING…");
    try {
      const res = await api("librarySave", { url: location.href, title: document.title, selection, ...pageContent() });
      flash(res?.created ? "SAVED // LIBRARY" : "LIBRARY // REFRESHED");
      return res;
    } catch (e) {
      flash(String(e.message || e), "bad");
      throw e;
    }
  }

  // ── Note card (click on a highlight) ──────────────────────────────────────
  function showNote(note, rect) {
    bar.hidden = true;
    setActive(note.id);
    const when = note.created_at ? new Date(note.created_at).toLocaleString() : "";
    const body = esc(note.body_md || "").replace(/!\[\[[^\]]+\]\]/g, "[image]").replace(/\n/g, "<br>");
    card.innerHTML = `
      <header><span class="tag">NOTE</span><span class="host">${esc(when)}</span></header>
      ${note.quote ? `<blockquote>${esc(note.quote.length > QUOTE_SHOWN ? note.quote.slice(0, QUOTE_SHOWN) + "…" : note.quote)}</blockquote>` : ""}
      ${body ? `<p class="body">${body}</p>` : `<p class="body muted">no note, just the highlight</p>`}
      ${note.tags?.length ? `<p class="tags">${note.tags.map((t) => `<span>#${esc(t)}</span>`).join(" ")}</p>` : ""}
      <footer>
        <button class="ghost danger" data-act="delete">Delete</button>
        <span class="err"></span>
        <button class="ghost" data-act="close">Close</button>
        <button class="go" data-act="edit">Edit</button>
      </footer>`;
    place(card, rect);
    const close = () => {
      card.hidden = true;
      setActive("");
    };
    let armed = false;
    card.onkeydown = (ev) => ev.key === "Escape" && close();
    card.onclick = async (ev) => {
      const btn = ev.target.closest("button");
      const act = btn?.dataset.act;
      if (act === "close") close();
      if (act === "edit") openEditor({ note });
      if (act === "delete") {
        if (!armed) {
          armed = true;
          btn.textContent = "Sure?";
          return;
        }
        try {
          await api("noteDelete", { id: note.id, url: note.page_url });
          close();
          flash("NOTE DELETED");
          await loadNotes();
        } catch (e) {
          card.querySelector(".err").textContent = String(e.message || e);
        }
      }
    };
  }

  document.addEventListener("mousedown", (ev) => {
    if (!card.hidden && !ev.composedPath().includes(host)) {
      card.hidden = true;
      setActive("");
    }
  });
  document.addEventListener("click", (ev) => {
    if (ev.button !== 0 || !state.entries.length || ev.composedPath().includes(host)) return;
    if (currentRange()) return;
    const hit = hitTest(ev.clientX, ev.clientY);
    if (hit) showNote(hit.note, hit.range.getBoundingClientRect());
  });

  // ── Highlights ────────────────────────────────────────────────────────────
  function supported() {
    return typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined";
  }

  function paint() {
    state.entries = [];
    state.orphans = [];
    const text = state.notes.some((n) => n.anchor) ? document.body?.textContent || "" : "";
    for (const note of state.notes) {
      if (!note.anchor) continue;
      const hit = A.locate(text, note.anchor);
      const range = hit && A.rangeFromOffsets(document.body, hit.start, hit.end);
      if (range) state.entries.push({ note, range });
      else state.orphans.push(note.id);
    }
    if (!supported()) return;
    for (const c of [...COLORS, "active"]) CSS.highlights.delete(`pawn-web-${c}`);
    for (const c of COLORS) {
      const ranges = state.entries.filter((e) => (e.note.color || "yellow") === c).map((e) => e.range);
      if (ranges.length) CSS.highlights.set(`pawn-web-${c}`, new Highlight(...ranges));
    }
    const active = state.entries.find((e) => e.note.id === state.activeId);
    if (active) {
      const h = new Highlight(active.range);
      h.priority = 1;
      CSS.highlights.set("pawn-web-active", h);
    }
  }

  function setActive(id) {
    state.activeId = id;
    if (supported()) {
      CSS.highlights.delete("pawn-web-active");
      const e = state.entries.find((x) => x.note.id === id);
      if (e) {
        const h = new Highlight(e.range);
        h.priority = 1;
        CSS.highlights.set("pawn-web-active", h);
      }
    }
  }

  function inRects(range, x, y) {
    for (const r of range.getClientRects()) {
      if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return true;
    }
    return false;
  }

  function hitTest(x, y) {
    let pick = null;
    for (const e of state.entries) {
      if (!inRects(e.range, x, y)) continue;
      if (!pick || e.range.toString().length < pick.range.toString().length) pick = e;
    }
    return pick;
  }

  async function loadNotes() {
    try {
      const data = await api("notesFor", { url: location.href });
      state.notes = data?.notes || [];
    } catch (_) {
      state.notes = [];
    }
    paint();
  }

  function focusNote(id) {
    const e = state.entries.find((x) => x.note.id === id);
    if (!e) {
      const note = state.notes.find((n) => n.id === id);
      if (note) showNote(note, null);
      return !!note;
    }
    const el = e.range.startContainer.parentElement;
    el?.scrollIntoView({ block: "center", behavior: "smooth" });
    setTimeout(() => showNote(e.note, e.range.getBoundingClientRect()), 450);
    return true;
  }

  // Dynamic pages: repaint once things settle, and follow SPA navigation.
  let repaintTimer = 0;
  new MutationObserver((records) => {
    if (!state.notes.length || records.every((r) => host.contains(r.target) || r.target === host)) return;
    clearTimeout(repaintTimer);
    repaintTimer = setTimeout(paint, 1200);
  }).observe(document.body, { childList: true, subtree: true, characterData: true });
  setInterval(() => {
    if (location.href !== state.href) {
      state.href = location.href;
      card.hidden = true;
      bar.hidden = true;
      loadNotes();
    }
  }, 1000);

  // ── Clip ──────────────────────────────────────────────────────────────────
  async function clipRegion() {
    bar.hidden = true;
    const res = await chrome.runtime.sendMessage({ type: "pawn-clip", mode: "region" });
    if (!res?.ok && !/cancel|too small/i.test(res?.error || "")) flash(res?.error || "Clip failed", "bad");
  }

  // ── Messages ──────────────────────────────────────────────────────────────
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    switch (msg?.type) {
      case "pawn-ping":
        sendResponse({ ok: true });
        return false;
      case "pawn-page-content":
        // Trail: the rendered page of a visit the user stayed on.
        sendResponse({ ok: true, ...pageContent() });
        return false;
      case "pawn-note-start":
        openEditor({ range: currentRange() });
        sendResponse({ ok: true });
        return false;
      case "pawn-action": {
        // From the context menu, a command or the rail.
        const range = currentRange() || (bar.hidden ? null : state.range);
        Promise.resolve(runAction(String(msg.act || "note"), range))
          .then((data) => sendResponse({ ok: true, data }))
          .catch((e) => sendResponse({ ok: false, error: String(e.message || e) }));
        return true;
      }
      case "pawn-note-image":
        openEditor({ image: msg.image });
        sendResponse({ ok: true });
        return false;
      case "pawn-notes-changed":
        loadNotes();
        return false;
      case "pawn-focus-note":
        sendResponse({ ok: focusNote(msg.id) });
        return false;
      case "pawn-page-state":
        sendResponse({
          ok: true,
          url: location.href,
          title: document.title,
          selection: currentRange()?.toString() || "",
          orphans: state.orphans,
        });
        return false;
      default:
        return false;
    }
  });

  // ── Start ─────────────────────────────────────────────────────────────────
  (async () => {
    try {
      state.settings = { ...state.settings, ...(await api("settings")) };
    } catch (_) {
      /* not configured yet: the bar still shows, saving explains why */
    }
    // The portal has its own annotations; stay out of its way.
    const own = [state.settings.serverUrl, state.settings.portalUrl].filter(Boolean).map((u) => {
      try {
        return new URL(u).origin;
      } catch (_) {
        return "";
      }
    });
    if (own.includes(location.origin)) {
      host.remove();
      return;
    }
    await loadNotes();
    const res = await chrome.runtime.sendMessage({ type: "pawn-focus-take" }).catch(() => null);
    if (res?.ok && res.data) setTimeout(() => focusNote(res.data), 600);
  })();

  function css() {
    return `
:host { all: initial; }
* { box-sizing: border-box; }
.bar, .card, .toast {
  --neon: #5ce1ff; --hot: #ff4d9a; --bg: #0b1219; --text: #e7f4fb;
  --muted: rgba(180, 220, 235, 0.72); --line: rgba(92, 225, 255, 0.34);
  position: fixed; font: 13px/1.4 "Rajdhani", "Oxanium", "Space Grotesk", system-ui, sans-serif;
  color: var(--text); background: var(--bg); border: 1px solid var(--line);
  box-shadow: 0 0 0 1px rgba(0,0,0,.5), 0 8px 28px rgba(0,0,0,.55), 0 0 14px rgba(92,225,255,.18);
}
[hidden] { display: none !important; }
.bar {
  display: flex; gap: 2px; padding: 3px;
  clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
}
button {
  font: 600 12px/1 "Share Tech Mono", "JetBrains Mono", ui-monospace, monospace;
  letter-spacing: .06em; text-transform: uppercase; cursor: pointer;
  color: var(--neon); background: transparent; border: 1px solid transparent; padding: 6px 9px;
}
button b { color: var(--hot); font-weight: 700; }
button:hover { border-color: var(--line); background: rgba(92,225,255,.08); text-shadow: 0 0 6px currentColor; }
.card {
  width: min(380px, calc(100vw - 16px)); padding: 10px 12px 10px;
  clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px));
}
.card.busy { opacity: .7; pointer-events: none; }
header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;
  font: 11px/1 "Share Tech Mono", ui-monospace, monospace; letter-spacing: .12em; color: var(--muted); }
.tag { color: var(--neon); text-shadow: 0 0 6px currentColor; border-left: 2px solid var(--hot); padding-left: 6px; }
.host { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 60%; }
blockquote { margin: 0 0 8px; padding: 6px 8px; border-left: 2px solid var(--neon);
  background: rgba(92,225,255,.06); color: var(--text); max-height: 120px; overflow: auto; white-space: pre-wrap; }
img.shot { display: block; max-width: 100%; max-height: 180px; margin: 0 auto 8px; border: 1px solid var(--line); }
textarea { width: 100%; resize: vertical; min-height: 64px; padding: 7px 8px; color: var(--text);
  background: #070b10; border: 1px solid var(--line); outline: none;
  font: 14px/1.4 "Rajdhani", "Space Grotesk", system-ui, sans-serif; }
textarea:focus { border-color: var(--neon); box-shadow: 0 0 0 1px var(--neon), 0 0 10px rgba(92,225,255,.25); }
footer { display: flex; align-items: center; gap: 4px; margin-top: 8px; }
.dots { display: flex; gap: 6px; margin-right: auto; }
.dot { width: 12px; height: 12px; border-radius: 50%; cursor: pointer; border: 1px solid rgba(255,255,255,.25); }
.dot.on { outline: 1px solid var(--neon); outline-offset: 2px; box-shadow: 0 0 6px var(--neon); }
.dot.yellow { background: #ffd500; } .dot.green { background: #4caf50; } .dot.blue { background: #2196f3; }
.dot.pink { background: #e91e63; } .dot.purple { background: #9c27b0; }
.err { color: var(--hot); font-size: 12px; flex: 1; text-align: right; }
.chips { display: flex; gap: 4px; margin-top: 8px; align-items: center; }
.chip { border: 1px solid var(--line); color: var(--muted); padding: 5px 8px; }
.chip.on { color: var(--neon); border-color: var(--neon); box-shadow: 0 0 6px rgba(92,225,255,.35); }
input.chip.date { background: #070b10; font: 12px "Share Tech Mono", ui-monospace, monospace; color-scheme: dark; }
.go { color: #070b10; background: var(--neon); border-color: var(--neon); }
.go:hover { background: var(--neon); box-shadow: 0 0 10px var(--neon); text-shadow: none; }
.ghost { color: var(--muted); }
.danger:hover { color: var(--hot); border-color: var(--hot); }
.body { margin: 0 0 6px; white-space: normal; word-wrap: break-word; max-height: 220px; overflow: auto; font-size: 14px; }
.muted { color: var(--muted); font-style: italic; }
.tags { margin: 0 0 4px; font: 11px "Share Tech Mono", ui-monospace, monospace; color: var(--neon); }
.toast { right: 16px; bottom: 16px; padding: 8px 12px; letter-spacing: .12em;
  font: 12px/1 "Share Tech Mono", ui-monospace, monospace; color: var(--neon); }
.toast.bad { color: var(--hot); border-color: var(--hot); }
`;
  }
})();
