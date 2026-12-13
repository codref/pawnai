/**
 * Pawn connector: Outlook on the web (new Outlook, outlook.cloud.microsoft).
 *
 * Runs in the page's MAIN world from document_start (manifest content
 * script). Outlook's data worker answers the page over a Comlink-style
 * MessagePort RPC: {type: "APPLY", path: ["complete"], argumentList:
 * [{value: reqId}, {value: <GraphQL result>}]}. We wrap the
 * MessageEvent.prototype.data getter and keep only two result shapes:
 *
 *   data.calendarEvents.events[]          (a week of the calendar)
 *   data.fullCalendarEvent.calendarEvent  (one opened event)
 *
 * The same port also carries the page's bearer token. Nothing else is ever
 * stored or returned: every event is copied field by field from an
 * allowlist, so no token, mailbox id or other payload leaves this page.
 *
 * The background script calls the API below through
 * chrome.scripting.executeScript({world: "MAIN"}). See docs/CONNECTORS.md.
 */
(() => {
  const KEY = Symbol.for("pawn.connector.outlook");
  if (window[KEY]) return;

  const MAX_LISTS = 80;
  // Pages walked each way at most (the server keeps ranges near today too):
  // a wrong year must not page Outlook for minutes.
  const MAX_WEEKS_BACK = 10;
  const MAX_WEEKS_AHEAD = 27;
  const state = {
    lists: [], // {seq, at, events: [...]}
    details: new Map(), // id -> event
    seq: 0,
    seen: new WeakSet(),
    installedAt: Date.now(),
  };

  // ── Allowlisted copies ─────────────────────────────────────────────────────
  const SCALARS = [
    "id",
    "UID",
    "SeriesId",
    "InstanceKey",
    "Subject",
    "Start",
    "End",
    "StartTimeZoneId",
    "EndTimeZoneId",
    "IsAllDayEvent",
    "IsCancelled",
    "IsMeeting",
    "IsOrganizer",
    "IsRecurring",
    "CalendarItemType",
    "ResponseType",
    "FreeBusyType",
    "Location",
    "Preview",
    "Sensitivity",
    "OnlineMeetingJoinUrl",
    "OnlineMeetingProvider",
    "IsOnlineMeeting",
    "LastModifiedTime",
    "HasRecap",
  ];

  function str(v, max) {
    return typeof v === "string" ? v.slice(0, max || 2000) : v === null || v === undefined ? null : v;
  }

  function mailbox(raw) {
    const box = raw && typeof raw === "object" ? raw.Mailbox || raw : null;
    if (!box || typeof box !== "object") return null;
    return { Mailbox: { Name: str(box.Name, 200), EmailAddress: str(box.EmailAddress, 200) } };
  }

  function people(list) {
    if (!Array.isArray(list)) return undefined;
    return list.slice(0, 200).map((p) => ({
      ...(mailbox(p) || { Mailbox: {} }),
      ResponseType: str(p && p.ResponseType, 40),
    }));
  }

  function htmlToText(html) {
    // No DOMParser: Outlook enforces Trusted Types.
    return String(html || "")
      .replace(/<(script|style)[\s\S]*?<\/\1>/gi, " ")
      .replace(/<br\s*\/?>/gi, "\n")
      .replace(/<\/(p|div|li|tr|h\d)>/gi, "\n")
      .replace(/<[^>]+>/g, " ")
      .replace(/&nbsp;/g, " ")
      .replace(/&amp;/g, "&")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&quot;/g, '"')
      .replace(/&#39;/g, "'")
      .replace(/[ \t]+/g, " ")
      .replace(/\n\s*\n+/g, "\n")
      .trim()
      .slice(0, 6000);
  }

  function trimEvent(e, full) {
    if (!e || typeof e !== "object") return null;
    const out = {};
    for (const k of SCALARS) {
      if (k in e) out[k] = str(e[k], k === "Preview" ? 600 : 2000);
    }
    if (Array.isArray(e.Categories)) out.Categories = e.Categories.slice(0, 20).map((c) => str(c, 100));
    const org = mailbox(e.Organizer);
    if (org) out.Organizer = org;
    if (Array.isArray(e.Locations)) {
      out.Locations = e.Locations.slice(0, 5).map((l) => ({ DisplayName: str(l && l.DisplayName, 300) }));
    }
    if (full) {
      out.RequiredAttendees = people(e.RequiredAttendees) || [];
      out.OptionalAttendees = people(e.OptionalAttendees) || [];
      if (e.Body && typeof e.Body === "object" && e.Body.Value) {
        out.BodyText = e.Body.BodyType === "HTML" ? htmlToText(e.Body.Value) : str(e.Body.Value, 6000);
      }
    }
    return out;
  }

  function inspect(v) {
    if (!v || typeof v !== "object" || v.type !== "APPLY") return;
    if (!Array.isArray(v.path) || v.path[0] !== "complete") return;
    const arg = Array.isArray(v.argumentList) ? v.argumentList[1] : null;
    const data = arg && arg.value && arg.value.data;
    if (!data || typeof data !== "object") return;
    const ce = data.calendarEvents;
    if (ce && Array.isArray(ce.events)) {
      state.seq += 1;
      state.lists.push({
        seq: state.seq,
        at: Date.now(),
        events: ce.events.map((e) => trimEvent(e, false)).filter(Boolean),
      });
      if (state.lists.length > MAX_LISTS) state.lists.shift();
    }
    const fce = data.fullCalendarEvent && data.fullCalendarEvent.calendarEvent;
    if (fce && fce.id) {
      state.seq += 1;
      state.details.set(fce.id, { seq: state.seq, event: trimEvent(fce, true) });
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
          // Each message is read by several listeners: inspect it once.
          if (v && typeof v === "object" && !state.seen.has(this)) {
            state.seen.add(this);
            inspect(v);
          }
        } catch (_) {
          /* never break the page */
        }
        return v;
      },
    });
  }

  // ── Page helpers ───────────────────────────────────────────────────────────
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const NEXT_RE = /^(go to next week|next week|settimana successiva|vai alla settimana successiva|nächste woche|semaine suivante|semana siguiente)/i;
  const PREV_RE = /^(go to previous week|previous week|settimana precedente|vai alla settimana precedente|vorherige woche|semaine précédente|semana anterior)/i;
  const WEEK_RE = /^(week|settimana|woche|semaine|semana)$/i;

  function button(re) {
    return [...document.querySelectorAll("button[aria-label]")].find((b) =>
      re.test((b.getAttribute("aria-label") || "").trim())
    );
  }

  async function waitFor(fn, ms) {
    const until = Date.now() + ms;
    while (Date.now() < until) {
      const v = fn();
      if (v) return v;
      await sleep(250);
    }
    return null;
  }

  /** Wait until a new message newer than *seq* arrives and the stream settles. */
  async function settle(seq, ms, pick) {
    const until = Date.now() + ms;
    let got = null;
    let quietSince = 0;
    while (Date.now() < until) {
      const now = pick(seq);
      if (now) {
        if (!got || now.seq !== got.seq) {
          got = now;
          quietSince = Date.now();
        } else if (Date.now() - quietSince > 900) {
          return got;
        }
      }
      await sleep(150);
    }
    return got;
  }

  function newerLists(seq) {
    const fresh = state.lists.filter((l) => l.seq > seq);
    return fresh.length ? { seq: fresh[fresh.length - 1].seq, lists: fresh } : null;
  }

  function isoDay(d) {
    const p = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
  }

  function parseDay(s) {
    const [y, m, d] = String(s).split("-").map(Number);
    return new Date(y, m - 1, d);
  }

  function addDays(d, n) {
    const x = new Date(d.getTime());
    x.setDate(x.getDate() + n);
    return x;
  }

  function mondayOf(d) {
    const x = new Date(d.getFullYear(), d.getMonth(), d.getDate());
    const dow = (x.getDay() + 6) % 7; // Monday = 0
    return addDays(x, -dow);
  }

  function signedIn() {
    return /(^|\.)outlook\.(cloud\.microsoft|office\.com|office365\.com|live\.com)$/i.test(location.hostname);
  }

  async function openItem(id, ms) {
    const before = state.details.get(id);
    history.pushState({}, "", "/calendar/item/" + encodeURIComponent(id));
    dispatchEvent(new PopStateEvent("popstate", { state: {} }));
    const got = await waitFor(() => {
      const d = state.details.get(id);
      return d && (!before || d.seq > before.seq) ? d : null;
    }, ms);
    return got ? got.event : before ? before.event : null;
  }

  async function backToCalendar() {
    history.pushState({}, "", "/calendar/view/week");
    dispatchEvent(new PopStateEvent("popstate", { state: {} }));
    await sleep(600);
  }

  // ── API ────────────────────────────────────────────────────────────────────
  const api = {
    version: 1,

    async health() {
      const ready = await waitFor(() => button(NEXT_RE), 20000);
      return {
        signed_in: signedIn() && !!ready,
        host: location.hostname,
        flavour: /cloud\.microsoft$/i.test(location.hostname) ? "new" : "classic-or-new",
        calendar_ready: !!ready,
        weeks_seen: state.lists.length,
        method: "tap",
      };
    },

    /**
     * Read [from, to] (YYYY-MM-DD, local days). Expects a freshly loaded
     * calendar tab (weeks Outlook has already shown are served from its cache
     * and send nothing again). Week k covers Monday(today)+7k … +6.
     */
    async range(args) {
      const warnings = [];
      const from = parseDay(args.from);
      const to = parseDay(args.to);
      const detailUntil = args.detail_until ? parseDay(args.detail_until) : null;
      const nextBtn = await waitFor(() => button(NEXT_RE), 45000);
      if (!nextBtn) throw new Error("Outlook calendar did not load (not signed in, or a different language?)");
      // Boot data for the current week arrives while the app loads.
      await settle(0, 5000, newerLists);
      const weekBtn = button(WEEK_RE);
      if (weekBtn && weekBtn.getAttribute("aria-pressed") !== "true" && weekBtn.getAttribute("aria-checked") !== "true") {
        const seq = state.seq;
        weekBtn.click();
        await settle(seq, 3000, newerLists);
      }
      const week0 = mondayOf(new Date());
      const offsetOf = (d) => Math.floor((mondayOf(d) - week0) / (7 * 86400000) + 0.01);
      const lo = Math.max(-MAX_WEEKS_BACK, Math.min(0, offsetOf(from)));
      const hi = Math.min(MAX_WEEKS_AHEAD, Math.max(0, offsetOf(to)));
      if (offsetOf(to) < -MAX_WEEKS_BACK || offsetOf(from) > MAX_WEEKS_AHEAD) {
        throw new Error(`range ${args.from} … ${args.to} is too far from this week (wrong year?)`);
      }
      if (lo > offsetOf(from) || hi < offsetOf(to)) warnings.push("range clipped to the weeks near today");
      const covered = new Set();
      const coverWeek = (k) => {
        for (let i = 0; i < 7; i++) covered.add(isoDay(addDays(week0, 7 * k + i)));
      };
      if (state.lists.length) coverWeek(0);
      else warnings.push("no data for the current week at load");
      const step = async (re, k) => {
        const b = button(re);
        if (!b) {
          warnings.push(`week ${k}: navigation button missing`);
          return false;
        }
        const seq = state.seq;
        b.click();
        const got = await settle(seq, 7000, newerLists);
        if (got) coverWeek(k);
        else warnings.push(`week ${k}: no data (cached or slow)`);
        return true;
      };
      let at = 0;
      for (let k = -1; k >= lo; k--) {
        if (!(await step(PREV_RE, k))) break;
        at = k;
      }
      while (at < 0) {
        const b = button(NEXT_RE);
        if (!b) break;
        b.click();
        at += 1;
        await sleep(400);
      }
      for (let k = 1; k <= hi; k++) {
        if (!(await step(NEXT_RE, k))) break;
      }
      // Union of every week list, newest copy of an event wins.
      const byId = new Map();
      for (const l of state.lists) for (const e of l.events) if (e && e.id) byId.set(e.id, e);
      const events = [...byId.values()];
      const details = [];
      if (detailUntil) {
        const limit = isoDay(detailUntil);
        const lower = isoDay(from);
        const wanted = events.filter((e) => {
          if (!e.IsMeeting || e.IsCancelled || !e.Start) return false;
          const day = isoDay(new Date(e.Start));
          return day >= lower && day <= limit;
        });
        for (const e of wanted.slice(0, 40)) {
          const full = await openItem(e.id, 9000);
          if (full) details.push(full);
          else warnings.push(`no detail for ${String(e.Subject || "").slice(0, 60)}`);
        }
        if (wanted.length) await backToCalendar();
      }
      const days = [];
      for (let d = new Date(from.getTime()); d <= to; d = addDays(d, 1)) days.push(isoDay(d));
      const coveredDays = days.filter((d) => covered.has(d));
      return {
        events,
        details,
        covered_days: coveredDays,
        complete: coveredDays.length === days.length,
        method: "tap",
        warnings,
      };
    },

    async event(args) {
      await waitFor(() => button(NEXT_RE) || document.querySelector("[role=main]"), 45000);
      const full = await openItem(args.id, 12000);
      if (!full) throw new Error("Outlook did not load that event");
      return { event: full, method: "tap" };
    },
  };

  Object.defineProperty(window, KEY, { value: api, configurable: false, enumerable: false });
})();
