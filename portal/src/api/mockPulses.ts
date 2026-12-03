// Mock pulses (VITE_PAWN_MOCK=1): a few pulses in each state, their event
// logs, and the actions the Pulses tab and chat cards call. Changes made here
// also post a card into the pulse's chat through `post` (MockApi wires it).
import {
  HttpError,
  type Pulse,
  type PulseDetail,
  type PulseDisplay,
  type PulseEntries,
  type PulseEntry,
  type PulseEntryStatus,
  type PulseEvent,
  type PulseMark,
  type PulseRow,
  type PulseRun,
  type PulseSubscribe,
  type PulseSubscription,
} from "./types";

const short = () => Math.random().toString(16).slice(2, 12);
const ago = (min: number) => new Date(Date.now() - min * 60_000).toISOString();
const ahead = (min: number) => new Date(Date.now() + min * 60_000).toISOString();

type Poster = (pulse: Pulse, event: PulseEvent) => void;

export class MockPulses {
  private rows = new Map<string, Pulse>();
  private events: PulseEvent[] = [];
  private samples = new Map<string, Record<string, unknown>[]>();
  private feeds = new Map<string, PulseEntry[]>();
  private runs = new Map<string, PulseRun[]>();
  private subs: PulseSubscription[] = [];
  /** Set by MockApi: appends a card message to the pulse's chat. */
  post: Poster = () => {};

  constructor() {
    const tv = this.add({
      name: "TV deals",
      recipe: "tv-55",
      schedule: "every 1h",
      condition_kind: "code",
      condition: "num(price) < 500",
      status: "active",
      last_run_at: ago(12),
      last_alert_at: ago(130),
      next_run_at: ahead(48),
      entries: 24,
    });
    this.samples.set(tv.id, [
      { id: "a1", title: 'OLED 55" C3', price: "€ 649", url: "https://shop.example/a1" },
      { id: "b2", title: 'QLED 55" Q70', price: "€ 499", url: "https://shop.example/b2" },
      { id: "c3", title: 'LED 55" basic', price: "€ 379", url: "https://shop.example/c3" },
    ]);
    this.log(tv, "proposed", "agent", "Start pulse TV deals? every 1h, alert on code (num(price) < 500)", 600);
    this.log(tv, "approved", "user", "approved the pulse; it runs now, then every 1h", 590);
    this.log(tv, "run", "system", "recorded a baseline of 24 entries; alerts start next run", 589);
    this.log(tv, "alert", "system", 'QLED 55" Q70 (price: € 499)', 130, "mock-item-1");
    this.log(tv, "run", "system", "nothing to alert (0 new, 2 changed)", 12);

    const hn = this.add({
      name: "HN front page 500+",
      recipe: "hn-front",
      schedule: "every 30m",
      condition_kind: "code",
      condition: "num(points) > 500",
      status: "paused",
      paused_reason: "the recipe note changed; approve the new version",
      pending_sha256: "f00d".repeat(16),
      last_run_at: ago(300),
      last_error: "the selectors stopped matching",
      entries: 30,
      interrupt: true,
    });
    this.log(hn, "recipe_changed", "system", "Approve the edited recipe for pulse HN front page 500+?", 280);

    const trending = this.add({
      name: "HN Trending (200+ pts)",
      recipe: "hn-trending-200",
      schedule: "every 2h",
      condition_kind: "new",
      status: "active",
      last_run_at: ago(3),
      next_run_at: ahead(117),
      interrupt: true,
      entries: HN_STORIES.length,
      display: {
        title: "title",
        link: "url",
        columns: [
          { field: "score", type: "number", chart: "spark" },
          { field: "comments", type: "number" },
          { field: "url", type: "link", label: "site" },
          { field: "discussion", type: "link", label: "thread" },
        ],
        sort: { field: "score", desc: true },
        view: "table",
        charts: [
          { kind: "bar", y: "new" },
          { kind: "line", y: "count" },
          { kind: "line", y: "score.max" },
        ],
        inferred: true,
      },
    });
    this.seedFeed(trending.id);
    this.log(trending, "approved", "user", "approved the pulse; it runs now, then every 2h", 240);
    this.log(trending, "run", "system", "recorded a baseline of 11 entries; alerts start next run", 239);
    this.log(trending, "alert", "system", "Show HN: misa77 (score 241) (+1 more)", 3, "mock-item-hn", {
      matches: 2,
      entries: HN_STORIES.slice(-2),
    });

    const cve = this.add({
      name: "CVEs for my stack",
      recipe: "cve-feed",
      schedule: "cron 0 8 * * * (Europe/Rome)",
      condition_kind: "llm",
      condition: "affects nginx, PostgreSQL or FastAPI",
      status: "proposed",
    });
    this.log(cve, "proposed", "agent", "Start pulse CVEs for my stack? daily at 8", 5);
  }

  /** An HN-like feed with score histories and a run series, for tables and charts. */
  private seedFeed(id: string): void {
    const runs: PulseRun[] = [];
    const entries: PulseEntry[] = HN_STORIES.map((story, i) => {
      const firstSeen = i < HN_STORIES.length - 2 ? 240 - i * 9 : 3;
      const points = Math.max(1, Math.floor(firstSeen / 30));
      const base = Number(story.score);
      const history = Array.from({ length: points }, (_, k) => ({
        t: ago(firstSeen - k * 30),
        score: Math.round(base * (0.45 + (0.55 * (k + 1)) / points)),
        comments: Math.round(Number(story.comments) * (0.3 + (0.7 * (k + 1)) / points)),
      }));
      return {
        key: String(story.url),
        data: story,
        first_seen_at: ago(firstSeen),
        last_seen_at: ago(3),
        changed_at: points > 1 ? ago(3) : null,
        gone_at: i === 4 ? ago(3) : null,
        alerted_at: firstSeen === 3 ? ago(3) : null,
        read: i < 3,
        saved: i === 1,
        fresh: firstSeen === 3,
        updated: points > 1,
        history,
      };
    });
    for (let k = 0; k < 9; k++) {
      runs.push({
        t: ago(240 - k * 30),
        count: 9 + (k % 3),
        new: k === 0 ? 9 : k % 4 === 0 ? 2 : k % 3 === 0 ? 1 : 0,
        changed: 6 + (k % 5),
        gone: k % 4 === 0 && k ? 1 : 0,
        alerted: k === 8 ? 2 : 0,
        metrics: { score: { min: 200 + k * 2, max: 900 + k * 40, avg: 420 + k * 9, sum: 4200 + k * 90 } },
      });
    }
    this.feeds.set(id, entries);
    this.runs.set(id, runs);
  }

  entries(id: string, opts: { status?: PulseEntryStatus; q?: string } = {}): PulseEntries {
    const p = this.get(id);
    const all = this.feeds.get(id) ?? this.sampleFeed(id);
    const current = all.filter((e) => !e.gone_at);
    const pick: Record<PulseEntryStatus, PulseEntry[]> = {
      current,
      all,
      unread: current.filter((e) => !e.read),
      alerted: all.filter((e) => e.alerted_at),
      saved: all.filter((e) => e.saved),
      gone: all.filter((e) => e.gone_at),
      new: current.filter((e) => e.fresh),
    };
    const totals = Object.fromEntries(Object.entries(pick).map(([k, v]) => [k, v.length])) as Record<PulseEntryStatus, number>;
    let list = pick[opts.status ?? "current"];
    if (opts.q) list = list.filter((e) => JSON.stringify(e.data).toLowerCase().includes(opts.q!.toLowerCase()));
    return {
      entries: list.map((e) => ({ ...e })),
      total: list.length,
      totals,
      display: p.display ?? null,
      previous_run_at: ago(33),
    };
  }

  private sampleFeed(id: string): PulseEntry[] {
    const feed = (this.samples.get(id) ?? []).map((data) => ({
      key: String(data.id),
      data,
      first_seen_at: ago(600),
      last_seen_at: ago(12),
      changed_at: null,
      gone_at: null,
      alerted_at: null,
      read: false,
      saved: false,
      fresh: false,
      updated: false,
      history: [],
    }));
    this.feeds.set(id, feed);
    return feed;
  }

  mark(id: string, action: PulseMark, keys: string[] | null): { changed: number; unread: number } {
    this.get(id);
    let changed = 0;
    for (const e of this.feeds.get(id) ?? []) {
      if (keys ? !keys.includes(e.key) : e.gone_at) continue;
      const before = `${e.read}${e.saved}`;
      if (action === "read") e.read = true;
      if (action === "unread") e.read = false;
      if (action === "save") e.saved = true;
      if (action === "unsave") e.saved = false;
      if (before !== `${e.read}${e.saved}`) changed++;
    }
    return { changed, unread: this.unread(id) };
  }

  subscribe(id: string, body: PulseSubscribe, extra: Partial<PulseSubscription>): PulseSubscription {
    this.get(id);
    const ref = extra.conversation && body.target_kind === "chat" ? extra.conversation : body.target_ref;
    let sub = this.subs.find((s) => s.pulse_id === id && s.target_kind === body.target_kind && s.target_ref === ref);
    if (!sub) {
      sub = {
        id: short(),
        pulse_id: id,
        target_kind: body.target_kind,
        target_ref: ref,
        mode: "alert",
        cron_expression: null,
        react: false,
        last_delivered_at: null,
      };
      this.subs.push(sub);
    }
    Object.assign(sub, extra, {
      mode: body.mode ?? "alert",
      cron_expression: body.mode === "digest" ? body.cron || "0 8 * * *" : null,
      react: !!body.react,
    });
    return { ...sub };
  }

  unsubscribe(subId: string): PulseSubscription {
    const sub = this.subs.find((s) => s.id === subId);
    if (!sub) throw new HttpError(422, `no subscription '${subId}'`);
    this.subs = this.subs.filter((s) => s !== sub);
    return sub;
  }

  unread(id: string): number {
    return (this.feeds.get(id) ?? []).filter((e) => !e.read && !e.gone_at).length;
  }

  series(id: string): PulseRun[] {
    this.get(id);
    return [...(this.runs.get(id) ?? [])];
  }

  setDisplay(id: string, display: PulseDisplay): { pulse: Pulse; event: PulseEvent | null } {
    const p = this.get(id);
    const before = p.display ?? null;
    p.display = { ...display, inferred: false };
    const event = this.log(p, "edited", "user", "display: changed", 0, null, { before: { display: before }, after: { display: p.display } });
    return { pulse: { ...p }, event };
  }

  private add(p: Partial<Pulse> & { name: string; recipe: string }): Pulse {
    const row: Pulse = {
      id: short(),
      sha256: "a".repeat(64),
      pending_sha256: null,
      device: "",
      schedule: "every 1h",
      condition_kind: "new",
      condition: null,
      interrupt: false,
      status: "active",
      paused_reason: null,
      failures: 0,
      repairs: 0,
      entries: null,
      last_error: null,
      next_run_at: null,
      last_run_at: null,
      last_alert_at: null,
      origin_conversation: null,
      created_at: ago(700),
      ...p,
    };
    this.rows.set(row.id, row);
    return row;
  }

  private log(
    p: Pulse,
    kind: string,
    actor: string,
    text: string,
    agoMin = 0,
    itemId: string | null = null,
    data: Record<string, unknown> = {},
  ): PulseEvent {
    const ev: PulseEvent = {
      id: short(),
      pulse_id: p.id,
      kind,
      actor,
      text,
      item_id: itemId,
      data,
      conversation: p.origin_conversation,
      delivered: actor !== "system",
      created_at: ago(agoMin),
    };
    this.events.unshift(ev);
    return ev;
  }

  /** Link the seeded pulses to a chat (MockApi seeds one called "Watch TV prices"). */
  linkAll(conversation: string): Pulse[] {
    for (const p of this.rows.values()) p.origin_conversation = conversation;
    for (const e of this.events) e.conversation = conversation;
    return [...this.rows.values()];
  }

  eventsFor(pulseId: string): PulseEvent[] {
    return this.events.filter((e) => e.pulse_id === pulseId);
  }

  count(conversation: string): number {
    return [...this.rows.values()].filter((p) => p.origin_conversation === conversation && p.status !== "rejected").length;
  }

  private get(id: string): Pulse {
    const p = this.rows.get(id);
    if (!p) throw new HttpError(404, `no pulse '${id}'`);
    return p;
  }

  list(status?: string): PulseRow[] {
    return [...this.rows.values()]
      .filter((p) => (status ? p.status === status : p.status !== "rejected"))
      .map((p) => ({
        ...p,
        open_alerts: this.events.some((e) => e.pulse_id === p.id && e.kind === "alert") ? 1 : 0,
        unread: this.unread(p.id),
        subscribers: this.subs.filter((s) => s.pulse_id === p.id).map((s) => ({ ...s })),
        proposal_item_id: p.status === "proposed" || p.pending_sha256 ? `mock-proposal-${p.id}` : null,
        chat: null,
      }));
  }

  detail(id: string): PulseDetail {
    const p = this.get(id);
    const row = this.list(p.status === "rejected" ? "rejected" : undefined).find((r) => r.id === id) ?? { ...p };
    return {
      ...row,
      recipe_info: {
        slug: p.recipe,
        name: p.name,
        path: `Pawn/Recipes/${p.recipe}.md`,
        start_url: `https://${p.recipe}.example/`,
        origins: [`${p.recipe}.example`],
        read_only: true,
        id_field: "id",
        steps: "Open the list and read each entry's id, title and price.",
        sha256: p.pending_sha256 ?? p.sha256,
        approved: !p.pending_sha256,
        fields: ["id", "title", "price", "url"],
      },
      sample: this.samples.get(id) ?? [],
      events: this.eventsFor(id).slice(0, 60),
    };
  }

  action(id: string, action: "pause" | "resume" | "run" | "approve" | "reject"): Pulse {
    const p = this.get(id);
    if (action === "pause") {
      p.status = "paused";
      p.paused_reason = "paused by you";
      this.log(p, "paused", "user", "paused it");
    } else if (action === "resume") {
      if (p.pending_sha256) throw new HttpError(409, `pulse ${p.id} has a changed recipe waiting for approval`);
      p.status = "active";
      p.paused_reason = null;
      this.log(p, "resumed", "user", "resumed it");
    } else if (action === "approve") {
      p.pending_sha256 = null;
      p.status = "active";
      p.paused_reason = null;
      this.log(p, "approved", "user", `approved the pulse; it runs now, then ${p.schedule}`);
    } else if (action === "reject") {
      if (p.pending_sha256 && p.status !== "proposed") {
        p.pending_sha256 = null;
        p.paused_reason = "the changed recipe was rejected";
      } else p.status = "rejected";
      this.log(p, "rejected", "user", "rejected it");
    } else if (action === "run") {
      if (p.status !== "active") throw new HttpError(409, `pulse ${p.id} is ${p.status}; only active pulses run`);
      p.run_requested = true;
      setTimeout(() => {
        p.run_requested = false;
        p.last_run_at = new Date().toISOString();
        const ev = this.log(p, "run", "system", "nothing to alert (0 new, 1 changed)", 0, null, { requested: { actor: "user" } });
        this.post(p, ev);
      }, 1500);
    }
    return { ...p };
  }

  remove(id: string): void {
    const p = this.get(id);
    this.rows.delete(id);
    this.log(p, "deleted", "user", "deleted it (the recipe note stays)");
  }

  /** Agent-side change (the mock chat's "pulse" replies use it). */
  edit(id: string, patch: Partial<Pick<Pulse, "schedule" | "condition_kind" | "condition" | "interrupt">>): PulseEvent {
    const p = this.get(id);
    const before = { schedule: p.schedule, condition_kind: p.condition_kind, condition: p.condition, interrupt: p.interrupt };
    Object.assign(p, patch);
    const after = { schedule: p.schedule, condition_kind: p.condition_kind, condition: p.condition, interrupt: p.interrupt };
    const parts: string[] = [];
    if (before.schedule !== after.schedule) parts.push(`schedule ${before.schedule} → ${after.schedule}`);
    if (before.condition !== after.condition) parts.push(`alert on ${before.condition_kind} (${before.condition}) → ${after.condition_kind} (${after.condition})`);
    if (before.interrupt !== after.interrupt) parts.push(after.interrupt ? "now interrupts you" : "no longer interrupts you");
    return this.log(p, "edited", "agent", parts.join("; "), 0, null, { before, after });
  }

  undo(eventId: string): Pulse {
    const ev = this.events.find((e) => e.id === eventId);
    if (!ev || ev.kind !== "edited") throw new HttpError(409, "only changes can be undone");
    if (ev.data.undone) throw new HttpError(409, "that change was already undone");
    const p = this.get(ev.pulse_id);
    Object.assign(p, ev.data.before as Partial<Pulse>);
    ev.data = { ...ev.data, undone: true };
    this.log(p, "undone", "user", `undid: ${ev.text}`);
    return { ...p };
  }

  event(eventId: string): PulseEvent {
    const ev = this.events.find((e) => e.id === eventId);
    if (!ev) throw new HttpError(404, `no pulse event '${eventId}'`);
    return { ...ev };
  }

  first(): Pulse | undefined {
    return [...this.rows.values()][0];
  }

  pulse(id: string): Pulse {
    return { ...this.get(id) };
  }

  setChat(id: string, conversation: string): Pulse {
    const p = this.get(id);
    if (!p.origin_conversation) p.origin_conversation = conversation;
    return { ...p };
  }
}

const HN_STORIES: Record<string, unknown>[] = [
  ["Prelude 9B open European model", "https://openeurollm.eu/blog/prelude-announcement", 589, 212],
  ["NixOS 26.11", "https://nixos.org/blog/announcements/2026/nixos-2611/", 216, 98],
  ["How Far Behind Are Open-Weight Models?", "https://sebastianraschka.com/blog/2026/how-far-behind-are-open-weight-models.html", 393, 175],
  ["Rex is now available to everyone", "https://www.superlogical.com/updates/rex-available-to-everyone", 458, 160],
  ["Laravel for COBOL", "https://github.com/pihedy/laravel-cobol", 327, 141],
  ["Cloudflare will be fully post-quantum in 2027", "https://blog.cloudflare.com/project-quantum-leap/", 683, 301],
  ["MiniMax-M4, an open-weight, natively multimodal MoE model", "https://github.com/MiniMax-AI/MiniMax-M4", 348, 120],
  ["I wish we'd stop talking about how we're going to cure cancer", "https://www.science.org/content/blog-post/stop-it-just-stop-it", 1205, 640],
  ["Bayer's 'Feed a Bee' campaign was used to fight bee protections", "https://www.grilled.media/feed-a-bee/", 465, 188],
  ["Adobe Acrobat Pro 2020 perpetual license no longer supported", "https://community.adobe.com/questions-9/adobe-acrobat-pro-2020", 256, 230],
  ["Show HN: misa77 – Up to 3x faster decompression than zstd", "https://github.com/welcome-to-the-sunny-side/misa77/tree/main", 241, 67],
].map(([title, url, score, comments], i) => ({
  id: url,
  title,
  url,
  score,
  comments,
  discussion: `https://news.ycombinator.com/item?id=${46100000 + i * 37}`,
}));
