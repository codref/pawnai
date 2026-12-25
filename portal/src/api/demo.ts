// The browser demo on the website: the real portal, played back from a
// recording of the demo server (demo/browser/record.py). Reads come from the
// tape, simple edits change it in memory, and anything that needs a model or a
// server says so. Built with VITE_PAWN_SEED=demo; never part of the live build.

import type { LibraryItem, Message, PlayerControl, PlayerEdit, PlayerReport } from "./types";
import { MockPlayer } from "./mockPlayer";

type Json = Record<string, unknown>;
interface Taped {
  body?: unknown;
  /** Text or media kept as its own file next to the tape. */
  file?: string;
  type?: string;
}
interface Tape {
  at: string;
  responses: Record<string, Taped>;
}

const NEEDS_SERVER = "This is a recorded demo. That step needs a running Pawn server.";
const DATA = `${import.meta.env.BASE_URL}data/`;
const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

/** One spelling per URL, whatever order its parameters come in. */
export function tapeKey(url: string): string {
  const u = new URL(url, "http://demo");
  u.searchParams.sort();
  const query = u.searchParams.toString();
  return decodeURIComponent(u.pathname) + (query ? `?${query}` : "");
}

const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

/** A stream that opens and stays quiet, like a server with no news. */
const quiet = () => new Response(new ReadableStream({ start() {} }), { headers: { "Content-Type": "text/event-stream" } });

const isObject = (v: unknown): v is Json => !!v && typeof v === "object" && !Array.isArray(v);
const idOf = (v: Json) => v.id ?? v.session_id ?? v.device_id ?? v.name;

export class DemoServer {
  private player: MockPlayer;
  private counter = 0;

  constructor(
    private tape: Tape,
    private file: (name: string) => Promise<Response>,
    private pace = 1,
  ) {
    this.player = new MockPlayer((id) => this.library().find((i) => i.id === id)!);
  }

  private get<T>(key: string): T | undefined {
    return this.tape.responses[key]?.body as T | undefined;
  }

  private library(): LibraryItem[] {
    return this.get<{ items: LibraryItem[] }>("/v1/portal/library?limit=200&status=all")?.items ?? [];
  }

  /** Every recorded object with this id, in whatever answer it appears. */
  private copies(id: string): Json[] {
    const found: Json[] = [];
    const walk = (v: unknown): void => {
      if (Array.isArray(v)) v.forEach(walk);
      else if (isObject(v)) {
        if (idOf(v) === id) found.push(v);
        Object.values(v).forEach(walk);
      }
    };
    for (const r of Object.values(this.tape.responses)) walk(r.body);
    return found;
  }

  private remove(id: string, where = ""): void {
    const walk = (v: unknown): void => {
      if (Array.isArray(v)) {
        for (let i = v.length - 1; i >= 0; i--) if (isObject(v[i]) && idOf(v[i] as Json) === id) v.splice(i, 1);
        v.forEach(walk);
      } else if (isObject(v)) Object.values(v).forEach(walk);
    };
    for (const [key, r] of Object.entries(this.tape.responses)) if (key.startsWith(where)) walk(r.body);
  }

  async handle(method: string, url: string, body: unknown, signal?: AbortSignal | null): Promise<Response> {
    const key = tapeKey(url);
    const path = key.split("?")[0];
    const query = new URL(url, "http://demo").searchParams;
    if (path === "/health") return reply({ status: "ok" });
    if (path.startsWith("/v1/portal/player")) return this.play(path, body as Json, signal);
    if (/\/(stream|events)$/.test(path) && method === "GET" && !path.includes("planner")) return quiet();
    if (method === "GET") return this.read(key, path, query);
    return this.write(method, path, query, (body ?? {}) as Json);
  }

  private async read(key: string, path: string, query: URLSearchParams): Promise<Response> {
    if (path === "/v1/portal/search") return reply(this.search(query.get("q") ?? ""));
    if (path === "/v1/portal/library") return reply(this.shelf(query));
    if (path === "/v1/portal/chats") return reply(this.chats(query));
    const hit = this.tape.responses[key] ?? this.tape.responses[path];
    if (!hit) {
      console.info("[demo] not recorded:", key);
      return reply({ detail: NEEDS_SERVER }, 404);
    }
    return hit.file ? this.file(hit.file) : reply(hit.body);
  }

  private chats(query: URLSearchParams): unknown {
    const all = this.get<{ chats: Json[] }>("/v1/portal/chats")?.chats ?? [];
    const q = (query.get("q") ?? "").toLowerCase();
    const tag = query.get("tag");
    return {
      chats: all.filter(
        (c) =>
          String(c.title).toLowerCase().includes(q) &&
          (!tag || (c.tags as string[]).some((t) => t === tag || t.startsWith(`${tag}/`))) &&
          !!c.archived === (query.get("archived") === "true"),
      ),
    };
  }

  private shelf(query: URLSearchParams): unknown {
    const recorded = this.get<{ items: Json[] }>(`/v1/portal/library?shelf=${query.get("shelf") ?? "all"}`);
    const ids = new Set((recorded?.items ?? this.library() as unknown as Json[]).map((i) => i.id));
    const words = (query.get("q") ?? "").toLowerCase().split(/\s+/).filter(Boolean);
    const items = this.library().filter(
      (i) =>
        ids.has(i.id) &&
        (!query.get("collection") || i.collection === query.get("collection")) &&
        (!query.get("tag") || i.tags.includes(query.get("tag")!)) &&
        (!query.get("kind") || i.kind === query.get("kind")) &&
        words.every((w) => `${i.title} ${i.author} ${i.site} ${i.summary} ${i.tags.join(" ")}`.toLowerCase().includes(w)),
    );
    return { items, total: items.length };
  }

  private search(q: string): unknown {
    const recorded = this.get<Json>(`/v1/portal/search?q=${q.toLowerCase()}`);
    if (recorded) return recorded;
    const needle = q.toLowerCase().trim();
    const has = (v: unknown) => !!needle && String(v ?? "").toLowerCase().includes(needle);
    const files = this.get<{ files: Json[] }>("/v1/portal/files?recursive=true")?.files ?? [];
    return {
      query: q, tags: [], messages: [], clips: [], annotations: [],
      chats: (this.get<{ chats: Json[] }>("/v1/portal/chats")?.chats ?? []).filter((c) => has(c.title)),
      sessions: (this.get<{ data: Json[] }>("/v1/sessions")?.data ?? [])
        .filter((s) => has(s.title) || has(s.summary))
        .map((s) => ({ session_id: s.session_id, title: s.title, snippet: s.summary ?? "", created_at: s.created_at })),
      files: files.filter((f) => has(f.path)).map((f) => ({ ...f, key: f.path, snippet: "" })),
    };
  }

  private async play(path: string, body: Json, signal?: AbortSignal | null): Promise<Response> {
    try {
      if (path.endsWith("/queue")) return reply(await this.player.edit(body as unknown as PlayerEdit));
      if (path.endsWith("/control")) return reply(await this.player.control(body as unknown as PlayerControl));
      if (path.endsWith("/claim")) return reply(await this.player.claim(String(body.client_id), String(body.name), body.play !== false));
      if (path.endsWith("/report")) return reply(await this.player.report(body as unknown as PlayerReport));
    } catch (e) {
      return reply({ detail: (e as Error).message }, 409);
    }
    if (!path.endsWith("/stream")) return reply(await this.player.state());
    const enc = new TextEncoder();
    const abort = signal ?? new AbortController().signal;
    return new Response(
      new ReadableStream({
        start: (out) => {
          void this.player
            .stream((s) => out.enqueue(enc.encode(`event: state\ndata: ${JSON.stringify(s)}\n\n`)), abort)
            .then(() => out.close(), () => undefined);
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
  }

  private write(method: string, path: string, query: URLSearchParams, body: Json): Response {
    const parts = path.split("/").slice(1);
    const say = path.match(/^\/v1\/portal\/chats\/([^/]+)\/messages$/);
    if (say) return this.answer(say[1], String(body.message ?? ""));
    if (path === "/v1/portal/chats") return reply(this.newChat(body), 201);
    if (path === "/v1/portal/workspace") return reply({ name: "default", layout: body.layout ?? null, updated_at: this.now() });
    if (path === "/v1/portal/files/content" && method === "PUT") return this.save(body);
    if (/^\/v1\/web\/|\/layout$|\/seen$|\/styles\//.test(path) && method !== "DELETE") return reply({ ok: true, ...body });

    const triage = path.match(/^\/v1\/items\/([^/]+)\/action$/);
    if (triage) return this.triage([triage[1]], String(body.action));
    if (path === "/v1/items/bulk") return this.triage(body.ids as string[], String(body.action));

    const mark = path.match(/^\/v1\/portal\/pulses\/([^/]+)\/entries\/mark$/);
    if (mark) return this.markEntries(mark[1], String(body.action), body.keys as string[] | null);

    const recorded = this.tape.responses[`${method} ${path}`];
    if (recorded) return reply(recorded.body);

    const id = parts[parts.length - 1];
    if (method === "PATCH" || (method === "PUT" && !path.includes("settings"))) {
      const found = this.copies(id);
      if (found.length) {
        for (const o of found) Object.assign(o, clone(body));
        return reply(found.reduce((a, b) => (Object.keys(b).length > Object.keys(a).length ? b : a)));
      }
    }
    if (method === "DELETE") {
      const target = query.get("key") ?? id;
      if (this.copies(target).length) {
        this.remove(target);
        return reply({ deleted: target });
      }
    }
    return reply({ detail: NEEDS_SERVER }, 409);
  }

  private now(): string {
    return new Date().toISOString();
  }

  private newChat(body: Json): Json {
    const id = `demo${++this.counter}`;
    const chat = {
      id, conversation_key: `chat:${id}`, title: "", folder_id: null, position: 0, tags: [], pinned: false,
      archived: false, parent_chat_id: null, fork_from_message_id: null, origin: null, title_auto: true,
      tags_auto: true, last_message_at: this.now(), created_at: this.now(), updated_at: this.now(), ...body,
    };
    this.get<{ chats: Json[] }>("/v1/portal/chats")?.chats.unshift(chat);
    this.tape.responses[`/v1/portal/chats/${id}`] = { body: { ...chat, messages: [] } };
    this.tape.responses[`/v1/portal/chats/${id}/resources`] = { body: { resources: [] } };
    return chat;
  }

  private save(body: Json): Response {
    const key = String(body.key);
    const at = tapeKey(`/v1/portal/files/content?key=${encodeURIComponent(key)}`);
    const etag = `demo-${++this.counter}`;
    const old = this.get<Json>(at) ?? {};
    const next = { ...old, key, path: key, content: body.content, etag, modified: this.now() };
    this.tape.responses[at] = { body: next };
    return reply(next);
  }

  private triage(ids: string[], action: string): Response {
    const board = this.get<Json>("/v1/portal/inbox/board");
    const counts = this.get<Json>("/v1/portal/inbox/counts");
    const items = ids.map((id) => {
      const item = clone(this.copies(id)[0] ?? { id }) as Json;
      item.status = { check: "planned", snooze: "snoozed", reopen: "new", ignore: "ignored" }[action] ?? action;
      for (const list of ["/v1/items", "/v1/portal/inbox/board"]) this.remove(id, list);
      if (action === "check" && Array.isArray(board?.checks)) (board.checks as Json[]).push(item);
      return item;
    });
    if (counts) counts.items = Math.max(0, Number(counts.items) - ids.length);
    return reply({ item: items[0], items, results: items, count: items.length, ok: true });
  }

  private markEntries(id: string, action: string, keys: string[] | null): Response {
    let changed = 0;
    for (const [key, r] of Object.entries(this.tape.responses)) {
      if (!key.startsWith(`/v1/portal/pulses/${id}/entries`)) continue;
      for (const e of ((r.body as Json).entries ?? []) as Json[]) {
        if (keys && !keys.includes(String(e.key))) continue;
        if (action === "read") e.read_at = this.now();
        else if (action === "unread") e.read_at = null;
        else e.saved = action === "save";
        changed++;
      }
    }
    return reply({ changed, unread: 0 });
  }

  /** A question asked during the recording gets its recorded answer. */
  private recall(question: string): Message | undefined {
    const plain = (s: string) => s.toLowerCase().replace(/[^a-z0-9 ]/g, "").trim();
    for (const [key, r] of Object.entries(this.tape.responses)) {
      if (!/^\/v1\/portal\/chats\/[^/?]+$/.test(key)) continue;
      const list = ((r.body as Json).messages ?? []) as Message[];
      const at = list.findIndex((m) => m.role === "user" && plain(m.content) === plain(question));
      if (at >= 0 && list[at + 1]?.role === "assistant") return list[at + 1];
    }
    return undefined;
  }

  private answer(chatId: string, question: string): Response {
    const chat = this.get<Json>(`/v1/portal/chats/${chatId}`);
    if (!chat) return reply({ detail: NEEDS_SERVER }, 404);
    const known = this.recall(question);
    const asked = Object.entries(this.tape.responses)
      .filter(([k]) => /^\/v1\/portal\/chats\/[^/?]+$/.test(k) && !k.endsWith(chatId))
      .map(([, r]) => (((r.body as Json).messages ?? []) as Message[])[0])
      // Only what a person typed: no commands, and no log lines of a board.
      .filter((m) => m?.role === "user" && !/^[/*]/.test(m.content) && m.content.length < 160)
      .map((m) => m!.content)
      .slice(0, 4);
    const text =
      known?.content ??
      "This page is a recording, so there is no model here to think about that. " +
        "On your own server Pawn would answer from your meetings and notes.\n\n" +
        `These questions were really asked, and play back their real answers:\n\n${asked.map((q) => `- ${q}`).join("\n")}`;
    const list = chat.messages as Message[];
    const message = (role: string, content: string, extra: Json = {}) => {
      const m = {
        id: `demo-m${++this.counter}`, chat_id: chatId, seq: list.length, role, content, context: {}, run_id: null,
        model: null, created_at: this.now(), ...extra,
      } as unknown as Message;
      list.push(m);
      return { id: m.id, seq: m.seq, role };
    };
    if (!chat.title) {
      const title = question.split("\n")[0].slice(0, 60);
      for (const copy of this.copies(chatId)) copy.title = title;
    }
    const steps = known ? ["Thinking…", "Reading your notes", "Writing the answer"] : ["Thinking…"];
    const enc = new TextEncoder();
    return new Response(
      new ReadableStream({
        start: async (out) => {
          const send = (event: string, data: unknown) => out.enqueue(enc.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`));
          try {
            send("message", message("user", question));
            for (const step of steps) {
              send("progress", { text: step, kind: "step" });
              await wait(600 * this.pace);
            }
            send("answer", { content: text });
            send("message", message("assistant", text, { context: known?.context ?? {}, model: known?.model ?? null }));
            send("chat", { id: chatId, title: chat.title, tags: chat.tags });
            send("done", { conversation: chat.conversation_key });
            out.close();
          } catch {
            // The reader pressed Stop.
          }
        },
      }),
      { headers: { "Content-Type": "text/event-stream" } },
    );
  }
}

/** The recorded morning is the same morning everywhere: at 08:50 in Rome it is
 * still yesterday in Los Angeles, so recorded times move to the reader's zone. */
export function toLocalMorning(tape: Tape): Tape {
  const [, wall] = tape.at.match(/^(.{19})/) ?? [];
  const shift = Date.parse(wall) - Date.parse(tape.at);
  if (!shift) return tape;
  const move = (v: unknown, zoned: boolean): unknown => {
    if (Array.isArray(v)) return v.map((x) => move(x, zoned));
    if (isObject(v)) return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, move(x, zoned)]));
    const m = typeof v === "string" && v.match(/^(\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d+)?)?)(Z|[+-]\d\d:\d\d)?$/);
    if (!m || (zoned && !m[2])) return v;
    const iso = new Date(Date.parse(m[1] + (m[2] ?? "Z")) + shift).toISOString();
    return m[2] ? iso : iso.slice(0, -1);
  };
  const responses = Object.fromEntries(
    // Without a zone the server means UTC, but the portal reads a session's own times as local.
    Object.entries(tape.responses).map(([key, r]) => [key, { ...r, body: move(r.body, key.startsWith("/v1/sessions")) }]),
  );
  return { at: move(tape.at, true) as string, responses };
}

/** Today stays the day of the recording, so "in 20 minutes" stays true. */
function holdClock(at: string): void {
  const Real = Date;
  const shift = Real.parse(at) - Real.now();
  globalThis.Date = class extends Real {
    constructor(...args: unknown[]) {
      if (args.length) super(...(args as [number]));
      else super(Real.now() + shift);
    }
    static now(): number {
      return Real.now() + shift;
    }
  } as DateConstructor;
}

export async function installDemo(): Promise<void> {
  const network = window.fetch.bind(window);
  const tape = toLocalMorning((await (await network(`${DATA}tape.json`)).json()) as Tape);
  holdClock(tape.at);
  const server = new DemoServer(tape, (name) => network(DATA + name));
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const path = new URL(url, location.href);
    if (path.origin === location.origin && /^\/(v1\/|health$)/.test(path.pathname)) {
      const raw = init?.body;
      const body = typeof raw === "string" ? JSON.parse(raw) : raw;
      return server.handle(init?.method ?? "GET", path.pathname + path.search, body, init?.signal);
    }
    return network(input, init);
  };
}
