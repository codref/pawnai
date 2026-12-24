import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createDraftEngine, type DraftIo } from "./draftEngine";
import { entryId, mergeEntries, type Journal, type JournalEntry } from "./draftJournal";
import { splitHead } from "./noteText";

const K = "Pawn/Scratch/a.md";

class Fail extends Error {
  constructor(public status: number) {
    super(`status ${status}`);
  }
}

/** A server that stamps `updated: N` like note_meta.py does. */
function fakeServer() {
  const files = new Map<string, { content: string; etag: string }>();
  let n = 0;
  const srv = {
    files,
    writes: [] as string[],
    offline: false,
    /** Resolve to let a pending write finish. */
    gate: null as Promise<void> | null,
    dropReply: false,
    put(key: string, content: string) {
      files.set(key, { content, etag: `e${++n}` });
    },
    io: {
      async write(key, content, etag) {
        if (srv.gate) await srv.gate;
        if (srv.offline) throw new TypeError("network");
        const cur = files.get(key);
        if ((cur?.etag ?? "") !== etag) throw new Fail(409);
        srv.writes.push(content);
        if (key.endsWith(".enc")) {
          srv.put(key, content);
          return { etag: files.get(key)!.etag, front: "", head: "" };
        }
        const { front: head, body } = splitHead(content);
        const front = `---\nid: x\nupdated: ${n + 1}\n---\n\n`;
        srv.put(key, front + body);
        if (srv.dropReply) {
          srv.dropReply = false;
          throw new TypeError("network");
        }
        return { etag: files.get(key)!.etag, front, head };
      },
      async read(key) {
        if (srv.offline) throw new TypeError("network");
        return files.get(key) ?? null;
      },
      encrypt: async (t) => `ENC(${[...t].reverse().join("")})`,
      decrypt: async (t) => [...t.slice(4, -1)].reverse().join(""),
    } as DraftIo,
  };
  return srv;
}

function memoryJournal() {
  const map = new Map<string, JournalEntry>();
  const j: Journal & { map: typeof map } = {
    map,
    put: async (e) => void map.set(entryId(e), structuredClone(e)),
    putSync: (e) => void map.set(entryId(e), structuredClone(e)),
    remove: async (e) => void map.delete(entryId(e)),
    all: async () => mergeEntries([[...map.values()]]),
  };
  return j;
}

function make(srv = fakeServer(), journal = memoryJournal(), owner = "tab1") {
  const engine = createDraftEngine({
    io: srv.io,
    journal,
    owner,
    statusOf: (e) => (e instanceof Fail ? e.status : 0),
  });
  return { srv, journal, engine };
}

const settle = () => vi.advanceTimersByTimeAsync(0);
const bodyOf = (srv: ReturnType<typeof fakeServer>, key = K) => splitHead(srv.files.get(key)!.content).body;

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

function opened() {
  const t = make();
  t.srv.put(K, "hello");
  const f = t.srv.files.get(K)!;
  const s = t.engine.open(K, f.content, f.etag);
  return { ...t, s };
}

describe("autosave", () => {
  it("journals at once, saves after a pause, then clears the journal", async () => {
    const { engine, srv, journal, s } = opened();
    engine.edit(K, { body: "hello w" });
    engine.edit(K, { body: "hello world" });
    await settle();
    expect([...journal.map.values()][0].content).toBe("hello world");
    expect(srv.writes).toHaveLength(0);
    await vi.advanceTimersByTimeAsync(1600);
    expect(srv.writes).toHaveLength(1);
    expect(bodyOf(srv)).toBe("hello world");
    expect(s.status).toBe("synced");
    expect(s.front).toContain("id: x");
    expect(journal.map.size).toBe(0);
  });

  it("saves during continuous typing", async () => {
    const { engine, srv } = opened();
    for (let i = 0; i < 24; i++) {
      engine.edit(K, { body: `text ${i}` });
      await vi.advanceTimersByTimeAsync(500);
    }
    expect(srv.writes.length).toBeGreaterThanOrEqual(1);
  });

  it("keeps words typed while a slow save is in flight", async () => {
    const { engine, srv, journal, s } = opened();
    let release!: () => void;
    srv.gate = new Promise((r) => (release = r));
    engine.edit(K, { body: "first" });
    await vi.advanceTimersByTimeAsync(1600);
    engine.edit(K, { body: "first second" });
    release();
    srv.gate = null;
    await settle();
    expect(s.body).toBe("first second");
    expect(engine.isDirty(s)).toBe(true);
    expect([...journal.map.values()][0].content).toContain("first second");
    await vi.advanceTimersByTimeAsync(2000);
    expect(bodyOf(srv)).toBe("first second");
    expect(engine.isDirty(s)).toBe(false);
  });

  it("finishes saving after the tab closed mid-save", async () => {
    const { engine, srv, journal } = opened();
    let release!: () => void;
    srv.gate = new Promise((r) => (release = r));
    engine.edit(K, { body: "one" });
    await vi.advanceTimersByTimeAsync(1600);
    engine.edit(K, { body: "one two" });
    const closing = engine.close(K);
    release();
    srv.gate = null;
    await closing;
    expect(bodyOf(srv)).toBe("one two");
    await settle();
    expect(engine.sessions[K]).toBeUndefined();
    expect(journal.map.size).toBe(0);
  });

  it("retries with backoff and reports local-only meanwhile", async () => {
    const { engine, srv, s } = opened();
    srv.offline = true;
    engine.edit(K, { body: "offline text" });
    await vi.advanceTimersByTimeAsync(5000);
    expect(s.status).toBe("local");
    srv.offline = false;
    await vi.advanceTimersByTimeAsync(20_000);
    expect(s.status).toBe("synced");
    expect(bodyOf(srv)).toBe("offline text");
  });

  it("a moved tab does not end the session", async () => {
    const { engine, s } = opened();
    engine.open(K, "hello", s.etag);
    await engine.close(K);
    expect(engine.sessions[K]).toBeDefined();
  });

  it("creates a new note on the first keystroke only", async () => {
    const { engine, srv } = make();
    engine.create(K);
    await vi.advanceTimersByTimeAsync(5000);
    expect(srv.files.size).toBe(0);
    engine.edit(K, { body: "x" });
    await vi.advanceTimersByTimeAsync(1600);
    expect(bodyOf(srv)).toBe("x");
  });

  it("reverts the text but keeps the note's identity", async () => {
    const { engine, s } = opened();
    engine.edit(K, { body: "changed" });
    await vi.advanceTimersByTimeAsync(1600);
    engine.revert(K);
    expect(s.body).toBe("hello");
    expect(s.front).toContain("id: x");
  });

  it("moves frontmatter typed in the body to the properties", async () => {
    const { engine, s } = opened();
    engine.edit(K, { body: "---\na: 1\n---\n\ntext" });
    await vi.advanceTimersByTimeAsync(1600);
    expect(s.body).toBe("text");
    expect(s.front).toContain("id: x");
  });
});

describe("recovery", () => {
  it("sends text a dead tab left, and ignores a live one", async () => {
    const { engine, srv, journal } = opened();
    srv.offline = true;
    engine.edit(K, { body: "do not lose me" });
    await settle();

    const live = make(srv, journal, "tab2");
    expect((await live.engine.recover(() => true)).notes).toEqual([]);

    srv.offline = false;
    const next = make(srv, journal, "tab3");
    expect((await next.engine.recover(() => false)).notes).toEqual([K]);
    await vi.advanceTimersByTimeAsync(100);
    expect(bodyOf(srv)).toBe("do not lose me");
    expect(journal.map.size).toBe(0);
  });

  it("recognises its own save when only the reply was lost", async () => {
    const { engine, srv, s } = opened();
    srv.dropReply = true;
    engine.edit(K, { body: "arrived" });
    await vi.advanceTimersByTimeAsync(10_000);
    expect(s.status).toBe("synced");
    expect(srv.writes).toHaveLength(1);
  });

  it("sends an encrypted draft without the passphrase", async () => {
    const key = "Pawn/Scratch/s.md.enc";
    const { engine, srv, journal } = make();
    engine.create(key, true);
    srv.offline = true;
    engine.edit(key, { body: "secret" });
    await vi.advanceTimersByTimeAsync(10);
    expect(JSON.stringify([...journal.map.values()])).not.toContain("secret");
    srv.offline = false;
    srv.io.encrypt = srv.io.decrypt = async () => {
      throw new Error("locked");
    };
    await make(srv, journal, "tab2").engine.recover(() => false);
    expect(srv.files.get(key)!.content).toBe("ENC(terces)");
    expect(journal.map.size).toBe(0);
  });
});

describe("changes made elsewhere", () => {
  it("adopts them when nothing is unsent", async () => {
    const { engine, srv, s } = opened();
    srv.put(K, "theirs");
    await engine.remoteChanged(K);
    expect(s.body).toBe("theirs");
    expect(s.status).toBe("synced");
  });

  it("merges a properties-only change silently", async () => {
    const { engine, srv, s } = opened();
    engine.edit(K, { body: "hello mine" });
    srv.put(K, "---\ntags:\n- a\n---\n\nhello\n");
    await vi.advanceTimersByTimeAsync(5000);
    expect(s.status).toBe("synced");
    expect(bodyOf(srv)).toBe("hello mine");
    expect(srv.writes[srv.writes.length - 1]).toContain("tags:");
  });

  async function conflicted() {
    const t = opened();
    t.engine.edit(K, { body: "mine" });
    t.srv.put(K, "theirs");
    await vi.advanceTimersByTimeAsync(5000);
    expect(t.s.status).toBe("conflict");
    expect(bodyOf(t.srv)).toBe("theirs");
    expect([...t.journal.map.values()][0].content).toContain("mine");
    return t;
  }

  it("asks on a real conflict: keep mine", async () => {
    const { engine, srv, s } = await conflicted();
    await engine.keepMine(K);
    expect(bodyOf(srv)).toBe("mine");
    expect(s.status).toBe("synced");
  });

  it("take theirs keeps my text restorable", async () => {
    const { engine, srv, s, journal } = await conflicted();
    await engine.takeTheirs(K);
    await settle();
    expect(s.body).toBe("theirs");
    expect([...journal.map.values()].some((e) => e.discarded && e.content.includes("mine"))).toBe(true);
    await engine.restoreDiscarded(K);
    await vi.advanceTimersByTimeAsync(2000);
    expect(bodyOf(srv)).toBe("mine");
    expect(journal.map.size).toBe(0);
  });

  it("save a copy keeps both", async () => {
    const { engine, srv, s } = await conflicted();
    const copy = await engine.saveCopy(K);
    expect(copy).toMatch(/a \(my copy .*\)\.md$/);
    expect(bodyOf(srv, copy)).toBe("mine");
    expect(bodyOf(srv)).toBe("theirs");
    expect(s.body).toBe("theirs");
  });

  it("a deleted file is a conflict, and keeping mine recreates it", async () => {
    const { engine, srv, s } = opened();
    engine.edit(K, { body: "mine" });
    srv.files.delete(K);
    await vi.advanceTimersByTimeAsync(3000);
    expect(s.status).toBe("conflict");
    expect(s.remote).toBeNull();
    await engine.keepMine(K);
    expect(bodyOf(srv)).toBe("mine");
  });
});
