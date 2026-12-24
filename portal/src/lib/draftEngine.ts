// Autosave for notes. One session per open or unsent note:
//
//   edit → local journal at once → server after a pause → journal entry removed
//
// Sessions live outside the editor component, so closing a tab, losing the
// network or a slow save never drops text. See docs/PORTAL.md#notes.
import { reactive } from "vue";
import type { Journal, JournalEntry } from "./draftJournal";
import { fileStamp, frontForCopy, labelledKey, splitNote } from "./noteText";

export type DraftStatus = "synced" | "syncing" | "local" | "conflict";

export interface NoteVersion {
  front: string;
  body: string;
  etag: string;
}

export interface DraftSession {
  key: string;
  encrypted: boolean;
  front: string;
  body: string;
  /** What the server last confirmed. */
  baseFront: string;
  baseBody: string;
  etag: string;
  /** The text when editing started (Revert). */
  startFront: string;
  startBody: string;
  rev: number;
  savedRev: number;
  status: DraftStatus;
  error: string;
  /** The local journal refused the last write (full or blocked storage). */
  journalFailed: boolean;
  /** Editors showing this note (a moved tab mounts the new one first). */
  viewers: number;
  /** The user edited the properties, so Revert restores them too. */
  frontTouched: boolean;
  /** Conflict: the server's version, or null when the file is gone. */
  remote: NoteVersion | null;
  /** Replaced by the server's version; can still be restored. */
  discarded: { front: string; body: string } | null;
}

export interface SaveResult {
  etag: string;
  /** Frontmatter as stored, and the prefix of the sent text it replaced. */
  front?: string;
  head?: string;
}

export interface DraftIo {
  /** *content* is what goes to the server: text, or an envelope. */
  write(key: string, content: string, etag: string, opts?: { keepalive?: boolean }): Promise<SaveResult>;
  /** Null when the file no longer exists. */
  read(key: string): Promise<{ content: string; etag: string } | null>;
  encrypt(text: string): Promise<string>;
  decrypt(envelope: string): Promise<string>;
}

export interface EngineOptions {
  io: DraftIo;
  journal: Journal;
  owner: string;
  onSaved?: (key: string, etag: string, created: boolean) => void;
  /** HTTP status of a failed request, or 0 for a network error. */
  statusOf: (e: unknown) => number;
  idleMs?: number;
  maxWaitMs?: number;
  retryMs?: number;
}

/** What only the engine needs, kept off the reactive session. */
interface Work {
  timer?: ReturnType<typeof setTimeout>;
  dirtySince: number;
  failures: number;
  saving: Promise<void> | null;
  /** Someone else may have written the file while we were saving. */
  recheck: boolean;
  merges: number;
  journal: Promise<void>;
  journalQueued: boolean;
}

const RETRY_MAX = 60_000;
const same = (a: string, b: string): boolean => a.trim() === b.trim();

export function createDraftEngine(opts: EngineOptions) {
  const { io, journal, owner, statusOf } = opts;
  const idleMs = opts.idleMs ?? 1500;
  const maxWaitMs = opts.maxWaitMs ?? 10_000;
  const retryMs = opts.retryMs ?? 2000;
  const sessions = reactive<Record<string, DraftSession>>({});
  const works = new Map<string, Work>();

  const isDirty = (s: DraftSession): boolean => s.rev !== s.savedRev;

  function work(key: string): Work {
    let w = works.get(key);
    if (!w) {
      w = {
        dirtySince: 0,
        failures: 0,
        saving: null,
        recheck: false,
        merges: 0,
        journal: Promise.resolve(),
        journalQueued: false,
      };
      works.set(key, w);
    }
    return w;
  }

  function start(key: string, v: NoteVersion, encrypted: boolean): DraftSession {
    sessions[key] = {
      key,
      encrypted,
      ...v,
      baseFront: v.front,
      baseBody: v.body,
      startFront: v.front,
      startBody: v.body,
      rev: 0,
      savedRev: 0,
      status: "synced",
      error: "",
      journalFailed: false,
      viewers: 0,
      frontTouched: false,
      remote: null,
      discarded: null,
    };
    return sessions[key];
  }

  // ── local journal ───────────────────────────────────────────────────────

  function entry(s: DraftSession, content: string): JournalEntry {
    return {
      owner,
      key: s.key,
      content,
      baseBody: s.encrypted ? "" : s.baseBody,
      baseFront: s.encrypted ? "" : s.baseFront,
      etag: s.etag,
      encrypted: s.encrypted,
      at: Date.now(),
    };
  }

  /** Bring the journal in line with the session; bursts collapse to the latest text. */
  function syncJournal({ key }: { key: string }): Promise<void> {
    const w = work(key);
    if (w.journalQueued) return w.journal;
    w.journalQueued = true;
    w.journal = w.journal.then(async () => {
      w.journalQueued = false;
      const s = sessions[key];
      try {
        if (s && isDirty(s)) {
          const text = s.front + s.body;
          await journal.put(entry(s, s.encrypted ? await io.encrypt(text) : text));
        } else {
          await journal.remove({ owner, key });
        }
        if (s) s.journalFailed = false;
      } catch {
        if (s) s.journalFailed = isDirty(s);
      }
    });
    return w.journal;
  }

  // ── server ──────────────────────────────────────────────────────────────

  function schedule(s: DraftSession, delay?: number): void {
    const w = work(s.key);
    clearTimeout(w.timer);
    const wait = delay ?? Math.max(0, Math.min(idleMs, w.dirtySince + maxWaitMs - Date.now()));
    w.timer = setTimeout(() => void flush(s.key), wait);
  }

  function markSaved(s: DraftSession, rev: number): void {
    const w = work(s.key);
    s.savedRev = rev;
    w.failures = 0;
    w.merges = 0;
    w.dirtySince = Date.now();
    s.error = "";
    s.status = isDirty(s) ? "syncing" : "synced";
    void syncJournal(s);
  }

  async function saveOnce(s: DraftSession, keepalive: boolean): Promise<void> {
    const rev = s.rev;
    const { front, body, etag } = s;
    const text = front + body;
    s.status = "syncing";
    try {
      const res = await io.write(s.key, s.encrypted ? await io.encrypt(text) : text, etag, { keepalive });
      s.etag = res.etag;
      s.baseFront = front;
      s.baseBody = body;
      if (!s.encrypted && res.front !== undefined) adoptFront(s, front, text, res.front, res.head ?? front);
      markSaved(s, rev);
      opts.onSaved?.(s.key, res.etag, !etag);
    } catch (e) {
      await onFailure(s, e);
    }
  }

  /** Take the stamped frontmatter without disturbing what was typed since. */
  function adoptFront(s: DraftSession, sentFront: string, sent: string, front: string, head: string): void {
    const moved = sent.slice(sentFront.length, head.length);
    if (moved) {
      // Frontmatter typed at the top of the body: it is a property now.
      if (!s.body.startsWith(moved)) return;
      s.body = s.body.slice(moved.length);
      s.baseBody = s.baseBody.slice(moved.length);
    }
    if (s.front === sentFront) s.front = front;
    s.baseFront = front;
  }

  async function onFailure(s: DraftSession, e: unknown): Promise<void> {
    const w = work(s.key);
    const code = statusOf(e);
    s.error = e instanceof Error ? e.message : String(e);
    if (code === 409) {
      try {
        await merge(s, await read(s));
        return;
      } catch (err) {
        s.error = err instanceof Error ? err.message : String(err);
      }
    }
    s.status = "local";
    // Refused outright: the same text would be refused again. The next edit retries.
    if (code === 403 || code === 413 || code === 422) return;
    w.failures += 1;
    schedule(s, Math.min(RETRY_MAX, retryMs * 2 ** (w.failures - 1)));
  }

  async function read(s: DraftSession): Promise<NoteVersion | null> {
    const file = await io.read(s.key);
    if (!file) return null;
    const text = s.encrypted ? await io.decrypt(file.content) : file.content;
    return { ...splitNote(s.key, text), etag: file.etag };
  }

  /** The server holds a version we did not write: merge it when nothing is lost, else ask. */
  async function merge(s: DraftSession, remote: NoteVersion | null): Promise<void> {
    const w = work(s.key);
    if (remote && remote.etag === s.etag) {
      s.status = isDirty(s) ? "syncing" : "synced";
      if (isDirty(s)) schedule(s, 0);
      return;
    }
    const frontMine = s.front !== s.baseFront;
    const bodyMine = s.body !== s.baseBody;
    if (remote && !frontMine && !bodyMine) {
      const rev = s.rev;
      Object.assign(s, { ...remote, baseFront: remote.front, baseBody: remote.body });
      markSaved(s, rev);
      return;
    }
    const bodyOk = remote && (same(remote.body, s.baseBody) || same(remote.body, s.body));
    const frontOk = remote && (!frontMine || remote.front === s.baseFront || remote.front === s.front);
    if (remote && bodyOk && frontOk && w.merges < 3) {
      w.merges += 1;
      s.etag = remote.etag;
      if (!frontMine) s.front = remote.front;
      s.baseFront = remote.front;
      s.baseBody = remote.body;
      if (s.front === remote.front && s.body === remote.body) {
        markSaved(s, s.rev);
      } else {
        s.status = "syncing";
        schedule(s, 0);
      }
      return;
    }
    clearTimeout(w.timer);
    s.remote = remote;
    s.status = "conflict";
    void syncJournal(s);
  }

  /** Send unsent text now. Resolves when this note is saved, parked or in conflict. */
  async function flush(key: string, o: { keepalive?: boolean } = {}): Promise<void> {
    const w = work(key);
    if (w.saving) await w.saving;
    const s = sessions[key];
    if (!s) return;
    if (w.saving) return flush(key, o);
    if (!isDirty(s) || s.status === "conflict") return;
    clearTimeout(w.timer);
    w.saving = saveOnce(s, Boolean(o.keepalive)).finally(() => (w.saving = null));
    await w.saving;
    if (sessions[key] !== s) return;
    if (w.recheck) {
      w.recheck = false;
      await checkRemote(key);
    }
    if (isDirty(s) && s.status === "syncing") schedule(s);
    else if (!isDirty(s) && !s.viewers && !s.discarded) await drop(key);
  }

  async function drop(key: string): Promise<void> {
    const s = sessions[key];
    const w = works.get(key);
    if (!s) return;
    clearTimeout(w?.timer);
    await syncJournal(s);
    if (sessions[key] === s && !isDirty(s) && !s.viewers) {
      delete sessions[key];
      works.delete(key);
    }
  }

  async function checkRemote(key: string): Promise<void> {
    const s = sessions[key];
    if (!s || s.status === "conflict") return;
    if (work(key).saving) {
      work(key).recheck = true;
      return;
    }
    try {
      const remote = await read(s);
      if (sessions[key] !== s || work(key).saving) return;
      if (remote?.etag !== s.etag) await merge(s, remote);
    } catch {
      /* the next save finds out */
    }
  }

  // ── public ──────────────────────────────────────────────────────────────

  /** Start editing. Unsent text of an earlier session wins over *content*. */
  function open(key: string, content: string, etag: string, encrypted = false): DraftSession {
    let s: DraftSession | undefined = sessions[key];
    const v = { ...splitNote(key, content), etag };
    if (!s || (!s.viewers && !isDirty(s) && !s.discarded && s.status !== "conflict" && !work(key).saving)) {
      s = start(key, v, encrypted);
    } else if (s.etag !== etag) {
      void checkRemote(key);
    }
    s.viewers += 1;
    return s;
  }

  /** A note that does not exist yet: the first keystroke creates it. */
  function create(key: string, encrypted = false): DraftSession {
    return sessions[key] ?? start(key, { front: "", body: "", etag: "" }, encrypted);
  }

  function edit(key: string, patch: { front?: string; body?: string }): void {
    const s = sessions[key];
    if (!s) return;
    const front = patch.front ?? s.front;
    const body = patch.body ?? s.body;
    if (front === s.front && body === s.body) return;
    if (!isDirty(s)) work(key).dirtySince = Date.now();
    if (front !== s.front) s.frontTouched = true;
    s.front = front;
    s.body = body;
    s.rev += 1;
    void syncJournal(s);
    if (s.status !== "conflict") {
      s.status = work(key).failures ? "local" : "syncing";
      schedule(s);
    }
  }

  /** The editor went away: send what is left in the background. */
  async function close(key: string): Promise<void> {
    const s = sessions[key];
    if (!s) return;
    s.viewers = Math.max(0, s.viewers - 1);
    if (s.viewers) return;
    if (isDirty(s)) await flush(key);
    else if (!s.discarded) await drop(key);
  }

  function revert(key: string): void {
    const s = sessions[key];
    if (s) edit(key, { front: s.frontTouched ? s.startFront : s.front, body: s.startBody });
  }

  /** Flush until nothing is left to send (before a move). False when it cannot. */
  async function settle(key: string): Promise<boolean> {
    for (let i = 0; i < 5; i++) {
      const s = sessions[key];
      if (!s || !isDirty(s)) return true;
      if (s.status === "conflict") return false;
      await flush(key);
      if (sessions[key]?.status === "local") return false;
    }
    return false;
  }

  /** The vault reported a write. *etag* is known for portal saves only. */
  async function remoteChanged(key: string, etag?: string): Promise<void> {
    const s = sessions[key];
    if (!s || (etag && etag === s.etag)) return;
    await checkRemote(key);
  }

  async function keepMine(key: string): Promise<void> {
    const s = sessions[key];
    if (!s || s.status !== "conflict") return;
    s.etag = s.remote?.etag ?? "";
    s.baseFront = s.remote?.front ?? "";
    s.baseBody = s.remote?.body ?? "";
    s.remote = null;
    s.status = "syncing";
    if (!isDirty(s)) s.rev += 1;
    await flush(key);
  }

  /** Show the server's version; ours stays in the journal until dismissed. */
  async function takeTheirs(key: string): Promise<void> {
    const s = sessions[key];
    if (!s || s.status !== "conflict" || !s.remote) return;
    const text = s.front + s.body;
    s.discarded = { front: s.front, body: s.body };
    try {
      await journal.put({ ...entry(s, s.encrypted ? await io.encrypt(text) : text), discarded: true });
    } catch {
      s.journalFailed = true;
    }
    const remote = s.remote;
    Object.assign(s, { ...remote, baseFront: remote.front, baseBody: remote.body, remote: null });
    markSaved(s, s.rev);
  }

  async function dismissDiscarded(key: string): Promise<void> {
    const s = sessions[key];
    if (!s) return;
    s.discarded = null;
    await journal.remove({ owner, key, discarded: true }).catch(() => undefined);
    if (!s.viewers && !isDirty(s)) await drop(key);
  }

  async function restoreDiscarded(key: string): Promise<void> {
    const s = sessions[key];
    if (!s?.discarded) return;
    edit(key, { body: s.discarded.body });
    await syncJournal(s);
    await dismissDiscarded(key);
  }

  /** Save our version next to the original. Returns its key; the caller then takes theirs. */
  async function saveCopy(key: string): Promise<string> {
    const s = sessions[key];
    const text = (s.encrypted ? s.front : frontForCopy(s.front)) + s.body;
    const target = labelledKey(key, `my copy ${fileStamp()}`);
    await io.write(target, s.encrypted ? await io.encrypt(text) : text, "");
    if (s.remote) {
      const remote = s.remote;
      Object.assign(s, { ...remote, baseFront: remote.front, baseBody: remote.body, remote: null });
      markSaved(s, s.rev);
    } else {
      s.savedRev = s.rev;
      s.viewers = 0;
      await drop(key);
    }
    return target;
  }

  /** The file is being deleted, or replaced by an encrypted copy. */
  async function discard(key: string): Promise<void> {
    const s = sessions[key];
    if (!s) return;
    const w = work(key);
    clearTimeout(w.timer);
    if (w.saving) await w.saving;
    await w.journal;
    clearTimeout(w.timer);
    delete sessions[key];
    works.delete(key);
    await journal.remove({ owner, key }).catch(() => undefined);
    await journal.remove({ owner, key, discarded: true }).catch(() => undefined);
  }

  /** An editor remounted (moved tab, rename): keep the running session. */
  function resume(key: string): DraftSession | null {
    const s = sessions[key];
    if (!s) return null;
    s.viewers += 1;
    return s;
  }

  /** Drop an encrypted session before its key goes. Unsent text stays in the
   *  journal as an envelope that `recover` sends later. */
  async function forget(key: string): Promise<void> {
    const s = sessions[key];
    if (!s) return;
    if (isDirty(s)) {
      const content = await io.encrypt(s.front + s.body);
      await journal.put({ ...entry(s, content), owner: "locked" });
    }
    await discard(key);
  }

  /** The file moved (after a flush): follow it. */
  async function rename(src: string, dst: string, etag: string): Promise<void> {
    const s = sessions[src];
    if (!s) return;
    const copy = { ...s, key: dst, etag, viewers: 0 };
    await discard(src);
    sessions[dst] = copy;
    if (isDirty(sessions[dst])) {
      void syncJournal(sessions[dst]);
      schedule(sessions[dst], 0);
    }
  }

  /** Pick up text a closed tab or a crash left behind. Returns the plain notes found. */
  async function recover(isAlive: (owner: string) => boolean): Promise<{ notes: string[]; copies: string[] }> {
    const notes: string[] = [];
    const copies: string[] = [];
    for (const e of await journal.all()) {
      if (e.owner === owner || isAlive(e.owner)) continue;
      if (e.encrypted) {
        // The envelope can be sent without the passphrase.
        const sent = await recoverEnvelope(e);
        if (sent) copies.push(sent);
        continue;
      }
      const v = splitNote(e.key, e.content);
      const have = sessions[e.key];
      if (have) {
        // Older text of a note that already has a draft: offer it back.
        if (!same(have.body, v.body) && !have.discarded) {
          have.discarded = v;
          await journal.put({ ...e, owner, discarded: true }).catch(() => undefined);
          await journal.remove(e).catch(() => undefined);
        } else if (same(have.body, v.body)) await journal.remove(e).catch(() => undefined);
        continue;
      }
      if (e.discarded) {
        const file = await io.read(e.key).catch(() => null);
        if (!file) continue;
        const s = start(e.key, { ...splitNote(e.key, file.content), etag: file.etag }, false);
        s.discarded = v;
      } else {
        const s = start(e.key, { ...v, etag: e.etag }, false);
        s.baseBody = e.baseBody;
        s.baseFront = e.baseFront;
        s.startBody = e.baseBody;
        s.startFront = e.baseFront;
        s.rev = 1;
        s.status = "local";
        notes.push(e.key);
      }
      // Our own entry first, then drop the orphan.
      const mine = { ...e, owner };
      try {
        await journal.put(mine);
        await journal.remove(e);
      } catch {
        /* keep the orphan: it is found again next time */
      }
      if (!e.discarded) void flush(e.key);
    }
    return { notes, copies };
  }

  async function recoverEnvelope(e: JournalEntry): Promise<string | null> {
    if (e.discarded) return null;
    try {
      await io.write(e.key, e.content, e.etag);
      await journal.remove(e);
      return null;
    } catch (err) {
      if (statusOf(err) !== 409) return null;
    }
    try {
      const file = await io.read(e.key);
      // The last save did arrive: only its answer was lost.
      if (file?.content === e.content) {
        await journal.remove(e);
        return null;
      }
      const target = labelledKey(e.key, `recovered ${fileStamp(new Date(e.at))}`);
      await io.write(target, e.content, "");
      await journal.remove(e);
      return target;
    } catch {
      return null;
    }
  }

  function flushAll(): void {
    for (const s of Object.values(sessions)) {
      if (!isDirty(s) || s.status === "conflict") continue;
      work(s.key).failures = 0;
      void flush(s.key);
    }
  }

  /** The page is going away: a synchronous local copy, then a last request. */
  function pageHide(): void {
    for (const s of Object.values(sessions)) {
      if (!isDirty(s)) continue;
      const w = work(s.key);
      // Encryption is asynchronous: IndexedDB already has the last envelope.
      if (s.encrypted) continue;
      journal.putSync(entry(s, s.front + s.body));
      if (!w.saving && s.status !== "conflict") {
        void flush(s.key, { keepalive: s.front.length + s.body.length < 20_000 });
      }
    }
  }

  const unsafe = (): boolean => Object.values(sessions).some((s) => isDirty(s) && s.journalFailed);

  return {
    sessions,
    isDirty,
    open,
    create,
    settle,
    edit,
    flush,
    close,
    revert,
    remoteChanged,
    keepMine,
    takeTheirs,
    dismissDiscarded,
    restoreDiscarded,
    saveCopy,
    discard,
    rename,
    resume,
    forget,
    recover,
    flushAll,
    pageHide,
    unsafe,
  };
}

export type DraftEngine = ReturnType<typeof createDraftEngine>;
