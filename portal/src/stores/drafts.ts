import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type RecentEdit } from "@/api";
import { browserJournal } from "@/lib/draftJournal";
import { createDraftEngine } from "@/lib/draftEngine";
import { isEncryptedKey, noteName } from "@/lib/noteText";
import { useFilesStore } from "@/stores/files";
import { useNoteKeyStore } from "@/stores/noteKey";

/** One id per page load; its Web Lock tells other tabs this one is alive. */
const OWNER = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
const LOCK = "pawn-draft:";

async function aliveOwners(): Promise<Set<string>> {
  const held = (await navigator.locks?.query())?.held ?? [];
  return new Set(held.map((l) => l.name ?? "").filter((n) => n.startsWith(LOCK)).map((n) => n.slice(LOCK.length)));
}

export const useDraftsStore = defineStore("drafts", () => {
  const noteKey = useNoteKeyStore();

  const engine = createDraftEngine({
    owner: OWNER,
    journal: browserJournal,
    statusOf: (e) => (e instanceof HttpError ? e.status : 0),
    io: {
      write: (key, content, etag, opts) => api().writeFile(key, content, etag, opts),
      async read(key) {
        try {
          return await api().readFile(key);
        } catch (e) {
          if (e instanceof HttpError && e.status === 404) return null;
          throw e;
        }
      },
      encrypt: noteKey.encrypt,
      decrypt: noteKey.decrypt,
    },
    onSaved(key, etag, created) {
      useFilesStore().savedHere(key, etag, created);
      scheduleRecent();
    },
  });

  // ── latest edited documents ─────────────────────────────────────────────
  const recent = ref<RecentEdit[]>([]);
  let recentTimer: ReturnType<typeof setTimeout> | undefined;

  async function refreshRecent(): Promise<void> {
    try {
      recent.value = await api().recentEdits(8);
    } catch {
      /* keep the last list */
    }
  }
  function scheduleRecent(): void {
    clearTimeout(recentTimer);
    recentTimer = setTimeout(() => void refreshRecent(), 1000);
  }

  const unsent = computed(() => Object.values(engine.sessions).filter((s) => engine.isDirty(s)));
  /** Notes that need the user, whether or not their tab is open. */
  const attention = computed(() => unsent.value.filter((s) => s.status === "conflict" || s.status === "local"));

  // ── page lifecycle ──────────────────────────────────────────────────────
  let started = false;
  let recovering = false;

  async function recover(): Promise<void> {
    if (recovering) return;
    recovering = true;
    try {
      const alive = await aliveOwners();
      const { notes, copies } = await engine.recover((o) => alive.has(o));
      const names = [...notes, ...copies].map(noteName);
      if (names.length) {
        Notify.create({
          type: "info",
          message: `Recovered unsent text: ${names.join(", ")}`,
          position: "bottom-right",
          timeout: 6000,
        });
      }
    } catch {
      /* no local database: nothing to recover */
    } finally {
      recovering = false;
    }
  }

  function start(): void {
    void refreshRecent();
    if (started) {
      engine.flushAll();
      return;
    }
    started = true;
    // Held until the page goes away.
    void navigator.locks?.request(LOCK + OWNER, () => new Promise<void>(() => undefined));
    window.addEventListener("online", () => {
      engine.flushAll();
      void recover();
    });
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") engine.flushAll();
    });
    window.addEventListener("pagehide", () => engine.pageHide());
    window.addEventListener("beforeunload", (ev) => {
      if (engine.unsafe()) ev.preventDefault();
    });
    void recover();
  }

  /** Send encrypted notes, then forget the key. */
  async function lockNotes(): Promise<void> {
    for (const key of Object.keys(engine.sessions).filter(isEncryptedKey)) {
      await engine.settle(key);
      await engine.forget(key);
    }
    await noteKey.lock();
  }

  return { ...engine, recent, refreshRecent, unsent, attention, start, lockNotes };
});
