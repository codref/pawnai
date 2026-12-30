import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type FileListing, type FolderMoved, type UnzipResult } from "@/api";
import { confirmAction, promptFolder } from "@/lib/dialogs";
import { loadJson, saveJson } from "@/lib/storage";
import { errorText, isAbort, notifyError } from "@/lib/errors";
import type { UploadItem } from "@/lib/osFiles";
import { useDraftsStore } from "@/stores/drafts";
import { useStylesStore } from "@/stores/styles";

export interface RecentEntry {
  path: string;
  at: number;
  source: string;
  deleted?: boolean;
}

const RECENT_MAX = 100;
const POLL_TIMEOUT = 25;

function parentOf(key: string): string {
  const i = key.lastIndexOf("/");
  return i >= 0 ? key.slice(0, i) : "";
}

export const useFilesStore = defineStore("files", () => {
  /** One level of the vault per prefix ("" = root), filled lazily. */
  const listings = ref<Record<string, FileListing>>({});
  const scratchDir = ref("Pawn/Scratch");
  const agentRoot = ref("Pawn");
  /** Keys written since the viewer last opened them (per-browser). */
  const unseen = ref<string[]>(loadJson<string[]>("files.unseen", []));
  const recent = ref<RecentEntry[]>(loadJson<RecentEntry[]>("files.recent", []));
  /** Bumped per key when it changes on the server (open FilePanels reload). */
  const changed = ref<Record<string, number>>({});
  /** Etag of the last write per key, when the event told us (portal saves). */
  const etags = new Map<string, string>();
  let allKeys: string[] | null = null;
  let polling: AbortController | null = null;
  /** Subscribers to vault writes under some key prefixes (Inbox refresh). */
  const keyWatchers = new Set<{ match: (key: string) => boolean; cb: (paths: string[]) => void }>();

  /** Call *cb* with the changed keys whenever a vault event touches a key *match* accepts. */
  function onKeys(match: (key: string) => boolean, cb: (paths: string[]) => void): () => void {
    const w = { match, cb };
    keyWatchers.add(w);
    return () => keyWatchers.delete(w);
  }

  /**
   * Debounced listener for vault writes under *prefix* (the prefix itself or a
   * descendant). Sessions watch transcripts; Day watches events and daily notes.
   */
  function onVaultChange(prefix: string, fn: (paths: string[]) => void): () => void {
    const root = prefix.replace(/\/+$/, "");
    let timer: ReturnType<typeof setTimeout> | undefined;
    let pending: string[] = [];
    const stop = onKeys(
      (key) => key === root || key.startsWith(`${root}/`),
      (paths) => {
        pending.push(...paths);
        clearTimeout(timer);
        timer = setTimeout(() => {
          const batch = pending;
          pending = [];
          fn(batch);
        }, 500);
      },
    );
    return () => {
      clearTimeout(timer);
      stop();
    };
  }

  function notifyWatchers(paths: string[]): void {
    for (const w of keyWatchers) {
      const hit = paths.filter(w.match);
      if (hit.length) w.cb(hit);
    }
  }

  const unseenSet = computed(() => new Set(unseen.value));

  function persist(): void {
    saveJson("files.unseen", unseen.value);
    saveJson("files.recent", recent.value);
  }

  function isUnseen(path: string): boolean {
    return unseenSet.value.has(path);
  }

  /** True when any unseen key sits under the folder *prefix*. */
  function folderUnseen(prefix: string): boolean {
    const p = prefix + "/";
    return unseen.value.some((k) => k.startsWith(p));
  }

  function markSeen(path: string): void {
    if (!unseenSet.value.has(path)) return;
    unseen.value = unseen.value.filter((k) => k !== path);
    persist();
  }

  function markAllSeen(): void {
    unseen.value = [];
    persist();
  }

  async function load(prefix: string): Promise<FileListing | null> {
    try {
      const listing = await api().listFiles(prefix);
      listings.value = { ...listings.value, [prefix]: listing };
      if (listing.scratch_dir) scratchDir.value = listing.scratch_dir;
      if (listing.agent_root) agentRoot.value = listing.agent_root;
      return listing;
    } catch (e) {
      notifyError(e, `Could not list ${prefix || "vault"}`);
      return null;
    }
  }

  /** Reload every loaded folder that is an ancestor of *key*. */
  async function refreshFor(keys: string[]): Promise<void> {
    const prefixes = new Set<string>();
    for (const key of keys) {
      let p = parentOf(key);
      for (;;) {
        if (p in listings.value) prefixes.add(p);
        if (!p) break;
        p = parentOf(p);
      }
    }
    await Promise.all([...prefixes].map((p) => load(p)));
  }

  /** A listed file got new content: update its row instead of re-listing. */
  function touch(key: string): boolean {
    const prefix = parentOf(key);
    const listing = listings.value[prefix];
    if (!listing) return true;
    if (!listing.files.some((f) => f.path === key)) return false;
    const modified = new Date().toISOString();
    const files = listing.files.map((f) => (f.path === key ? { ...f, modified } : f));
    listings.value = { ...listings.value, [prefix]: { ...listing, files } };
    return true;
  }

  /** The editor saved *key*. The vault event that follows carries the same etag. */
  function savedHere(key: string, etag: string, created: boolean): void {
    etags.set(key, etag);
    if (created || !touch(key)) void refreshFor([key]);
    if (created) allKeys = null;
  }

  async function exists(key: string): Promise<boolean> {
    const listing = listings.value[parentOf(key)] ?? (await load(parentOf(key)));
    return Boolean(listing?.files.some((f) => f.path === key));
  }

  function recordEvent(paths: string[], source: string, markUnseen: boolean, etag?: string): void {
    const at = Date.now();
    for (const p of paths) {
      if (etag) etags.set(p, etag);
      else etags.delete(p);
    }
    const existing = recent.value.filter((r) => !paths.includes(r.path));
    recent.value = [...paths.map((path) => ({ path, at, source })), ...existing].slice(0, RECENT_MAX);
    if (markUnseen && source !== "portal") {
      unseen.value = [...new Set([...paths, ...unseen.value])];
    }
    const bump = { ...changed.value };
    for (const p of paths) bump[p] = (bump[p] ?? 0) + 1;
    changed.value = bump;
    allKeys = null;
    persist();
  }

  /** Long-poll /v1/vault/events and feed Recent, unseen dots and the tree. */
  async function startEvents(): Promise<void> {
    if (polling) return;
    const ctl = new AbortController();
    polling = ctl;
    let since = 0;
    let first = true;
    while (!ctl.signal.aborted) {
      try {
        const res = await api().vaultEvents(since, first ? 0 : POLL_TIMEOUT, ctl.signal);
        if (!first && res.events.length) {
          for (const ev of res.events) recordEvent(ev.paths, ev.source, true, ev.etag);
          const changed = res.events.flatMap((e) => e.paths);
          notifyWatchers(changed);
          // Editor saves come every few seconds: only a new file needs a listing.
          const relist = res.events.filter((e) => !e.etag || !e.paths.every(touch)).flatMap((e) => e.paths);
          if (relist.length) await refreshFor(relist);
        }
        if (res.resync) await Promise.all(Object.keys(listings.value).map((p) => load(p)));
        since = res.seq;
        first = false;
      } catch (e) {
        if (isAbort(e)) return;
        await new Promise((r) => setTimeout(r, 5000));
      }
    }
  }

  function stopEvents(): void {
    polling?.abort();
    polling = null;
  }

  async function listAll(): Promise<string[]> {
    if (!allKeys) allKeys = await api().listAllFiles("");
    return allKeys;
  }

  /** Resolve an Obsidian-style [[target]] to a vault key, or null. */
  async function resolveWikilink(target: string, fromKey = ""): Promise<string | null> {
    const clean = target.split("#")[0].split("|")[0].trim().replace(/^\/+/, "");
    if (!clean) return null;
    const keys = await listAll();
    const withMd = /\.[a-z0-9]+$/i.test(clean) ? [clean] : [`${clean}.md`, clean];
    for (const cand of withMd) if (keys.includes(cand)) return cand;
    const dir = parentOf(fromKey);
    if (dir) for (const cand of withMd) if (keys.includes(`${dir}/${cand}`)) return `${dir}/${cand}`;
    const lower = withMd.map((c) => "/" + c.toLowerCase());
    const hit = keys.find((k) => lower.some((c) => ("/" + k.toLowerCase()).endsWith(c)));
    return hit ?? null;
  }

  /**
   * Upload files into *folder* ("" = vault root), a few at a time. Asks once
   * before replacing existing files. Returns the keys written.
   */
  async function upload(
    items: UploadItem[],
    folder: string,
    onProgress: (done: number, total: number) => void = () => {},
  ): Promise<string[]> {
    const written: string[] = [];
    const failed: string[] = [];
    let done = 0;
    async function pass(list: UploadItem[], overwrite: boolean): Promise<UploadItem[]> {
      const taken: UploadItem[] = [];
      const queue = [...list];
      const worker = async () => {
        for (let item = queue.shift(); item; item = queue.shift()) {
          try {
            written.push((await api().uploadFile(item.file, folder || "/", { path: item.path, overwrite })).key);
          } catch (e) {
            if (!overwrite && e instanceof HttpError && e.status === 409) taken.push(item);
            else failed.push(`${item.path ?? item.file.name}: ${errorText(e)}`);
          }
          onProgress(++done, items.length);
        }
      };
      await Promise.all([worker(), worker(), worker()]);
      return taken;
    }
    const taken = await pass(items, false);
    if (taken.length) {
      const what = taken.length === 1 ? (taken[0].path ?? taken[0].file.name) : `${taken.length} files`;
      if (await confirmAction("Replace files", `${what} already in ${folder || "the vault root"}. Replace?`, "Replace")) {
        done -= taken.length;
        await pass(taken, true);
      }
    }
    if (written.length) {
      recordEvent(written, "portal", false);
      await refreshFor(written);
    }
    if (failed.length) {
      const more = failed.length > 1 ? ` (and ${failed.length - 1} more)` : "";
      notifyError(new Error(failed[0] + more), "Upload failed");
    }
    return written;
  }

  // ── folders ─────────────────────────────────────────────────────────────
  async function createFolder(path: string): Promise<string | null> {
    try {
      const folder = await api().createVaultFolder(path);
      await refreshFor([`${folder}/x`]);
      return folder;
    } catch (e) {
      notifyError(e, "Could not create folder");
      return null;
    }
  }

  function forgetListings(folder: string): void {
    listings.value = Object.fromEntries(
      Object.entries(listings.value).filter(([p]) => !`${p}/`.startsWith(`${folder}/`)),
    );
    allKeys = null;
  }

  /** Move or rename a folder. Returns the moved files, or null when it failed. */
  async function moveFolder(src: string, dst: string): Promise<FolderMoved | null> {
    const drafts = useDraftsStore();
    try {
      for (const key of Object.keys(drafts.sessions).filter((k) => k.startsWith(`${src}/`))) {
        if (!(await drafts.settle(key))) throw new Error(`${key} has text that is not on the server yet`);
      }
      const out = await api().moveVaultFolder(src, dst);
      forgetListings(src);
      const open = new Set(Object.keys(drafts.sessions));
      for (const f of out.files) {
        if (open.has(f.src)) await drafts.rename(f.src, f.key, f.etag);
        useStylesStore().moveEntry("file", f.src, f.key);
      }
      const gone = new Set(out.files.map((f) => f.src));
      unseen.value = unseen.value.filter((k) => !gone.has(k));
      if (out.files.length) recordEvent(out.files.map((f) => f.key), "portal", false);
      void drafts.refreshRecent();
      await refreshFor([`${src}/x`, `${out.path}/x`]);
      return out;
    } catch (e) {
      notifyError(e, "Could not move folder");
      return null;
    }
  }

  /** Delete a folder and everything in it. Returns the deleted files, or null. */
  async function removeFolder(path: string): Promise<string[] | null> {
    try {
      const gone = await api().deleteVaultFolder(path, true);
      const drafts = useDraftsStore();
      for (const key of gone) {
        await drafts.discard(key);
        useStylesStore().dropEntry("file", key);
      }
      void drafts.refreshRecent();
      const set = new Set(gone);
      unseen.value = unseen.value.filter((k) => !set.has(k));
      recent.value = recent.value.map((r) => (set.has(r.path) ? { ...r, deleted: true } : r));
      persist();
      forgetListings(path);
      await refreshFor([`${path}/x`]);
      return gone;
    } catch (e) {
      notifyError(e, "Could not delete folder");
      return null;
    }
  }

  async function extracted(name: string, run: Promise<UnzipResult>): Promise<UnzipResult> {
    const out = await run;
    recordEvent(out.files, "portal", false);
    await refreshFor(out.files);
    const skipped = out.skipped.length ? `, ${out.skipped.length} skipped (${out.skipped[0].reason})` : "";
    Notify.create({
      type: out.skipped.length ? "warning" : "positive",
      message: `${name}: ${out.files.length} files in ${out.folder}/${skipped}`,
      position: "bottom-right",
    });
    return out;
  }

  /** Upload a zip and unpack it into a new folder under *folder*. */
  async function uploadUnzip(file: File, folder: string): Promise<string | null> {
    try {
      return (await extracted(file.name, api().uploadUnzip(file, folder || "/"))).folder;
    } catch (e) {
      notifyError(e, `Extracting ${file.name} failed`);
      return null;
    }
  }

  /** Unpack a vault zip into a folder the user picks. */
  async function unzip(key: string): Promise<string | null> {
    const name = key.split("/").pop() ?? key;
    const folder = await promptFolder("Extract archive", {
      value: key.replace(/\.zip$/i, ""),
      message: name,
      ok: "Extract",
    });
    if (!folder) return null;
    try {
      try {
        return (await extracted(name, api().unzipFile(key, folder))).folder;
      } catch (e) {
        if (!(e instanceof HttpError) || e.status !== 409) throw e;
        if (!(await confirmAction("Replace files", `${e.detail}. Replace them?`, "Replace"))) return null;
        return (await extracted(name, api().unzipFile(key, folder, true))).folder;
      }
    } catch (e) {
      notifyError(e, `Extracting ${name} failed`);
      return null;
    }
  }

  async function createNote(key: string, content: string): Promise<boolean> {
    try {
      const stat = await api().writeFile(key, content, "");
      recordEvent([stat.key], "portal", false);
      await refreshFor([stat.key]);
      return true;
    } catch (e) {
      notifyError(e, "Could not create note");
      return false;
    }
  }

  async function move(src: string, dst: string, overwrite = false): Promise<string | null> {
    const drafts = useDraftsStore();
    try {
      if (!(await drafts.settle(src))) throw new Error("this note has text that is not on the server yet");
      const stat = await api().moveFile(src, dst, overwrite);
      recordEvent([src, stat.key], "portal", false);
      await drafts.rename(src, stat.key, stat.etag);
      void drafts.refreshRecent();
      useStylesStore().moveEntry("file", src, stat.key);
      markSeen(src);
      await refreshFor([src, stat.key]);
      return stat.key;
    } catch (e) {
      notifyError(e, "Move failed");
      return null;
    }
  }

  async function remove(key: string, purge = false): Promise<boolean> {
    try {
      await api().deleteFile(key, purge);
      await useDraftsStore().discard(key);
      void useDraftsStore().refreshRecent();
      markSeen(key);
      useStylesStore().dropEntry("file", key);
      recordEvent([key], "portal", false);
      recent.value = recent.value.map((r) => (r.path === key ? { ...r, deleted: true } : r));
      await refreshFor([key]);
      return true;
    } catch (e) {
      notifyError(e, "Delete failed");
      return false;
    }
  }

  /** Record a file a chat turn wrote (the `files` SSE event). */
  function noteWritten(paths: string[]): void {
    recordEvent(paths, "agent", true);
    void refreshFor(paths);
  }

  return {
    listings,
    scratchDir,
    agentRoot,
    unseen,
    recent,
    changed,
    etagOf: (key: string) => etags.get(key),
    savedHere,
    isUnseen,
    folderUnseen,
    markSeen,
    markAllSeen,
    load,
    refreshFor,
    exists,
    startEvents,
    stopEvents,
    onKeys,
    onVaultChange,
    listAll,
    resolveWikilink,
    upload,
    createFolder,
    moveFolder,
    removeFolder,
    uploadUnzip,
    unzip,
    createNote,
    move,
    remove,
    noteWritten,
  };
});
