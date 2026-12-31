// The Library console's state (docs/LIBRARY.md#console): the current view
// (shelf / collection / tag / query / sort), the rows, the multi-selection and
// the focused row, plus shelf counts for the rail and the top bar badge.
// Bulk edits show an Undo toast. Rows still being tagged or narrated are
// polled until they settle. The view is remembered per browser.
import { defineStore } from "pinia";
import { computed, ref, watch } from "vue";
import { Notify } from "quasar";
import {
  api,
  type LibraryBulkOp,
  type LibraryCounts,
  type LibraryItem,
  type LibraryPatch,
  type LibraryShelf,
  type Playlist,
} from "@/api";
import { errorText } from "@/lib/errors";
import { clickSelect, moveFocus } from "@/lib/library";
import { loadJson, saveJson } from "@/lib/storage";

export type LibraryMode = "table" | "duplicates" | "tags";

interface View {
  shelf: LibraryShelf;
  collection: string;
  /** An open playlist (id), shown in the listening view. */
  playlist: string;
  /** Show a collection as the article table even when it holds tracks. */
  table: boolean;
  q: string;
  sort: string;
  desc: boolean;
  group: "" | "site" | "tag" | "month" | "collection";
}

const DEFAULT_VIEW: View = { shelf: "intake", collection: "", playlist: "", table: false, q: "", sort: "saved", desc: true, group: "" };

export const useLibraryStore = defineStore("library", () => {
  const view = ref<View>({ ...DEFAULT_VIEW, ...loadJson<Partial<View>>("library.view", {}) });
  const mode = ref<LibraryMode>("table");
  const inspectorTab = ref<"info" | "read">("info");
  /** Where a book is open on the READ tab. */
  const bookAt = ref<{ id: string; part: number | null }>({ id: "", part: null });
  const items = ref<LibraryItem[]>([]);
  const total = ref(0);
  const counts = ref<LibraryCounts | null>(null);
  const playlists = ref<Playlist[]>([]);
  const loading = ref(false);
  const error = ref("");
  const selected = ref<Set<string>>(new Set());
  const anchor = ref(-1);
  const focusId = ref("");
  let pollTimer: ReturnType<typeof setTimeout> | undefined;
  let ticket = 0;

  watch(view, (v) => saveJson("library.view", v), { deep: true });

  const ids = computed(() => items.value.map((i) => i.id));
  const focused = computed(() => items.value.find((i) => i.id === focusId.value) ?? null);
  const selection = computed(() => items.value.filter((i) => selected.value.has(i.id)));
  /** The chapter of the focused book; null picks one. Another book starts at its own. */
  const bookPart = computed({
    get: () => (bookAt.value.id === focusId.value ? bookAt.value.part : null),
    set: (part: number | null) => (bookAt.value = { id: focusId.value, part }),
  });
  const badge = computed(() => counts.value?.shelves.intake ?? 0);
  /** Music, Podcasts, a playlist or a collection of tracks: covers and track
   *  lists instead of the article table. */
  const listening = computed(() => {
    const v = view.value;
    if (v.playlist) return true;
    if (v.collection) return !v.table && items.value.some((i) => i.kind === "audio");
    return v.shelf === "music" || v.shelf === "podcasts";
  });

  async function refresh(): Promise<void> {
    const mine = ++ticket;
    loading.value = true;
    error.value = "";
    try {
      const v = view.value;
      const got = await api().libraryList({
        q: v.q || undefined,
        shelf: v.collection ? undefined : v.shelf,
        collection: v.collection || undefined,
        sort: v.collection && v.sort === "saved" ? "position" : v.sort,
        desc: v.desc,
        // The listening view groups every track, so it takes them all.
        limit: v.shelf === "music" || v.shelf === "podcasts" || v.shelf === "books" || v.collection ? 2000 : undefined,
      });
      if (mine !== ticket) return;
      items.value = got.items;
      total.value = got.total;
      const keep = new Set(got.items.map((i) => i.id));
      selected.value = new Set([...selected.value].filter((id) => keep.has(id)));
      if (focusId.value && !keep.has(focusId.value)) focusId.value = got.items[0]?.id ?? "";
      if (!focusId.value && got.items.length) focusId.value = got.items[0].id;
      schedulePoll();
    } catch (e) {
      if (mine === ticket) error.value = errorText(e);
    } finally {
      if (mine === ticket) loading.value = false;
    }
    void refreshCounts();
  }

  async function refreshPlaylists(): Promise<void> {
    try {
      playlists.value = await api().libraryPlaylists();
    } catch {
      /* the rail keeps its last list */
    }
  }

  async function refreshCounts(): Promise<void> {
    try {
      counts.value = await api().libraryCounts();
    } catch {
      /* the rail keeps its last counts */
    }
  }

  function busy(i: LibraryItem): boolean {
    return (
      i.enrich_status === "running" ||
      i.enrich_status === "pending" ||
      ["queued", "writing", "loading voice"].includes(i.narration_status) ||
      i.narration_status.startsWith("speaking")
    );
  }

  function schedulePoll(): void {
    clearTimeout(pollTimer);
    if (!items.value.some(busy)) return;
    pollTimer = setTimeout(() => void refresh(), 2500);
  }

  function setView(patch: Partial<View>): void {
    // Picking a shelf or a collection leaves the open playlist.
    const left = "shelf" in patch || "collection" in patch ? { playlist: "", table: false } : {};
    view.value = { ...view.value, ...left, ...patch };
    selected.value = new Set();
    anchor.value = -1;
    void refresh();
  }

  /** Bring one item on screen, whatever the view was (a book opened from a note or a chat). */
  async function show(item: LibraryItem, part: number | null = null): Promise<void> {
    bookAt.value = { id: item.id, part };
    if (!items.value.some((i) => i.id === item.id)) {
      const shelf = item.status === "archived" ? "archived" : item.kind === "book" ? "books" : "all";
      view.value = { ...view.value, shelf, collection: "", playlist: "", table: false, q: "" };
      selected.value = new Set();
      anchor.value = -1;
    }
    mode.value = "table";
    focusId.value = item.id;
    await refresh();
    // Past the end of a long list: it still opens.
    if (!items.value.some((i) => i.id === item.id)) items.value = [item, ...items.value];
    focusId.value = item.id;
  }

  function click(id: string, mods: { shift?: boolean; toggle?: boolean } = {}): void {
    const index = ids.value.indexOf(id);
    const out = clickSelect(ids.value, selected.value, anchor.value, index, mods);
    selected.value = out.selected;
    anchor.value = out.anchor;
    focusId.value = id;
  }

  function toggle(id: string): void {
    click(id, { toggle: true });
  }

  function move(delta: number, extend = false): void {
    const next = moveFocus(ids.value, focusId.value, delta);
    if (!next) return;
    if (extend) {
      const s = new Set(selected.value);
      if (focusId.value) s.add(focusId.value);
      s.add(next);
      selected.value = s;
    }
    focusId.value = next;
  }

  function selectAll(): void {
    selected.value = selected.value.size === ids.value.length ? new Set() : new Set(ids.value);
  }

  /** The rows an action applies to: the selection, else the focused row. */
  function targets(): string[] {
    if (selected.value.size) return [...selected.value];
    return focusId.value ? [focusId.value] : [];
  }

  async function bulk(op: LibraryBulkOp, args: Record<string, unknown> = {}, ids_?: string[]): Promise<void> {
    const list = ids_ ?? targets();
    if (!list.length) return;
    try {
      const out = await api().libraryBulk(list, op, args);
      const n = out.updated ?? out.deleted ?? out.queued ?? list.length;
      const what = describe(op, args);
      Notify.create({
        message: `${what} · ${n} item${n === 1 ? "" : "s"}`,
        timeout: 5000,
        position: "bottom-right",
        actions: out.undo
          ? [{ label: "Undo", color: "primary", handler: () => void undo(out.undo as string) }]
          : undefined,
      });
      if (op === "delete") selected.value = new Set();
    } catch (e) {
      Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
    }
    await refresh();
  }

  async function undo(token: string): Promise<void> {
    try {
      await api().libraryUndo(token);
      Notify.create({ message: "Undone", timeout: 1500, position: "bottom-right" });
    } catch (e) {
      Notify.create({ type: "warning", message: errorText(e), position: "bottom-right" });
    }
    await refresh();
  }

  /** Change one item; false when the server refused (the error is shown). */
  async function patch(id: string, body: LibraryPatch): Promise<boolean> {
    let ok = true;
    try {
      const got = await api().libraryPatch(id, body);
      items.value = items.value.map((i) => (i.id === id ? { ...i, ...got } : i));
    } catch (e) {
      ok = false;
      Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
    }
    void refreshCounts();
    return ok;
  }

  function replace(item: LibraryItem): void {
    items.value = items.value.map((i) => (i.id === item.id ? { ...i, ...item } : i));
    schedulePoll();
  }

  return {
    view,
    mode,
    inspectorTab,
    bookPart,
    items,
    total,
    counts,
    playlists,
    listening,
    refreshPlaylists,
    loading,
    error,
    selected,
    focusId,
    focused,
    selection,
    badge,
    refresh,
    refreshCounts,
    setView,
    show,
    click,
    toggle,
    move,
    selectAll,
    targets,
    bulk,
    undo,
    patch,
    replace,
  };
});

function describe(op: LibraryBulkOp, args: Record<string, unknown>): string {
  const tags = ((args.tags as string[]) ?? []).map((t) => `#${t}`).join(" ");
  switch (op) {
    case "status":
      return args.status === "archived" ? "Archived" : `Marked ${String(args.status)}`;
    case "tag_add":
      return `Tagged ${tags}`;
    case "tag_remove":
      return `Untagged ${tags}`;
    case "collection":
      return args.collection ? `Moved to ${String(args.collection)}` : "Removed from collection";
    case "enrich":
      return "Re-tagging";
    case "narrate":
      return "Narrating";
    case "delete":
      return "Deleted";
  }
}
