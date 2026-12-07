// User boards in the sidebar: list, create, rename, tag, file, archive,
// delete. The graph of one board lives in its brainmap store.
import { defineStore, getActivePinia } from "pinia";
import { computed, ref } from "vue";
import { Notify } from "quasar";
import { api, type Board, type BoardCreate, type BoardPatch } from "@/api";
import { notifyError } from "@/lib/errors";
import { pinnable } from "@/lib/brainmap/graph";
import { openBrainmap } from "@/router";
import { useBrainmapStore } from "@/stores/brainmap";

/** What the board picker sends: the cards, and optionally their strings. */
export interface BoardPick {
  ids: string[];
  /** The cards plus what they are tied to; offered as "bring its strings". */
  web?: string[];
  /** Board the cards come from (it is reloaded; on Items they are filed away). */
  from?: string;
  /** Prefill for "new board". */
  title?: string;
}

export const useBoardsStore = defineStore("boards", () => {
  const boards = ref<Board[]>([]);
  const archived = ref<Board[]>([]);
  const loaded = ref(false);
  /** A first message a new board's chat sends on open (board from a chat). */
  const pendingPrompt = ref<Record<string, string>>({});

  const byName = computed(() => new Map([...boards.value, ...archived.value].map((b) => [b.name, b])));
  /** User boards, newest first (the built-in Items board is listed apart). */
  const userBoards = computed(() => boards.value.filter((b) => b.kind !== "items"));
  const pinned = computed(() => userBoards.value.filter((b) => b.pinned));
  /** Node id → user boards that pin it (an item there is filed off the Items board). */
  const pinnedIn = computed(() => {
    const out = new Map<string, Board[]>();
    for (const b of userBoards.value) {
      for (const p of b.pins) if (!b.hidden.includes(p)) out.set(p, [...(out.get(p) ?? []), b]);
    }
    return out;
  });
  /** Boards to offer first as drop targets: pinned, then most recent. */
  const dropTargets = computed(() => [
    ...pinned.value,
    ...userBoards.value.filter((b) => !b.pinned && !b.archived),
  ]);
  /** The open "send to board" dialog (BoardPicker, mounted once in App). */
  const picker = ref<BoardPick | null>(null);

  async function refresh(): Promise<void> {
    try {
      boards.value = await api().listBoards();
      loaded.value = true;
    } catch (e) {
      notifyError(e, "Could not load boards");
    }
  }

  async function loadArchived(): Promise<void> {
    try {
      archived.value = await api().listBoards(true);
    } catch (e) {
      notifyError(e, "Could not load archived boards");
    }
  }

  function upsert(b: Board): void {
    const others = boards.value.filter((x) => x.name !== b.name);
    if (b.archived) {
      boards.value = others;
      archived.value = [b, ...archived.value.filter((x) => x.name !== b.name)];
    } else {
      archived.value = archived.value.filter((x) => x.name !== b.name);
      boards.value = [b, ...others];
    }
  }

  async function create(body: BoardCreate, firstPrompt?: string): Promise<Board | null> {
    try {
      const b = await api().createBoard(body);
      upsert(b);
      if (firstPrompt) pendingPrompt.value = { ...pendingPrompt.value, [b.name]: firstPrompt };
      return b;
    } catch (e) {
      notifyError(e, "Could not create the board");
      return null;
    }
  }

  async function patch(name: string, body: BoardPatch): Promise<Board | null> {
    try {
      const b = await api().patchBoard(name, body);
      upsert(b);
      return b;
    } catch (e) {
      notifyError(e, "Could not update the board");
      return null;
    }
  }

  async function remove(name: string): Promise<boolean> {
    try {
      await api().deleteBoard(name);
      boards.value = boards.value.filter((b) => b.name !== name);
      archived.value = archived.value.filter((b) => b.name !== name);
      return true;
    } catch (e) {
      notifyError(e, "Could not delete the board");
      return false;
    }
  }

  /** Put cards straight on a board's wall (not a drop: they skip the tray). */
  async function pin(name: string, nodeIds: string[]): Promise<boolean> {
    try {
      upsert(await api().pinToBoard(name, nodeIds, true));
      return true;
    } catch (e) {
      notifyError(e, "Could not pin to the board");
      return false;
    }
  }

  function openPicker(pick: BoardPick): void {
    const ids = pick.ids.filter(pinnable);
    if (!ids.length) return;
    if (!loaded.value) void refresh();
    picker.value = { ...pick, ids };
  }

  /** Reload the open brainmap stores that a pin changed. */
  function reloadGraphs(names: (string | undefined)[]): void {
    if (!getActivePinia()) return;
    for (const n of new Set(names)) {
      if (!n) continue;
      const s = useBrainmapStore(n);
      if (s.loaded) void s.load();
    }
  }

  /**
   * Drop cards on a board (existing name): they wait in its tray until sorted.
   * A new board (title) gets them on its wall, since the user just chose them.
   */
  async function sendToBoard(
    target: { name?: string; title?: string },
    ids: string[],
    from?: string,
  ): Promise<Board | null> {
    const clean = ids.filter(pinnable);
    if (!clean.length) return null;
    let b: Board | null = null;
    if (target.name) {
      if (target.name === from) return null;
      try {
        b = await api().pinToBoard(target.name, clean);
        upsert(b);
      } catch (e) {
        notifyError(e, "Could not pin to the board");
        return null;
      }
    } else if (target.title?.trim()) {
      b = await create({ title: target.title.trim(), kind: "manual", nodes: clean });
      if (!b) return null;
    } else return null;
    const items = clean.filter((i) => i.startsWith("item:")).length;
    reloadGraphs([from, b.name, items ? "items" : undefined]);
    const what = items && items === clean.length ? `${items} item(s)` : `${clean.length} card(s)`;
    const board = b;
    const where = target.name ? `the tray of “${board.title}”` : `“${board.title}”`;
    Notify.create({
      message: `Sent ${what} to ${where}${items ? " (filed off the Items board)" : ""}.`,
      position: "bottom-right",
      timeout: 3000,
      actions: [{ label: "Open", color: "accent", handler: () => openBrainmap(board.name) }],
    });
    return b;
  }

  function takePrompt(name: string): string {
    const p = pendingPrompt.value[name] ?? "";
    if (p) {
      const next = { ...pendingPrompt.value };
      delete next[name];
      pendingPrompt.value = next;
    }
    return p;
  }

  return {
    boards,
    archived,
    loaded,
    byName,
    userBoards,
    pinned,
    refresh,
    loadArchived,
    upsert,
    create,
    patch,
    remove,
    pin,
    pinnedIn,
    dropTargets,
    picker,
    openPicker,
    sendToBoard,
    takePrompt,
  };
});
