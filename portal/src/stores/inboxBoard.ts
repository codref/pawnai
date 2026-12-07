// Inbox board (kanban) state: one GET for every column, optimistic drops that
// go through the inbox store's bulk/act (same receipts, Undo and counts).
import { defineStore } from "pinia";
import { ref } from "vue";
import { api, type BoardSessionCard, type InboxBoard, type InboxItem, type ItemAction } from "@/api";
import { notifyError } from "@/lib/errors";
import { loadString, saveString } from "@/lib/storage";
import { dropPlan, moveLocal, type BoardZone } from "@/lib/inboxBoard";
import { useInboxStore } from "./inbox";

export type InboxView = "board" | "list";

export const useInboxBoardStore = defineStore("inboxBoard", () => {
  const view = ref<InboxView>((loadString("inbox.view") as InboxView) || "board");
  const board = ref<InboxBoard | null>(null);
  const loading = ref(false);
  let reloadTimer: ReturnType<typeof setTimeout> | null = null;
  let seq = 0;

  function setView(v: InboxView): void {
    view.value = v;
    saveString("inbox.view", v);
  }

  async function load(): Promise<void> {
    const mine = ++seq;
    loading.value = !board.value;
    try {
      const next = await api().inboxBoard();
      if (mine === seq) board.value = next;
    } catch (e) {
      notifyError(e, "Could not load the board");
    } finally {
      if (mine === seq) loading.value = false;
    }
  }

  /** Reload soon (coalesces bursts of drops and vault events). */
  function reloadSoon(ms = 600): void {
    if (reloadTimer) clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => void load(), ms);
  }

  /** Move items to a column or drop zone: one bulk call, shown at once. */
  async function drop(ids: string[], zone: BoardZone, day?: string): Promise<boolean> {
    const b = board.value;
    if (!b || !ids.length) return false;
    const plan = dropPlan(zone, { today: b.today, day, watchDays: b.watch_days });
    seq += 1; // a load in flight must not paint over the move
    board.value = moveLocal(b, ids, zone, plan);
    const ok = await useInboxStore().bulk(ids, plan.action, plan.arg);
    if (!ok) board.value = b;
    reloadSoon();
    return ok;
  }

  /** A card action that is not a drop (approve, remind, track, not mine…). */
  async function act(item: InboxItem, action: ItemAction, arg?: string): Promise<boolean> {
    const ok = await useInboxStore().act(item, action, arg);
    reloadSoon(ok ? 150 : 0);
    return ok;
  }

  /** "Rest → background": mute the session's remaining inbox items. */
  async function restToBackground(card: BoardSessionCard): Promise<boolean> {
    return drop(
      card.items.map((i) => i.id),
      "background",
    );
  }

  return { view, board, loading, setView, load, reloadSoon, drop, act, restToBackground };
});
