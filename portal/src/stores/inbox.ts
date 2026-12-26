// Inbox state: open counts for the header badge, coworker items (filters,
// paging, triage), idea notes and research capture atoms. Vault writes under
// the Inbox folders (lib/inbox.ts touchesInbox) refresh what is loaded.
import { defineStore } from "pinia";
import { computed, ref } from "vue";
import { Notify } from "quasar";
import {
  api,
  type CaptureAtom,
  type CaptureFileBody,
  type Idea,
  type IdeaActionKind,
  type InboxCounts,
  type InboxItem,
  type ItemAction,
  type ItemLane,
  type ItemBulkAction,
  type MutedSource,
} from "@/api";
import { loadString, saveString } from "@/lib/storage";
import { notifyError } from "@/lib/errors";
import {
  PAGE_SIZE,
  inScope,
  isItemNoteKey,
  predictedStatus,
  statusesForScope,
  touchesInbox,
  type ItemsGroupBy,
  type ItemsScope,
} from "@/lib/inbox";
import { useFilesStore } from "./files";

export type InboxSection = "items" | "ideas" | "captures";

function toast(message: string): void {
  Notify.create({ message, position: "bottom-right", timeout: 2200 });
}

/** A receipt with an Undo button (reversible triage: mute, bulk mute, source mute). */
function undoToast(message: string, undo: () => void | Promise<unknown>): void {
  Notify.create({
    message,
    position: "bottom-right",
    timeout: 6000,
    actions: [{ label: "Undo", color: "primary", noCaps: true, handler: () => void undo() }],
  });
}

export const useInboxStore = defineStore("inbox", () => {
  const counts = ref<InboxCounts>({ items: 0, ideas: 0, captures: 0 });
  const total = computed(() => counts.value.items + counts.value.ideas + counts.value.captures);

  const section = ref<InboxSection>((loadString("inbox.section") as InboxSection) || "items");
  const scope = ref<ItemsScope>((loadString("inbox.scope") as ItemsScope) || "open");
  const groupBy = ref<ItemsGroupBy>((loadString("inbox.groupBy") as ItemsGroupBy) || "session");
  const kind = ref("");
  /** Admission lane shown in the Open scope ("all" = every lane). */
  const lane = ref<ItemLane | "all">((loadString("inbox.lane") as ItemLane | "all") || "inbox");
  const q = ref("");
  const sourceRef = ref("");

  const items = ref<InboxItem[]>([]);
  const itemsTotal = ref(0);
  const loadingItems = ref(false);
  const busy = ref<Set<string>>(new Set());
  const mutedSources = ref<MutedSource[]>([]);
  const ideas = ref<Idea[]>([]);
  const captures = ref<CaptureAtom[]>([]);
  const loadingVault = ref(false);
  /** Panels open: only then do vault events reload the lists. */
  let viewers = 0;
  let unwatch: (() => void) | null = null;
  let refreshTimer: ReturnType<typeof setTimeout> | null = null;
  let itemsTimer: ReturnType<typeof setTimeout> | null = null;
  /** Item notes Pawn rewrites after our own actions arrive as vault events a
   *  moment later; until then they only echo what the list already shows. */
  let quietUntil = 0;
  const QUIET_MS = 5000;

  /** The latest reversible action, for the Inbox's `z` shortcut. */
  let lastUndo: (() => unknown) | null = null;

  function offerUndo(message: string, undo: () => unknown): void {
    lastUndo = undo;
    undoToast(message, () => {
      if (lastUndo === undo) lastUndo = null;
      return undo() as Promise<unknown>;
    });
  }

  function undoLast(): boolean {
    const undo = lastUndo;
    lastUndo = null;
    if (!undo) return false;
    void undo();
    return true;
  }

  /** Header counts. `vault: false` asks for the item count only (no S3
   *  listings on the server), keeping the last ideas/captures counts. */
  async function refreshCounts(vault = true): Promise<void> {
    try {
      const next = await api().inboxCounts({ vault });
      counts.value = {
        items: next.items,
        lanes: next.lanes ?? counts.value.lanes,
        ideas: next.ideas < 0 ? counts.value.ideas : next.ideas,
        captures: next.captures < 0 ? counts.value.captures : next.captures,
      };
    } catch {
      /* the badge is best effort */
    }
  }

  function setSection(s: InboxSection): void {
    section.value = s;
    saveString("inbox.section", s);
  }

  function setQuery(p: {
    scope?: ItemsScope;
    kind?: string;
    q?: string;
    sourceRef?: string;
    groupBy?: ItemsGroupBy;
    lane?: ItemLane | "all";
  }): void {
    if (p.lane !== undefined) {
      lane.value = p.lane;
      saveString("inbox.lane", p.lane);
    }
    if (p.scope !== undefined) {
      scope.value = p.scope;
      saveString("inbox.scope", p.scope);
    }
    if (p.groupBy !== undefined) {
      groupBy.value = p.groupBy;
      saveString("inbox.groupBy", p.groupBy);
    }
    if (p.kind !== undefined) kind.value = p.kind;
    if (p.q !== undefined) q.value = p.q;
    if (p.sourceRef !== undefined) sourceRef.value = p.sourceRef;
    if (
      p.scope !== undefined ||
      p.kind !== undefined ||
      p.q !== undefined ||
      p.sourceRef !== undefined ||
      p.lane !== undefined
    ) {
      void loadItems();
    }
  }

  async function loadItems(more = false): Promise<void> {
    loadingItems.value = true;
    try {
      const page = await api().listItems({
        statuses: statusesForScope(scope.value),
        kind: kind.value || undefined,
        q: q.value.trim() || undefined,
        source_ref: sourceRef.value || undefined,
        // Lanes split the Open scope; a session filter shows every lane.
        lane: scope.value === "open" && lane.value !== "all" && !sourceRef.value ? lane.value : undefined,
        limit: PAGE_SIZE,
        offset: more ? items.value.length : 0,
      });
      items.value = more ? [...items.value, ...page.items] : page.items;
      itemsTotal.value = page.total;
      if (!more && scope.value === "muted") void loadMutedSources();
    } catch (e) {
      notifyError(e, "Could not load items");
    } finally {
      loadingItems.value = false;
    }
  }

  async function loadMutedSources(): Promise<void> {
    try {
      mutedSources.value = await api().listMutedSources();
    } catch {
      mutedSources.value = [];
    }
  }

  async function loadVault(): Promise<void> {
    loadingVault.value = true;
    try {
      const [i, c] = await Promise.all([api().listIdeas("inbox"), api().listCaptureAtoms("inbox")]);
      ideas.value = i;
      captures.value = c;
    } catch (e) {
      notifyError(e, "Could not load the inbox");
    } finally {
      loadingVault.value = false;
    }
  }

  function refreshAll(): Promise<unknown> {
    return Promise.all([refreshCounts(), viewers ? loadItems() : null, viewers ? loadVault() : null]);
  }

  /** Start watching vault events (call once at app start). */
  function watch(): void {
    if (unwatch) return;
    unwatch = useFilesStore().onKeys(touchesInbox, (keys: string[]) => {
      const onlyItems = keys.length > 0 && keys.every(isItemNoteKey);
      if (!onlyItems) {
        if (refreshTimer) clearTimeout(refreshTimer);
        refreshTimer = setTimeout(() => void refreshAll(), 400);
        return;
      }
      // Item notes mirror the DB: reload items (not ideas/captures), and not
      // while our own triage is still being written back.
      if (Date.now() < quietUntil || busy.value.size > 0) return;
      if (itemsTimer) clearTimeout(itemsTimer);
      itemsTimer = setTimeout(() => {
        if (Date.now() < quietUntil || busy.value.size > 0) return;
        void Promise.all([refreshCounts(false), viewers ? loadItems() : null]);
      }, 1500);
    });
  }

  function touchedByUs(): void {
    quietUntil = Date.now() + QUIET_MS;
  }

  function attach(): void {
    viewers += 1;
    if (viewers === 1) void refreshAll();
  }

  function detach(): void {
    viewers = Math.max(0, viewers - 1);
  }

  function mark(id: string, on: boolean): void {
    const next = new Set(busy.value);
    if (on) next.add(id);
    else next.delete(id);
    busy.value = next;
  }

  /** Triage one item; the row is replaced, or dropped when it leaves the scope. */
  async function act(item: InboxItem, action: ItemAction, arg?: string): Promise<boolean> {
    if (action === "task" && arg === undefined) {
      // Task is a guided decision: a side chat that commits it when you agree.
      const { startTask } = await import("@/lib/actions");
      return Boolean(await startTask(item));
    }
    if (action === "approve" && item.kind === "task_proposal") {
      // A task suggestion: open the guided chat on the original item.
      const target = String(item.payload?.item_id ?? "");
      if (target) {
        const { startTask } = await import("@/lib/actions");
        await startTask({ id: target, text: item.text.replace(/^Make a task of:\s*/, "") });
      }
    }
    if (action === "approve" && item.kind === "voice_unknown" && arg === undefined) {
      const { promptText } = await import("@/lib/dialogs");
      const name = await promptText("Who is it?", String(item.payload?.closest ?? ""), {
        message: item.text,
        label: "Name",
      });
      if (!name) return false;
      arg = name;
    }
    // Drop the row right away when the action surely takes it out of view;
    // put it back where it was if the server refuses.
    const predicted = predictedStatus(item, action);
    const index = items.value.findIndex((it) => it.id === item.id);
    const optimistic = predicted !== null && index >= 0 && !inScope(scope.value, predicted);
    if (optimistic) {
      items.value = items.value.filter((it) => it.id !== item.id);
      itemsTotal.value = Math.max(0, itemsTotal.value - 1);
    }
    mark(item.id, true);
    touchedByUs();
    try {
      const res = await api().itemAction(item.id, action, arg);
      if (action === "mute") offerUndo(res.receipt, () => act(res.item, "unmute"));
      else toast(res.receipt);
      const leftLane =
        scope.value === "open" && lane.value !== "all" && !sourceRef.value && (res.item.lane ?? "inbox") !== lane.value;
      const stays = inScope(scope.value, res.item.status) && !leftLane;
      const present = items.value.some((it) => it.id === item.id);
      if (stays && present) items.value = items.value.map((it) => (it.id === item.id ? res.item : it));
      else if (stays && optimistic) restore(res.item, index);
      else if (!stays && present) {
        items.value = items.value.filter((it) => it.id !== item.id);
        itemsTotal.value = Math.max(0, itemsTotal.value - 1);
      } else if (stays && action === "unmute") void loadItems();
      void refreshCounts(false);
      return true;
    } catch (e) {
      if (optimistic) restore(item, index);
      notifyError(e, `Could not ${action} item`);
      return false;
    } finally {
      touchedByUs();
      mark(item.id, false);
    }
  }

  function restore(item: InboxItem, index: number): void {
    if (items.value.some((it) => it.id === item.id)) return;
    const next = [...items.value];
    next.splice(Math.min(Math.max(index, 0), next.length), 0, item);
    items.value = next;
    itemsTotal.value += 1;
  }

  /** Drop rows locally right away; the next load corrects any mismatch. */
  function removeLocal(ids: string[]): void {
    const gone = new Set(ids);
    const before = items.value.length;
    items.value = items.value.filter((it) => !gone.has(it.id));
    itemsTotal.value = Math.max(0, itemsTotal.value - (before - items.value.length));
  }

  /** One reversible action on many items (mute background, multi-select). */
  async function bulk(ids: string[], action: ItemBulkAction, arg?: string): Promise<boolean> {
    if (!ids.length) return false;
    const local = action !== "unmute" && scope.value === "open";
    if (local) removeLocal(ids);
    touchedByUs();
    try {
      const res = await api().bulkItems(ids, action, arg);
      const verbs: Partial<Record<ItemBulkAction, string>> = {
        file: "Kept",
        unmute: "Unmuted",
        mute: "Muted",
        check: `Checking on ${arg ?? "the next working day"}:`,
        done: "Done:",
        reopen: "Reopened",
        promote: "Moved to your inbox:",
        remind: "Reminding you of",
        not_mine: "Moved to the ledger:",
        later: `Back on ${arg ?? "a later day"}:`,
        ignore: "Never again:",
      };
      const verb = verbs[action] ?? "Updated";
      const message = `${verb} ${res.count} item(s).`;
      if (action === "mute") offerUndo(message, () => bulk(ids, "unmute"));
      else toast(message);
      return true;
    } catch (e) {
      notifyError(e, `Could not ${action} items`);
      if (local) void loadItems(); // put back what was dropped
      return false;
    } finally {
      touchedByUs();
      await Promise.all([local ? null : loadItems(), refreshCounts(false)]);
    }
  }

  /** Mute a whole source: its items, observations and orphaned subjects. */
  async function muteSource(sourceKind: string, sourceRef: string, label = sourceRef): Promise<boolean> {
    removeLocal(items.value.filter((it) => it.source_kind === sourceKind && it.source_ref === sourceRef).map((it) => it.id));
    try {
      const res = await api().muteSource(sourceKind, sourceRef);
      offerUndo(`Muted ${label}: ${res.source.items} item(s).`, () => unmuteSource(sourceKind, sourceRef, label));
      return true;
    } catch (e) {
      notifyError(e, "Could not mute the source");
      return false;
    } finally {
      await Promise.all([loadItems(), refreshCounts()]);
    }
  }

  async function unmuteSource(sourceKind: string, sourceRef: string, label = sourceRef): Promise<boolean> {
    try {
      await api().unmuteSource(sourceKind, sourceRef);
      toast(`Unmuted ${label}.`);
      return true;
    } catch (e) {
      notifyError(e, "Could not unmute the source");
      return false;
    } finally {
      await Promise.all([loadItems(), refreshCounts(), loadMutedSources()]);
    }
  }

  async function deleteMany(ids: string[]): Promise<void> {
    try {
      const res = await api().deleteItems({ ids });
      toast(`Deleted ${res.deleted} item(s).`);
    } catch (e) {
      notifyError(e, "Could not delete items");
    }
    await Promise.all([loadItems(), refreshCounts()]);
  }

  /** "Bankruptcy": expire open items created before *day* (YYYY-MM-DD), with Undo. */
  async function expireBefore(day: string): Promise<void> {
    touchedByUs();
    try {
      const res = await api().expireItems(day);
      if (res.count) offerUndo(`Expired ${res.count} item(s) older than ${day}.`, () => bulk(res.ids, "reopen"));
      else toast(`Nothing open from before ${day}.`);
    } catch (e) {
      notifyError(e, "Could not expire items");
    }
    await Promise.all([loadItems(), refreshCounts(false)]);
  }

  async function deleteAllOpen(): Promise<void> {
    try {
      const res = await api().deleteItems({ all_open: true, kind: kind.value || undefined, q: q.value || undefined });
      toast(`Deleted ${res.deleted} item(s).`);
    } catch (e) {
      notifyError(e, "Could not delete items");
    }
    await Promise.all([loadItems(), refreshCounts()]);
  }

  async function ideaAction(idea: Idea, action: IdeaActionKind, title?: string): Promise<string | null> {
    mark(idea.path, true);
    try {
      const res = await api().ideaAction(idea.path, action, title);
      toast(res.receipt);
      ideas.value = ideas.value.filter((i) => i.path !== idea.path);
      void refreshCounts();
      return res.written;
    } catch (e) {
      notifyError(e, "Could not update the idea");
      return null;
    } finally {
      mark(idea.path, false);
    }
  }

  async function captureIdea(line: string): Promise<boolean> {
    try {
      toast(await api().captureIdea(line));
      await Promise.all([loadVault(), refreshCounts()]);
      return true;
    } catch (e) {
      notifyError(e, "Could not capture the idea");
      return false;
    }
  }

  async function fileCapture(body: CaptureFileBody): Promise<boolean> {
    mark(body.path, true);
    try {
      await api().fileCapture(body);
      toast(body.ignore ? "Ignored." : "Filed.");
      captures.value = captures.value.filter((c) => c.path !== body.path);
      void refreshCounts();
      return true;
    } catch (e) {
      notifyError(e, body.ignore ? "Could not ignore the capture" : "Could not file the capture");
      return false;
    } finally {
      mark(body.path, false);
    }
  }

  return {
    counts,
    lane,
    total,
    section,
    scope,
    groupBy,
    kind,
    q,
    sourceRef,
    items,
    itemsTotal,
    loadingItems,
    busy,
    mutedSources,
    ideas,
    captures,
    loadingVault,
    refreshCounts,
    setSection,
    setQuery,
    loadItems,
    loadVault,
    watch,
    attach,
    detach,
    act,
    bulk,
    muteSource,
    unmuteSource,
    loadMutedSources,
    undoLast,
    deleteMany,
    deleteAllOpen,
    expireBefore,
    ideaAction,
    captureIdea,
    fileCapture,
  };
});
