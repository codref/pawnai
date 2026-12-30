<script setup lang="ts">
// The Inbox tool tab: coworker items (filters, grouping, triage, bulk delete),
// idea notes (Keep / Goal / Task / Drop, quick capture) and research capture
// atoms (File / Ignore). Every item card is a right-click target, so Ask about
// this, annotations and Copy work on items like anywhere else.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, type CaptureAtom, type CaptureCollection, type Idea, type InboxItem, type ItemAction, type ItemLane } from "@/api";
import { useInboxStore, type InboxSection } from "@/stores/inbox";
import { useTabsStore } from "@/stores/tabs";
import { inboxRoute, openBrainmap, openFile, openInbox, openSession } from "@/router";
import { confirmAction, promptText } from "@/lib/dialogs";
import { fullTime, relativeTime } from "@/lib/time";
import { vTarget, type LocalAction, type Target } from "@/lib/targets";
import {
  ITEM_KINDS,
  groupByDay,
  groupBySource,
  isMuted,
  kindTone,
  kindLabel,
  nextWorkingDay,
  splitTop,
  verbsFor,
  type Group,
  type ItemsScope,
} from "@/lib/inbox";
import AnnotationLayer from "@/components/AnnotationLayer.vue";
import StatusBadge from "@/components/StatusBadge.vue";
import ItemCard from "@/components/ItemCard.vue";
import { useBoardsStore } from "@/stores/boards";
import SegmentedControl from "@/components/SegmentedControl.vue";
import InboxBoard from "@/components/inbox/InboxBoard.vue";
import { useInboxBoardStore, type InboxView } from "@/stores/inboxBoard";
import type { SegmentOption } from "@/lib/segment";

const props = defineProps<{ tabId: string }>();
const inbox = useInboxStore();
const boards = useBoardsStore();
const tabs = useTabsStore();
const boardView = useInboxBoardStore();
const viewOptions: SegmentOption<InboxView>[] = [
  { value: "board", label: "Board", icon: "view_kanban" },
  { value: "list", label: "List", icon: "view_list" },
];
const onBoard = computed(() => inbox.section === "items" && boardView.view === "board");

/** From the board's lane links: the list, open scope, that lane. */
function openLane(lane: ItemLane): void {
  boardView.setView("list");
  inbox.setQuery({ scope: "open", lane, sourceRef: "" });
}

const BOARD_SHORTCUTS = [
  ["j / k", "next / previous"],
  ["1", "today"],
  ["2", "this week (next working day)"],
  ["3", "watch (comes back later)"],
  ["4", "done"],
  ["5", "keep"],
  ["m", "not important"],
  ["#", "delete"],
  ["z", "undo"],
];

const SECTIONS: { id: InboxSection; label: string; icon: string }[] = [
  { id: "items", label: "Items", icon: "checklist" },
  { id: "ideas", label: "Ideas", icon: "lightbulb" },
  { id: "captures", label: "Captures", icon: "travel_explore" },
];
const SCOPES: { id: ItemsScope; label: string }[] = [
  { id: "open", label: "Open" },
  { id: "closed", label: "Closed" },
  { id: "muted", label: "Muted" },
  { id: "expired", label: "Expired" },
  { id: "all", label: "All" },
];

const sectionOptions = computed<SegmentOption<InboxSection>[]>(() =>
  SECTIONS.map((s) => ({ value: s.id, label: s.label, icon: s.icon, count: sectionCount(s.id) })),
);
const scopeOptions: SegmentOption<ItemsScope>[] = SCOPES.map((s) => ({ value: s.id, label: s.label }));
/** Admission lanes (Open scope only): what asks for a decision comes first. */
const LANES: { id: ItemLane | "all"; label: string; icon: string; hint: string }[] = [
  { id: "inbox", label: "For you", icon: "person", hint: "Yours to act on" },
  { id: "approvals", label: "Approvals", icon: "task_alt", hint: "Proposals waiting for yes or no" },
  { id: "watch", label: "Watch", icon: "visibility", hint: "Someone else's item that touches you" },
  { id: "ledger", label: "Ledger", icon: "menu_book", hint: "On record, no decision needed" },
  { id: "feed", label: "Feed", icon: "rss_feed", hint: "Pulse alerts" },
  { id: "fold", label: "Below the fold", icon: "unfold_more", hint: "Would be yours, but today's budget was used" },
  { id: "all", label: "All lanes", icon: "layers", hint: "Every lane" },
];
/** Lane pills worth showing: "Below the fold" only when something is there. */
const shownLanes = computed(() => LANES.filter((l) => l.id !== "fold" || (laneCount("fold") ?? 0) > 0 || inbox.lane === "fold"));
function laneCount(id: ItemLane | "all"): number | null {
  const lanes = inbox.counts.lanes;
  if (!lanes) return null;
  if (id === "all") return Object.values(lanes).reduce((a, b) => a + (b ?? 0), 0);
  return lanes[id] ?? 0;
}

const search = ref(inbox.q);
const selected = ref<Set<string>>(new Set());
const scroller = ref<HTMLElement | null>(null);

onMounted(() => inbox.attach());
onBeforeUnmount(() => inbox.detach());

watch(
  () => inbox.total,
  (n) => tabs.setStatus(props.tabId, { title: n ? `Inbox (${n})` : "Inbox" }),
  { immediate: true },
);

// ── items ────────────────────────────────────────────────────────────────

const groups = computed<Group<InboxItem>[]>(() =>
  inbox.groupBy === "session" ? groupBySource(inbox.items) : groupByDay(inbox.items, (i) => i.created_at),
);
interface ViewGroup extends Group<InboxItem> {
  sourceKind: string;
  sourceRef: string;
  /** Shown first; the rest fold into Background while triaging open items. */
  top: InboxItem[];
  background: InboxItem[];
  sourceMuted: boolean;
}

const folding = computed(() => inbox.groupBy === "session" && inbox.scope === "open");
const expanded = ref<Set<string>>(new Set());

const viewGroups = computed<ViewGroup[]>(() =>
  groups.value.map((g) => {
    const first = g.rows[0];
    const split = folding.value ? splitTop(g.rows) : { top: g.rows, background: [] as InboxItem[] };
    return {
      ...g,
      sourceKind: first?.source_kind ?? "",
      sourceRef: first?.source_ref ?? "",
      ...split,
      sourceMuted: inbox.mutedSources.some(
        (m) => m.source_kind === first?.source_kind && m.source_ref === first?.source_ref,
      ),
    };
  }),
);

function shownRows(g: ViewGroup): InboxItem[] {
  return expanded.value.has(g.key) ? [...g.top, ...g.background] : g.top;
}

function toggleBackground(g: ViewGroup): void {
  const next = new Set(expanded.value);
  if (next.has(g.key)) next.delete(g.key);
  else next.add(g.key);
  expanded.value = next;
}

/** Cards on screen, in order: what j/k walk through. */
const visible = computed(() => viewGroups.value.flatMap(shownRows));

async function muteBackground(g: ViewGroup): Promise<void> {
  await inbox.bulk(
    g.background.map((i) => i.id),
    "mute",
  );
}

async function muteSourceOf(g: ViewGroup): Promise<void> {
  if (g.sourceRef) await inbox.muteSource(g.sourceKind, g.sourceRef, g.label);
}

async function deleteGroup(g: ViewGroup): Promise<void> {
  const ok = await confirmAction(
    "Delete all from this source",
    `Delete the ${g.rows.length} loaded item(s) from “${g.label}”? Their fingerprints are suppressed and they count as wrong extractions. Mute session keeps them quietly instead.`,
    "Delete all",
  );
  if (ok) await inbox.deleteMany(g.rows.map((i) => i.id));
}

async function bulkSelected(action: "file" | "mute" | "unmute" | "check"): Promise<void> {
  const ids = selectedIds.value;
  if (!ids.length) return;
  selected.value = new Set();
  await inbox.bulk(ids, action, action === "check" ? nextWorkingDay() : undefined);
}

// ── the item a link points at (`?item=`) ─────────────────────────────────

const linked = ref<InboxItem | null>(null);
const linkedGone = ref(false);

async function loadLinked(): Promise<void> {
  const id = inboxRoute.item;
  if (linked.value?.id !== id) linked.value = null;
  linkedGone.value = false;
  if (!id) return;
  try {
    const item = await api().getItem(id);
    if (inboxRoute.item === id) linked.value = item;
  } catch {
    if (inboxRoute.item === id) linkedGone.value = true;
  }
}
watch(() => inboxRoute.item, () => void loadLinked(), { immediate: true });

async function runLinked(item: InboxItem, action: ItemAction, arg?: string): Promise<void> {
  await run(item, action, arg);
  await loadLinked();
}

// ── keyboard ─────────────────────────────────────────────────────────────

const root = ref<HTMLElement | null>(null);
const cursor = ref("");

function focusCard(id: string): void {
  cursor.value = id;
  itemRoot(id)?.scrollIntoView({ block: "nearest" });
}

/** Move the cursor off an item that is about to leave the list. */
function stepPast(rows: InboxItem[], idx: number): void {
  const next = rows[idx + 1] ?? rows[idx - 1];
  cursor.value = next ? next.id : "";
}

function onKey(e: KeyboardEvent): void {
  if (inbox.section !== "items" || onBoard.value || e.ctrlKey || e.metaKey || e.altKey) return;
  const el = e.target as HTMLElement | null;
  if (el?.closest("input, textarea, select, [contenteditable='true']")) return;
  const rows = visible.value;
  let idx = rows.findIndex((r) => r.id === cursor.value);
  const item = idx >= 0 ? rows[idx] : null;
  const move = (d: number) => {
    if (!rows.length) return;
    idx = idx < 0 ? (d > 0 ? 0 : rows.length - 1) : Math.max(0, Math.min(rows.length - 1, idx + d));
    focusCard(rows[idx].id);
  };
  switch (e.key) {
    case "j":
    case "ArrowDown":
      move(1);
      break;
    case "k":
    case "ArrowUp":
      move(-1);
      break;
    case "c":
      if (!item || !verbsFor(item).some((v) => v.action === "check")) return;
      stepPast(rows, idx);
      void run(item, "check");
      break;
    case "e":
      if (!item || !verbsFor(item).some((v) => v.action === "file")) return;
      stepPast(rows, idx);
      void run(item, "file");
      break;
    case "m":
      if (!item) return;
      if (!isMuted(item)) stepPast(rows, idx);
      void run(item, isMuted(item) ? "unmute" : "mute");
      break;
    case "M": {
      if (!item?.source_ref) return;
      const g = viewGroups.value.find((v) => v.rows.includes(item));
      const after = rows.find((r, i) => i > idx && r.source_ref !== item.source_ref);
      cursor.value = after?.id ?? "";
      if (g) void muteSourceOf(g);
      break;
    }
    case "t":
      if (!item || !verbsFor(item).some((v) => v.action === "task")) return;
      void run(item, "task");
      break;
    case "#":
    case "Delete":
      if (!item) return;
      void run(item, "delete");
      break;
    case "x":
    case " ":
      if (!item) return;
      toggle(item.id, !selected.value.has(item.id));
      break;
    case "b": {
      const g = item ? viewGroups.value.find((v) => v.rows.includes(item)) : null;
      if (!g || !g.background.length) return;
      toggleBackground(g);
      break;
    }
    case "o":
      if (item?.source_kind !== "session" || !item.source_ref) return;
      openSession(item.source_ref, {}, "items");
      break;
    case "z":
      if (!inbox.undoLast()) return;
      break;
    default:
      return;
  }
  e.preventDefault();
}

const SHORTCUTS = [
  ["j / k", "next / previous"],
  ["c", "check on the next working day"],
  ["e", "keep"],
  ["m", "mute (again: unmute)"],
  ["M", "mute the whole session"],
  ["t", "task (guided chat)"],
  ["#", "delete"],
  ["x", "select"],
  ["b", "show / hide background"],
  ["o", "open session"],
  ["z", "undo"],
];

onMounted(() => root.value?.focus({ preventScroll: true }));

const itemIds = computed(() => inbox.items.map((i) => i.id));
const selectedIds = computed(() => itemIds.value.filter((id) => selected.value.has(id)));
const allSelected = computed(() => inbox.items.length > 0 && selectedIds.value.length === inbox.items.length);

function toggle(id: string, on: boolean): void {
  const next = new Set(selected.value);
  if (on) next.add(id);
  else next.delete(id);
  selected.value = next;
}

function toggleAll(on: boolean): void {
  selected.value = on ? new Set(itemIds.value) : new Set();
}

watch(itemIds, (ids) => {
  const keep = new Set(ids);
  if ([...selected.value].some((id) => !keep.has(id))) {
    selected.value = new Set([...selected.value].filter((id) => keep.has(id)));
  }
});

function applySearch(): void {
  if (search.value !== inbox.q) inbox.setQuery({ q: search.value });
}

function isoDay(offsetDays: number): string {
  const d = new Date();
  d.setDate(d.getDate() + offsetDays);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

async function run(item: InboxItem, action: ItemAction, arg?: string): Promise<void> {
  if (action === "delete") {
    const ok = await confirmAction("Delete item", `Delete “${excerpt(item.text, 80)}”? Its fingerprint is suppressed.`);
    if (!ok) return;
  }
  if (action === "check" && arg === undefined) arg = nextWorkingDay();
  await inbox.act(item, action, arg);
}

async function deleteSelected(): Promise<void> {
  const ids = selectedIds.value;
  if (!ids.length) return;
  if (!(await confirmAction("Delete items", `Delete ${ids.length} selected item(s)?`))) return;
  await inbox.deleteMany(ids);
  selected.value = new Set();
}

async function expireOlder(): Promise<void> {
  const d = new Date();
  d.setDate(d.getDate() - 3);
  const pad = (n: number) => String(n).padStart(2, "0");
  const fallback = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const day = await promptText("Expire older items", fallback, {
    message:
      "Open items created before this day (YYYY-MM-DD) become Expired. Nothing is deleted or labelled, and Undo brings them back.",
    label: "Created before",
  });
  if (!day) return;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) {
    await confirmAction("Expire older items", `“${day}” is not a YYYY-MM-DD date.`, "OK");
    return;
  }
  await inbox.expireBefore(day);
}

async function deleteAllOpen(): Promise<void> {
  const what = inbox.kind ? `open ${kindLabel(inbox.kind)} items` : "open items";
  if (!(await confirmAction("Delete all", `Delete all ${what}${inbox.q ? ` matching “${inbox.q}”` : ""}?`, "Delete all")))
    return;
  await inbox.deleteAllOpen();
}

function excerpt(text: string, n = 60): string {
  const one = text.replace(/\s+/g, " ").trim();
  return one.length > n ? one.slice(0, n - 1) + "…" : one;
}

/** Where an unknown voice speaks, to hear it before naming it. */
function voiceSamples(item: InboxItem): { session_id: string; start: number; text: string }[] {
  const raw = item.kind === "voice_unknown" ? item.payload?.samples : null;
  return Array.isArray(raw) ? raw : [];
}

function itemLocal(item: InboxItem): LocalAction[] {
  const out: LocalAction[] = verbsFor(item)
    .filter((v) => v.action !== "later")
    .map((v) => ({ label: v.label, icon: v.icon, danger: v.danger, run: () => run(item, v.action) }));
  if (!isProposal(item)) {
    out.splice(3, 0, { label: "Later (tomorrow)", icon: "snooze", run: () => run(item, "later", isoDay(1)) });
  }
  if (item.lane === "watch" && ["new", "notified", "snoozed"].includes(item.status)) {
    out.unshift(
      { label: "Remind me on its due date", icon: "alarm", run: () => run(item, "remind") },
      { label: "Track as subject", icon: "track_changes", run: () => run(item, "track") },
      { label: "Not my concern", icon: "do_not_disturb_on", run: () => run(item, "not_mine") },
    );
  }
  if (item.source_kind === "session" && item.source_ref) {
    const sessionId = item.source_ref;
    out.push({
      label: "Open session",
      icon: "graphic_eq",
      run: () => {
        openSession(sessionId, {}, "items");
      },
    });
  }
  for (const s of voiceSamples(item)) {
    out.push({
      label: `Listen: “${excerpt(s.text, 32)}”`,
      icon: "hearing",
      run: () => openSession(s.session_id, {}, undefined, s.start),
    });
  }
  if (item.note_key) out.push({ label: "Open note", icon: "description", run: () => openFile(item.note_key!, { pin: true }) });
  out.push({ label: "Show web", icon: "hub", run: () => openBrainmap("items", `item:${item.id}`) });
  out.push({ label: "Send to a board…", icon: "move_to_inbox", run: () => boards.openPicker({ ids: [`item:${item.id}`] }) });
  if (item.source_ref) {
    out.push({
      label: "Show items from this source",
      icon: "filter_alt",
      run: () => inbox.setQuery({ sourceRef: item.source_ref, scope: "all" }),
    });
  }
  return out;
}

function isProposal(item: InboxItem): boolean {
  return verbsFor(item)[0]?.action === "approve";
}

function itemTarget(item: InboxItem): Target {
  return { kind: "item", ref: item.id, label: excerpt(item.text, 40), text: item.text, local: itemLocal(item) };
}

function itemRoot(id: string): HTMLElement | null {
  return scroller.value?.querySelector<HTMLElement>(`[data-item="${CSS.escape(id)}"]`) ?? null;
}

// ── ideas ────────────────────────────────────────────────────────────────

const ideaLine = ref("");
async function capture(): Promise<void> {
  const line = ideaLine.value.trim();
  if (line && (await inbox.captureIdea(line))) ideaLine.value = "";
}

async function ideaGoal(idea: Idea): Promise<void> {
  const name = await promptText("Park as a goal thread", idea.title, {
    message: "Adds a Parked thread to Goals.md that links this idea.",
    label: "Thread name",
  });
  if (name) await inbox.ideaAction(idea, "goal", name);
}

async function ideaTask(idea: Idea): Promise<void> {
  const written = await inbox.ideaAction(idea, "task");
  if (written) openFile(written);
}

// ── captures ─────────────────────────────────────────────────────────────

const filing = ref<CaptureAtom | null>(null);
const fileForm = ref({ collection: "", entity: "", tags: "" });
const collections = ref<CaptureCollection[]>([]);
const collectionOptions = computed(() => collections.value.map((c) => c.id));

async function openFiling(c: CaptureAtom): Promise<void> {
  filing.value = c;
  fileForm.value = { collection: c.collection, entity: c.entity, tags: "" };
  if (!collections.value.length) {
    try {
      collections.value = await api().listCaptureCollections();
    } catch {
      collections.value = [];
    }
  }
}

async function submitFiling(): Promise<void> {
  const c = filing.value;
  if (!c) return;
  const ok = await inbox.fileCapture({
    path: c.path,
    collection: fileForm.value.collection.trim(),
    entity: fileForm.value.entity.trim(),
    tags: fileForm.value.tags
      .split(",")
      .map((t) => t.trim())
      .filter(Boolean),
  });
  if (ok) filing.value = null;
}

async function ignoreCapture(c: CaptureAtom): Promise<void> {
  await inbox.fileCapture({ path: c.path, ignore: true });
}

function captureType(c: CaptureAtom): string {
  const t = c.type || c.snippet_kind || "capture";
  return t.replace(/_/g, " ").replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function fileTarget(path: string, label: string, text: string): Target {
  return { kind: "file", ref: path, label, text };
}

const sectionCount = (s: InboxSection) =>
  s === "items" ? inbox.counts.items : s === "ideas" ? inbox.counts.ideas : inbox.counts.captures;
</script>

<template>
  <div ref="root" class="column no-wrap full-height inbox" tabindex="-1" @keydown="onKey">
    <div class="row items-center no-wrap q-px-md q-py-sm border-b q-gutter-x-xs">
      <SegmentedControl
        :model-value="inbox.section"
        :options="sectionOptions"
        aria-label="Inbox section"
        @update:model-value="inbox.setSection"
      />
      <SegmentedControl
        v-if="inbox.section === 'items'"
        :model-value="boardView.view"
        :options="viewOptions"
        size="sm"
        aria-label="Inbox view"
        class="q-ml-sm"
        @update:model-value="(v: InboxView) => boardView.setView(v)"
      />
      <q-space />
      <q-btn v-if="inbox.section === 'items'" flat dense round icon="keyboard" aria-label="Keyboard shortcuts">
        <q-tooltip anchor="bottom right" self="top right">
          <div v-for="[k, what] in onBoard ? BOARD_SHORTCUTS : SHORTCUTS" :key="k" class="row no-wrap q-gutter-x-sm">
            <kbd class="kbd">{{ k }}</kbd><span>{{ what }}</span>
          </div>
        </q-tooltip>
      </q-btn>
      <q-btn
        flat
        dense
        round
        icon="refresh"
        aria-label="Refresh"
        :loading="inbox.loadingItems || inbox.loadingVault || boardView.loading"
        @click="onBoard ? boardView.load() : inbox.section === 'items' ? inbox.loadItems() : inbox.loadVault()"
      />
    </div>

    <!-- ── The item a notification linked to ───────────────────────────── -->
    <section v-if="linked || linkedGone" class="linked border-b q-px-md q-py-sm" aria-label="Linked item">
      <div class="row items-center no-wrap text-caption text-muted q-mb-xs">
        <q-icon name="link" size="16px" class="q-mr-xs" />
        {{ linked ? "From your notification" : "This item no longer exists." }}
        <q-space />
        <q-btn flat dense round size="sm" icon="close" aria-label="Close linked item" @click="openInbox({}, '')" />
      </div>
      <ItemCard
        v-if="linked"
        :item="linked"
        :checkbox="false"
        :busy="inbox.busy.has(linked.id)"
        :source-link="Boolean(linked.source_ref)"
        :target="itemTarget(linked)"
        @action="(action, arg) => linked && runLinked(linked, action, arg)"
        @filter-source="linked && inbox.setQuery({ sourceRef: linked.source_ref, scope: 'all' })"
      />
    </section>

    <!-- ── Board (default Items view) ──────────────────────────────────── -->
    <InboxBoard v-if="onBoard" class="col" :target-for="itemTarget" @open-lane="openLane" />

    <!-- ── Items ───────────────────────────────────────────────────────── -->
    <template v-else-if="inbox.section === 'items'">
      <div class="q-px-md q-pt-sm q-pb-xs column q-gutter-y-xs border-b">
        <div class="row items-center no-wrap q-gutter-x-xs">
          <SegmentedControl
            :model-value="inbox.scope"
            :options="scopeOptions"
            size="sm"
            aria-label="Item status"
            @update:model-value="(v: ItemsScope) => inbox.setQuery({ scope: v })"
          />
          <q-input
            v-model="search"
            dense
            outlined
            clearable
            debounce="350"
            placeholder="Search items…"
            class="col"
            @update:model-value="applySearch"
            @keydown.enter="applySearch"
          >
            <template #prepend><q-icon name="search" size="18px" /></template>
          </q-input>
          <q-select
            :model-value="inbox.groupBy"
            dense
            outlined
            emit-value
            map-options
            options-dense
            style="min-width: 120px"
            :options="[
              { label: 'By date', value: 'day' },
              { label: 'By source', value: 'session' },
            ]"
            @update:model-value="(v) => inbox.setQuery({ groupBy: v })"
          />
        </div>
        <div v-if="inbox.scope === 'open' && !inbox.sourceRef" class="row items-center q-gutter-xs" role="group" aria-label="Lane">
          <button
            v-for="l in shownLanes"
            :key="l.id"
            type="button"
            class="pawn-pill lane-pill"
            :class="{ active: inbox.lane === l.id }"
            :aria-pressed="inbox.lane === l.id"
            :title="l.hint"
            @click="inbox.setQuery({ lane: l.id })"
          >
            <q-icon :name="l.icon" size="14px" class="q-mr-xs" />{{ l.label }}
            <span v-if="laneCount(l.id) !== null" class="lane-count">{{ laneCount(l.id) }}</span>
          </button>
        </div>
        <div class="row items-center q-gutter-xs">
          <button
            type="button"
            class="pawn-pill"
            :class="{ active: inbox.kind === '' }"
            :aria-pressed="inbox.kind === ''"
            @click="inbox.setQuery({ kind: '' })"
          >
            All kinds
          </button>
          <button
            v-for="k in ITEM_KINDS"
            :key="k"
            type="button"
            class="pawn-pill kind-pill"
            :class="{ active: inbox.kind === k }"
            :style="{ '--kind': kindTone(k) }"
            :aria-pressed="inbox.kind === k"
            @click="inbox.setQuery({ kind: inbox.kind === k ? '' : k })"
          >
            <span class="kind-dot" />{{ kindLabel(k) }}
          </button>
        </div>
        <div v-if="inbox.sourceRef" class="row items-center text-caption">
          <q-icon name="filter_alt" size="16px" class="q-mr-xs" />
          Filtered: {{ inbox.sourceRef }}
          <q-btn flat dense no-caps size="sm" label="Clear" class="q-ml-xs" @click="inbox.setQuery({ sourceRef: '' })" />
        </div>
        <div class="row items-center text-caption text-muted">
          <q-checkbox
            dense
            size="sm"
            :model-value="allSelected"
            :disable="!inbox.items.length"
            @update:model-value="toggleAll"
          />
          <span class="q-ml-xs">
            {{ selectedIds.length ? `${selectedIds.length} selected` : `${inbox.items.length} of ${inbox.itemsTotal}` }}
          </span>
          <template v-if="selectedIds.length">
            <q-btn
              flat
              dense
              no-caps
              size="sm"
              icon="move_to_inbox"
              label="To board"
              class="q-ml-sm"
              @click="boards.openPicker({ ids: selectedIds.map((i) => `item:${i}`) })"
            >
              <q-tooltip>Send the selected items to a board</q-tooltip>
            </q-btn>
            <q-btn
              v-if="inbox.scope !== 'muted'"
              flat
              dense
              no-caps
              size="sm"
              icon="event_available"
              label="Check"
              class="q-ml-sm"
              @click="bulkSelected('check')"
            >
              <q-tooltip>On the Day checklist of {{ nextWorkingDay() }}</q-tooltip>
            </q-btn>
            <q-btn
              v-if="inbox.scope !== 'muted'"
              flat
              dense
              no-caps
              size="sm"
              icon="inventory_2"
              label="Keep"
              @click="bulkSelected('file')"
            />
            <q-btn
              v-if="inbox.scope !== 'muted'"
              flat
              dense
              no-caps
              size="sm"
              icon="volume_off"
              label="Mute"
              @click="bulkSelected('mute')"
            />
            <q-btn
              v-else
              flat
              dense
              no-caps
              size="sm"
              icon="volume_up"
              label="Unmute"
              class="q-ml-sm"
              @click="bulkSelected('unmute')"
            />
            <q-btn
              flat
              dense
              no-caps
              size="sm"
              color="negative"
              icon="delete"
              label="Delete"
              @click="deleteSelected"
            />
          </template>
          <q-space />
          <q-btn
            v-if="inbox.scope === 'open' && inbox.itemsTotal"
            flat
            dense
            no-caps
            size="sm"
            icon="hourglass_bottom"
            label="Expire older…"
            @click="expireOlder"
          >
            <q-tooltip>Expire open items created before a day (Undo brings them back)</q-tooltip>
          </q-btn>
          <q-btn
            v-if="inbox.scope === 'open' && inbox.itemsTotal"
            flat
            dense
            no-caps
            size="sm"
            icon="delete_sweep"
            label="Delete all open"
            @click="deleteAllOpen"
          />
        </div>
      </div>

      <div ref="scroller" class="col scroll q-px-md q-py-sm">
        <div class="list">
          <AnnotationLayer
            v-if="itemIds.length"
            kind="item"
            mode="inline"
            :refs="itemIds"
            :root-for="itemRoot"
          />
          <div v-if="!inbox.items.length && !inbox.loadingItems" class="text-center text-muted q-mt-xl">
            <q-icon name="inbox" size="40px" />
            <div class="q-mt-sm">Nothing here. Items appear after diarized sessions when the coworker is on.</div>
          </div>
          <template v-for="g in viewGroups" :key="g.key">
            <div class="group-head row items-center no-wrap q-mt-sm q-mb-xs">
              <div class="group-label text-caption text-muted ellipsis col" :title="g.sourceRef || g.label">
                {{ g.label }} · {{ g.rows.length }}
              </div>
              <template v-if="inbox.groupBy === 'session' && g.sourceRef">
                <q-btn
                  v-if="g.background.length"
                  flat
                  dense
                  no-caps
                  size="sm"
                  icon="filter_list"
                  :label="`Keep top ${g.top.length}`"
                  @click="muteBackground(g)"
                >
                  <q-tooltip>Mute the {{ g.background.length }} background item(s); the top ones stay open</q-tooltip>
                </q-btn>
                <q-btn
                  v-if="g.sourceMuted"
                  flat
                  dense
                  no-caps
                  size="sm"
                  icon="volume_up"
                  label="Unmute session"
                  @click="inbox.unmuteSource(g.sourceKind, g.sourceRef, g.label)"
                />
                <q-btn
                  v-else-if="inbox.scope !== 'muted'"
                  flat
                  dense
                  no-caps
                  size="sm"
                  icon="volume_off"
                  label="Mute session"
                  @click="muteSourceOf(g)"
                >
                  <q-tooltip>
                    Not important: its items, observations and orphaned subjects leave the inbox and boards. Undo or
                    unmute any time.
                  </q-tooltip>
                </q-btn>
                <q-btn flat dense round size="sm" icon="more_vert" aria-label="More for this source">
                  <q-menu anchor="bottom right" self="top right">
                    <q-list dense style="min-width: 200px">
                      <q-item
                        v-if="g.sourceKind === 'session'"
                        v-close-popup
                        clickable
                        @click="openSession(g.sourceRef, {}, 'items')"
                      >
                        <q-item-section avatar><q-icon name="graphic_eq" size="18px" /></q-item-section>
                        <q-item-section>Open session</q-item-section>
                      </q-item>
                      <q-item v-close-popup clickable @click="inbox.setQuery({ sourceRef: g.sourceRef, scope: 'all' })">
                        <q-item-section avatar><q-icon name="filter_alt" size="18px" /></q-item-section>
                        <q-item-section>Every item from this source</q-item-section>
                      </q-item>
                      <q-separator />
                      <q-item v-close-popup clickable class="text-negative" @click="deleteGroup(g)">
                        <q-item-section avatar><q-icon name="delete_sweep" size="18px" /></q-item-section>
                        <q-item-section>Delete all from this source</q-item-section>
                      </q-item>
                    </q-list>
                  </q-menu>
                </q-btn>
              </template>
            </div>
            <ItemCard
              v-for="item in shownRows(g)"
              :key="item.id"
              :item="item"
              :selected="selected.has(item.id)"
              :drag-ids="selected.has(item.id) ? selectedIds : null"
              :focused="cursor === item.id"
              :busy="inbox.busy.has(item.id)"
              :source-link="inbox.groupBy !== 'session' && Boolean(item.source_ref)"
              :target="itemTarget(item)"
              @click="cursor = item.id"
              @toggle="(on) => toggle(item.id, on)"
              @action="(action, arg) => run(item, action, arg)"
              @filter-source="inbox.setQuery({ sourceRef: item.source_ref, scope: 'all' })"
            />
            <div v-if="g.background.length" class="background-row row items-center q-mb-sm text-caption text-muted">
              <q-btn
                flat
                dense
                no-caps
                size="sm"
                :icon="expanded.has(g.key) ? 'expand_less' : 'expand_more'"
                :label="expanded.has(g.key) ? 'Hide background' : `Background (${g.background.length})`"
                @click="toggleBackground(g)"
              />
              <q-space />
              <q-btn flat dense no-caps size="sm" icon="volume_off" label="Mute background" @click="muteBackground(g)" />
            </div>
          </template>
          <div v-if="inbox.items.length < inbox.itemsTotal" class="text-center q-my-md">
            <q-btn flat no-caps label="Load more" :loading="inbox.loadingItems" @click="inbox.loadItems(true)" />
          </div>
        </div>
      </div>
    </template>

    <!-- ── Ideas ───────────────────────────────────────────────────────── -->
    <template v-else-if="inbox.section === 'ideas'">
      <div class="q-px-md q-py-sm border-b">
        <q-input v-model="ideaLine" dense outlined placeholder="Capture an idea (one line)…" @keydown.enter="capture">
          <template #prepend><q-icon name="lightbulb" size="18px" /></template>
          <template #append>
            <q-btn flat dense round icon="add" aria-label="Save idea" :disable="!ideaLine.trim()" @click="capture" />
          </template>
        </q-input>
      </div>
      <div class="col scroll q-px-md q-py-sm">
        <div v-if="!inbox.ideas.length && !inbox.loadingVault" class="text-center text-muted q-mt-xl">
          <q-icon name="lightbulb" size="40px" />
          <div class="q-mt-sm">No ideas waiting. Capture one above or use /idea in chat.</div>
        </div>
        <template v-for="g in groupByDay(inbox.ideas, (i) => i.created)" :key="g.key">
          <div class="group-label text-caption text-muted q-mt-sm q-mb-xs">{{ g.label }} · {{ g.rows.length }}</div>
          <div
            v-for="idea in g.rows"
            :key="idea.path"
            v-target="fileTarget(idea.path, idea.title, idea.line)"
            class="card pawn-tile q-mb-sm"
            style="--tile-tone: var(--pawn-warn)"
          >
            <div class="text-weight-medium">{{ idea.title }}</div>
            <div v-if="idea.line && idea.line !== idea.title" class="text-body2 q-mt-xs pre-wrap">{{ idea.line }}</div>
            <div class="row items-center q-mt-xs q-gutter-x-xs actions">
              <q-btn flat dense round size="sm" icon="description" aria-label="Open note" @click="openFile(idea.path)" />
              <q-space />
              <q-btn
                flat
                dense
                no-caps
                size="sm"
                icon="bookmark"
                label="Keep"
                :loading="inbox.busy.has(idea.path)"
                @click="inbox.ideaAction(idea, 'keep')"
              >
                <q-tooltip>Keep for later (status: later)</q-tooltip>
              </q-btn>
              <q-btn flat dense no-caps size="sm" icon="flag" label="Goal" @click="ideaGoal(idea)">
                <q-tooltip>Park a thread in Goals.md</q-tooltip>
              </q-btn>
              <q-btn flat dense no-caps size="sm" icon="add_task" label="Task" @click="ideaTask(idea)">
                <q-tooltip>Write a TaskNotes task that links this idea</q-tooltip>
              </q-btn>
              <q-btn flat dense no-caps size="sm" icon="close" label="Drop" @click="inbox.ideaAction(idea, 'drop')" />
            </div>
          </div>
        </template>
      </div>
    </template>

    <!-- ── Captures ────────────────────────────────────────────────────── -->
    <template v-else>
      <div class="col scroll q-px-md q-py-sm">
        <div v-if="!inbox.captures.length && !inbox.loadingVault" class="text-center text-muted q-mt-xl">
          <q-icon name="travel_explore" size="40px" />
          <div class="q-mt-sm">No research captures waiting. They come from the Thunderbird add-on's Research target; browser companion notes are under More → Web notes.</div>
        </div>
        <template v-for="g in groupByDay(inbox.captures, (c) => c.created)" :key="g.key">
          <div class="group-label text-caption text-muted q-mt-sm q-mb-xs">{{ g.label }} · {{ g.rows.length }}</div>
          <div
            v-for="c in g.rows"
            :key="c.path"
            v-target="fileTarget(c.path, c.title, c.caption || c.hint)"
            class="card pawn-tile q-mb-sm"
            style="--tile-tone: var(--pawn-info)"
          >
            <div class="row items-center q-gutter-x-xs text-caption">
              <StatusBadge kind="info" :label="captureType(c)" />
              <StatusBadge v-if="c.status === 'proposed'" kind="ok" label="proposed" />
              <span v-if="c.collection" class="text-muted">→ {{ c.collection }}<template v-if="c.entity"> / {{ c.entity }}</template></span>
              <q-space />
              <span class="age text-muted" :title="fullTime(c.created)">{{ relativeTime(c.created) }}</span>
            </div>
            <div class="text-weight-medium q-mt-xs">{{ c.title }}</div>
            <div v-if="c.caption" class="text-body2 q-mt-xs">{{ c.caption }}</div>
            <div v-if="c.hint" class="text-caption text-muted q-mt-xs">Hint: {{ c.hint }}</div>
            <div class="row items-center q-mt-xs q-gutter-x-xs actions">
              <q-btn flat dense round size="sm" icon="description" aria-label="Open note" @click="openFile(c.path)" />
              <q-btn
                v-if="c.source_url"
                flat
                dense
                round
                size="sm"
                icon="open_in_new"
                aria-label="Open source"
                :href="c.source_url"
                target="_blank"
                rel="noopener noreferrer"
              >
                <q-tooltip>{{ c.source_url }}</q-tooltip>
              </q-btn>
              <q-space />
              <q-btn
                flat
                dense
                no-caps
                size="sm"
                icon="inventory_2"
                label="File"
                :loading="inbox.busy.has(c.path)"
                @click="openFiling(c)"
              />
              <q-btn flat dense no-caps size="sm" icon="visibility_off" label="Ignore" @click="ignoreCapture(c)" />
            </div>
          </div>
        </template>
      </div>
    </template>

    <q-dialog :model-value="Boolean(filing)" @update:model-value="(v) => !v && (filing = null)">
      <q-card style="min-width: 380px">
        <q-card-section class="text-subtitle1">File “{{ filing?.title }}”</q-card-section>
        <q-card-section class="q-gutter-y-sm q-pt-none">
          <q-select
            v-model="fileForm.collection"
            dense
            outlined
            use-input
            hide-selected
            fill-input
            new-value-mode="add-unique"
            input-debounce="0"
            label="Collection"
            :options="collectionOptions"
            @input-value="(v: string) => (fileForm.collection = v)"
          />
          <q-input v-model="fileForm.entity" dense outlined label="Entity (optional)" />
          <q-input v-model="fileForm.tags" dense outlined label="Tags (comma-separated)" />
        </q-card-section>
        <q-card-actions align="right">
          <q-btn v-close-popup flat no-caps label="Cancel" />
          <q-btn
            unelevated
            no-caps
            color="primary"
            label="File"
            :loading="filing ? inbox.busy.has(filing.path) : false"
            @click="submitFiling"
          />
        </q-card-actions>
      </q-card>
    </q-dialog>
  </div>
</template>

<style scoped>
.linked {
  flex: none;
  max-height: 60%;
  overflow-y: auto;
}
.lane-count {
  margin-left: 6px;
  opacity: 0.7;
  font-variant-numeric: tabular-nums;
}
.list {
  position: relative;
  max-width: 920px;
  margin: 0 auto;
  padding-right: 18px;
}
.card {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 8px 10px;
  background: var(--pawn-bg);
}
.card.closed {
  opacity: 0.7;
}
.card.interrupt {
  border-left: 3px solid var(--q-negative);
}
.item-text {
  white-space: pre-wrap;
  word-break: break-word;
}
.item-quote {
  font-style: italic;
  border-left: 2px solid var(--pawn-border);
  padding-left: 8px;
}
.pre-wrap {
  white-space: pre-wrap;
}
.group-label {
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.group-head {
  min-height: 28px;
}
.background-row {
  border-top: 1px dashed var(--pawn-border);
  padding-top: 2px;
}
.inbox:focus {
  outline: none;
}
.kbd {
  font-family: var(--pawn-mono, monospace);
  min-width: 42px;
  display: inline-block;
}
.actions :deep(.q-btn) {
  opacity: 0.85;
}
</style>
