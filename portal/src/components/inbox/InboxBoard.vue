<script setup lang="ts">
// Inbox board view (docs/plans/INBOX_V2.md phases 3-4): Approvals strip,
// then Incoming (one card per session) → Today → This week → Watch (others'
// items by person) → Done today, and drop zones Keep / Not important / Never
// again. Every drop is an existing item action; moves show at once and the
// board reloads from the server right after.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { BoardCard, BoardSessionCard, InboxItem, ItemAction, ItemLane } from "@/api";
import { useInboxStore } from "@/stores/inbox";
import { useInboxBoardStore } from "@/stores/inboxBoard";
import { openSession } from "@/router";
import { confirmAction } from "@/lib/dialogs";
import type { Target } from "@/lib/targets";
import { DND_INBOX_ITEMS, draggedItemIds, hasType, leftElement, setDragLabel } from "@/lib/dnd";
import {
  KEY_ZONES,
  ZONE_LABEL,
  boardOrder,
  cardItems,
  isSessionCard,
  overLimit,
  sessionCountsLine,
  watchGroupLine,
  weekdayLabel,
  type BoardZone,
} from "@/lib/inboxBoard";
import BoardItem from "./BoardItem.vue";

const props = defineProps<{ targetFor: (item: InboxItem) => Target }>();
const emit = defineEmits<{ openLane: [lane: ItemLane] }>();

const store = useInboxBoardStore();
const inbox = useInboxStore();
const board = computed(() => store.board);

onMounted(() => void store.load());
// Any triage elsewhere (context menu, list, Day tab, vault events) changes
// the counts; follow it.
watch(
  () => [inbox.counts.items, JSON.stringify(inbox.counts.lanes ?? {})],
  () => store.reloadSoon(800),
);

// ── drag and drop ────────────────────────────────────────────────────────

const dragging = ref(false);
const over = ref("");

function zoneKey(zone: BoardZone, day?: string): string {
  return day ? `${zone}:${day}` : zone;
}

function onDragOver(ev: DragEvent, zone: BoardZone, day?: string): void {
  if (!hasType(ev, DND_INBOX_ITEMS)) return;
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
  over.value = zoneKey(zone, day);
}

function onDragLeave(ev: DragEvent, zone: BoardZone, day?: string): void {
  if (leftElement(ev) && over.value === zoneKey(zone, day)) over.value = "";
}

function onDrop(ev: DragEvent, zone: BoardZone, day?: string): void {
  const ids = draggedItemIds(ev);
  over.value = "";
  dragging.value = false;
  if (!ids.length) return;
  ev.preventDefault();
  void store.drop(ids, zone, day);
}

function cardDragStart(ev: DragEvent, card: BoardSessionCard): void {
  const ids = card.items.map((i) => i.id);
  ev.dataTransfer?.setData(DND_INBOX_ITEMS, JSON.stringify(ids));
  ev.dataTransfer?.setData("text/plain", card.title);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
  setDragLabel(ev, `${ids.length} from ${card.title}`);
  dragging.value = true;
}

function onAnyDragStart(ev: DragEvent): void {
  if (hasType(ev, DND_INBOX_ITEMS)) dragging.value = true;
}

function onDragEnd(): void {
  dragging.value = false;
  over.value = "";
}

// ── cards ────────────────────────────────────────────────────────────────

const collapsed = ref<Set<string>>(new Set());
function toggleCard(key: string): void {
  const next = new Set(collapsed.value);
  if (next.has(key)) next.delete(key);
  else next.add(key);
  collapsed.value = next;
}

async function act(item: InboxItem, action: ItemAction, arg?: string): Promise<void> {
  if (action === "delete") {
    const ok = await confirmAction("Delete item", `Delete “${item.text.slice(0, 80)}”? Its fingerprint is suppressed.`);
    if (!ok) return;
  }
  await store.act(item, action, arg);
}

async function restToBackground(card: BoardSessionCard): Promise<void> {
  await store.restToBackground(card);
}

const todayCount = computed(() => board.value?.today_items.length ?? 0);
const todayOver = computed(() => overLimit(todayCount.value, board.value?.limits.today ?? 5));
const weekCount = computed(() => board.value?.week.reduce((n, w) => n + w.items.length, 0) ?? 0);
const watchCount = computed(
  () => (board.value?.watch.reduce((n, g) => n + g.items.length, 0) ?? 0) + (board.value?.snoozed.length ?? 0),
);
const incomingCount = computed(() => board.value?.incoming.reduce((n, c) => n + cardItems(c).length, 0) ?? 0);

const OTHER_LANES: { lane: ItemLane; label: string; icon: string }[] = [
  { lane: "feed", label: "Feed", icon: "rss_feed" },
  { lane: "ledger", label: "Ledger", icon: "menu_book" },
  { lane: "fold", label: "Below the fold", icon: "unfold_more" },
];

function laneCount(lane: ItemLane): number {
  return board.value?.lanes[lane] ?? 0;
}

function snoozeNote(item: InboxItem): string {
  return item.snooze_until ? `back on ${item.snooze_until.slice(0, 10)}` : "snoozed";
}

// ── keyboard ─────────────────────────────────────────────────────────────

const cursor = ref("");
const root = ref<HTMLElement | null>(null);

function findItem(id: string): InboxItem | null {
  const b = board.value;
  if (!b) return null;
  const all: InboxItem[] = [
    ...b.incoming.flatMap(cardItems),
    ...b.today_items,
    ...b.week.flatMap((w) => w.items),
    ...b.watch.flatMap((g) => g.items),
    ...b.snoozed,
  ];
  return all.find((i) => i.id === id) ?? null;
}

function focus(id: string): void {
  cursor.value = id;
  root.value?.querySelector<HTMLElement>(`[data-item="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "nearest" });
}

function onKey(e: KeyboardEvent): void {
  if (!board.value || e.ctrlKey || e.metaKey || e.altKey) return;
  const el = e.target as HTMLElement | null;
  if (el?.closest("input, textarea, select, [contenteditable='true']")) return;
  const order = boardOrder(board.value);
  let idx = order.indexOf(cursor.value);
  const move = (d: number) => {
    if (!order.length) return;
    idx = idx < 0 ? (d > 0 ? 0 : order.length - 1) : Math.max(0, Math.min(order.length - 1, idx + d));
    focus(order[idx]);
  };
  const item = cursor.value ? findItem(cursor.value) : null;
  const next = () => {
    const after = order[idx + 1] ?? order[idx - 1];
    cursor.value = after ?? "";
  };
  if (e.key === "j" || e.key === "ArrowDown") move(1);
  else if (e.key === "k" || e.key === "ArrowUp") move(-1);
  else if (KEY_ZONES[e.key] && item) {
    next();
    void store.drop([item.id], KEY_ZONES[e.key]);
  } else if (e.key === "m" && item) {
    next();
    void store.drop([item.id], "background");
  } else if ((e.key === "#" || e.key === "Delete") && item) void act(item, "delete");
  else if (e.key === "z") {
    if (!inbox.undoLast()) return;
    store.reloadSoon(300);
  } else return;
  e.preventDefault();
  e.stopPropagation();
}

onMounted(() => root.value?.focus({ preventScroll: true }));
onBeforeUnmount(() => (cursor.value = ""));

function isOver(zone: BoardZone, day?: string): boolean {
  return over.value === zoneKey(zone, day);
}

function sessionCard(card: BoardCard): BoardSessionCard | null {
  return isSessionCard(card) ? card : null;
}

defineExpose({ reload: () => store.load() });
</script>

<template>
  <div
    ref="root"
    class="inbox-board column no-wrap full-height"
    :class="{ dragging }"
    tabindex="-1"
    @keydown="onKey"
    @dragstart="onAnyDragStart"
    @dragend="onDragEnd"
  >
    <div v-if="store.loading && !board" class="col flex flex-center"><q-spinner size="28px" /></div>
    <template v-else-if="board">
      <!-- Approvals strip + other lanes -->
      <div class="strip row items-start no-wrap q-px-md q-py-xs q-gutter-x-sm border-b">
        <div class="strip-label text-caption text-muted q-pt-xs">
          <q-icon name="task_alt" size="16px" /> Approvals · {{ board.approvals.length }}
        </div>
        <div class="col strip-scroll row no-wrap q-gutter-x-sm">
          <div v-if="!board.approvals.length" class="text-caption text-muted q-pt-xs">Nothing waiting for a yes or no.</div>
          <div v-for="p in board.approvals" :key="p.id" class="strip-card">
            <BoardItem
              :item="p"
              :target="props.targetFor(p)"
              proposal
              :focused="cursor === p.id"
              @focus="cursor = p.id"
              @action="(a, arg) => act(p, a, arg)"
            />
          </div>
        </div>
        <div class="column items-end q-gutter-y-xs">
          <template v-for="l in OTHER_LANES" :key="l.lane">
            <q-btn
              v-if="laneCount(l.lane) || l.lane !== 'fold'"
              flat
              dense
              no-caps
              size="sm"
              :icon="l.icon"
              :label="`${l.label} ${laneCount(l.lane)}`"
              icon-right="chevron_right"
              @click="emit('openLane', l.lane)"
            />
          </template>
        </div>
      </div>

      <!-- Columns -->
      <div class="columns col row no-wrap q-px-sm q-pt-sm">
        <!-- Incoming -->
        <section class="col-board">
          <header class="col-head">
            <q-icon name="move_to_inbox" size="16px" /> Incoming <span class="count">{{ incomingCount }}</span>
          </header>
          <div class="col-body scroll">
            <div v-if="!board.incoming.length" class="empty text-caption text-muted">Inbox zero. Nothing new for you.</div>
            <template v-for="card in board.incoming" :key="card.key">
              <div v-if="sessionCard(card)" class="session-card">
                <div
                  class="session-head"
                  draggable="true"
                  :title="`Drag to move all ${sessionCard(card)!.items.length} item(s)`"
                  @dragstart="(ev) => cardDragStart(ev, sessionCard(card)!)"
                >
                  <div class="row items-center no-wrap">
                    <q-icon name="drag_indicator" size="16px" class="text-muted q-mr-xs" />
                    <div class="col ellipsis text-weight-medium" :title="sessionCard(card)!.title">
                      {{ sessionCard(card)!.title }}
                    </div>
                    <q-btn
                      flat
                      dense
                      round
                      size="sm"
                      :icon="collapsed.has(card.key) ? 'expand_more' : 'expand_less'"
                      :aria-label="collapsed.has(card.key) ? 'Show items' : 'Hide items'"
                      @click="toggleCard(card.key)"
                    />
                  </div>
                  <div v-if="sessionCard(card)!.summary" class="text-caption q-mt-xs summary">
                    {{ sessionCard(card)!.summary }}
                  </div>
                  <div class="text-caption text-muted q-mt-xs">{{ sessionCountsLine(sessionCard(card)!) }}</div>
                  <div class="row q-gutter-x-xs q-mt-xs">
                    <q-btn
                      flat
                      dense
                      no-caps
                      size="sm"
                      icon="volume_down"
                      label="Rest → background"
                      @click="restToBackground(sessionCard(card)!)"
                    >
                      <q-tooltip>Mute what is left of this session here (Undo brings it back)</q-tooltip>
                    </q-btn>
                    <q-btn
                      flat
                      dense
                      no-caps
                      size="sm"
                      icon="graphic_eq"
                      label="Open"
                      @click="openSession(sessionCard(card)!.source_ref, {}, 'items')"
                    />
                  </div>
                </div>
                <div v-if="!collapsed.has(card.key)" class="session-items">
                  <BoardItem
                    v-for="it in sessionCard(card)!.items"
                    :key="it.id"
                    :item="it"
                    :target="props.targetFor(it)"
                    :focused="cursor === it.id"
                    @focus="cursor = it.id"
                    @action="(a, arg) => act(it, a, arg)"
                  />
                </div>
              </div>
              <BoardItem
                v-else
                :item="cardItems(card)[0]"
                :target="props.targetFor(cardItems(card)[0])"
                :focused="cursor === cardItems(card)[0].id"
                @focus="cursor = cardItems(card)[0].id"
                @action="(a, arg) => act(cardItems(card)[0], a, arg)"
              />
            </template>
          </div>
        </section>

        <!-- Today -->
        <section
          class="col-board drop"
          :class="{ over: isOver('today') }"
          @dragover="(ev) => onDragOver(ev, 'today')"
          @dragleave="(ev) => onDragLeave(ev, 'today')"
          @drop="(ev) => onDrop(ev, 'today')"
        >
          <header class="col-head" :class="{ amber: todayOver }">
            <q-icon name="today" size="16px" /> Today
            <span class="count">{{ todayCount }} / {{ board.limits.today }}</span>
            <q-tooltip v-if="todayOver">More than {{ board.limits.today }} for today: a nudge, not a block.</q-tooltip>
          </header>
          <div class="col-body scroll">
            <div v-if="!board.today_items.length" class="empty text-caption text-muted">Drop here to check it today.</div>
            <BoardItem
              v-for="it in board.today_items"
              :key="it.id"
              :item="it"
              :target="props.targetFor(it)"
              :focused="cursor === it.id"
              :note="it.carried ? `carried from ${String(it.payload?.check_day ?? '')}` : null"
              @focus="cursor = it.id"
              @action="(a, arg) => act(it, a, arg)"
            />
          </div>
        </section>

        <!-- This week -->
        <section class="col-board">
          <header class="col-head"><q-icon name="date_range" size="16px" /> This week <span class="count">{{ weekCount }}</span></header>
          <div class="col-body scroll">
            <div
              v-for="w in board.week"
              :key="w.day"
              class="day drop"
              :class="{ over: isOver('week', w.day) }"
              @dragover="(ev) => onDragOver(ev, 'week', w.day)"
              @dragleave="(ev) => onDragLeave(ev, 'week', w.day)"
              @drop="(ev) => onDrop(ev, 'week', w.day)"
            >
              <div class="day-head text-caption text-muted">{{ weekdayLabel(w.day) }}<span v-if="w.items.length"> · {{ w.items.length }}</span></div>
              <BoardItem
                v-for="it in w.items"
                :key="it.id"
                :item="it"
                :target="props.targetFor(it)"
                :focused="cursor === it.id"
                @focus="cursor = it.id"
                @action="(a, arg) => act(it, a, arg)"
              />
            </div>
          </div>
        </section>

        <!-- Watch -->
        <section
          class="col-board drop"
          :class="{ over: isOver('watch') }"
          @dragover="(ev) => onDragOver(ev, 'watch')"
          @dragleave="(ev) => onDragLeave(ev, 'watch')"
          @drop="(ev) => onDrop(ev, 'watch')"
        >
          <header class="col-head"><q-icon name="visibility" size="16px" /> Watch <span class="count">{{ watchCount }}</span></header>
          <div class="col-body scroll">
            <div v-if="!watchCount" class="empty text-caption text-muted">
              Others' items that affect you show here. Drop a card to bring it back in {{ board.watch_days }} days.
            </div>
            <div v-for="g in board.watch" :key="g.person ?? '~'" class="person">
              <div class="person-head text-caption">
                <q-icon name="person" size="14px" />
                <span class="text-weight-medium">{{ g.person || "Someone" }}</span>
                <span class="text-muted">: {{ watchGroupLine(g.kinds, g.threads) }}</span>
              </div>
              <BoardItem
                v-for="it in g.items"
                :key="it.id"
                :item="it"
                :target="props.targetFor(it)"
                :focused="cursor === it.id"
                :reason="it.reason"
                impact
                hide-owner
                @focus="cursor = it.id"
                @action="(a, arg) => act(it, a, arg)"
              />
            </div>
            <template v-if="board.snoozed.length">
              <div class="person-head text-caption text-muted"><q-icon name="snooze" size="14px" /> Coming back</div>
              <BoardItem
                v-for="it in board.snoozed"
                :key="it.id"
                :item="it"
                :target="props.targetFor(it)"
                :focused="cursor === it.id"
                :note="snoozeNote(it)"
                @focus="cursor = it.id"
                @action="(a, arg) => act(it, a, arg)"
              />
            </template>
          </div>
        </section>

        <!-- Done today -->
        <section
          class="col-board drop"
          :class="{ over: isOver('done') }"
          @dragover="(ev) => onDragOver(ev, 'done')"
          @dragleave="(ev) => onDragLeave(ev, 'done')"
          @drop="(ev) => onDrop(ev, 'done')"
        >
          <header class="col-head"><q-icon name="done_all" size="16px" /> Done today <span class="count">{{ board.done.length }}</span></header>
          <div class="col-body scroll done-col">
            <div v-if="!board.done.length" class="empty text-caption text-muted">Drop here when it is done.</div>
            <BoardItem
              v-for="it in board.done"
              :key="it.id"
              :item="it"
              :target="props.targetFor(it)"
              :note="it.status === 'done' ? 'done' : it.status === 'filed' ? 'kept' : it.status"
              @action="(a, arg) => act(it, a, arg)"
            />
          </div>
        </section>
      </div>

      <!-- Drop zones -->
      <div class="zones row no-wrap q-pa-sm q-gutter-x-sm border-t">
        <div
          v-for="z in (['keep', 'background', 'never'] as BoardZone[])"
          :key="z"
          class="zone col drop"
          :class="[z, { over: isOver(z) }]"
          @dragover="(ev) => onDragOver(ev, z)"
          @dragleave="(ev) => onDragLeave(ev, z)"
          @drop="(ev) => onDrop(ev, z)"
        >
          <q-icon :name="z === 'keep' ? 'inventory_2' : z === 'background' ? 'volume_off' : 'block'" size="16px" />
          {{ ZONE_LABEL[z] }}
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.inbox-board {
  outline: none;
  min-height: 0;
}
.strip {
  max-height: 180px;
}
.strip-label {
  white-space: nowrap;
}
.strip-scroll {
  overflow-x: auto;
  overflow-y: hidden;
}
.strip-card {
  width: 260px;
  flex: 0 0 auto;
}
.columns {
  min-height: 0;
  overflow-x: auto;
  gap: 8px;
}
.col-board {
  flex: 1 1 0;
  min-width: 230px;
  display: flex;
  flex-direction: column;
  min-height: 0;
  border: 1px solid var(--pawn-border);
  border-radius: 10px;
  background: var(--pawn-surface, transparent);
}
.col-head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 10px;
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  border-bottom: 1px solid var(--pawn-border);
}
.col-head .count {
  margin-left: auto;
  font-weight: 400;
  opacity: 0.75;
}
.col-head.amber {
  color: var(--pawn-warn);
}
.col-body {
  flex: 1 1 auto;
  min-height: 0;
  padding: 8px;
}
.empty {
  padding: 12px 4px;
  text-align: center;
}
.drop.over {
  outline: 2px dashed var(--q-primary);
  outline-offset: -2px;
  background: color-mix(in srgb, var(--q-primary) 8%, transparent);
}
.dragging .drop:not(.over) {
  background: color-mix(in srgb, var(--q-primary) 3%, transparent);
}
.session-card {
  border: 1px solid var(--pawn-border);
  border-radius: 10px;
  margin-bottom: 8px;
  overflow: hidden;
}
.session-head {
  padding: 6px 8px;
  cursor: grab;
  background: color-mix(in srgb, var(--pawn-spk-0) 7%, transparent);
}
.session-head .summary {
  display: -webkit-box;
  -webkit-line-clamp: 2;
  line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.session-items {
  padding: 6px 6px 0;
}
.day {
  border-radius: 8px;
  padding: 2px 4px 4px;
  min-height: 34px;
  margin-bottom: 4px;
}
.day-head {
  padding: 2px 2px 4px;
}
.person {
  margin-bottom: 8px;
}
.person-head {
  padding: 2px 2px 4px;
  display: flex;
  align-items: center;
  gap: 4px;
}
.done-col :deep(.board-item) {
  opacity: 0.7;
}
.zones {
  flex: 0 0 auto;
}
.zone {
  border: 1px dashed var(--pawn-border);
  border-radius: 8px;
  padding: 10px;
  text-align: center;
  font-size: 13px;
  color: var(--pawn-muted);
}
.zone.background.over,
.zone.never.over {
  color: var(--q-negative);
}
</style>
