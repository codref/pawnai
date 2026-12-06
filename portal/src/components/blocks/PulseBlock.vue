<script setup lang="ts">
// A pulse's feed as one block: counters that filter (current / unread / new /
// alerted / saved / gone), run charts, then the entries as a sortable table
// or as cards, per the pulse's display spec. Links open the preview popup
// (Read with Pawn is there) and mark the entry read. Discuss puts the picked
// entries in a chat's composer. Used by the Pulses tab, the chat's pulse
// dock, and `pawn-block` fences.
import { computed, onMounted, ref, watch } from "vue";
import type { PulseDisplay, PulseEntry, PulseEntryStatus } from "@/api";
import { Notify } from "quasar";
import { api } from "@/api";
import { errorText } from "@/lib/errors";
import { openPreview } from "@/lib/linkPreview";
import { chartLabel, discussDraft, entryLink, feedColumns, feedRows, runValue, type FeedRow } from "@/lib/pulseDisplay";
import { toTime, type Row } from "@/lib/blocks";
import { relativeTime } from "@/lib/time";
import { useComposerStore } from "@/stores/composer";
import { usePulsesStore } from "@/stores/pulses";
import DataTable from "./DataTable.vue";
import EntryCard from "./EntryCard.vue";
import MiniChart from "./MiniChart.vue";
import StatTile from "./StatTile.vue";

const props = withDefaults(
  defineProps<{
    pulseId: string;
    mode?: "full" | "compact";
    /** Discuss into this chat's composer (else the pulse's own chat opens). */
    chatId?: string;
    status?: PulseEntryStatus;
    maxHeight?: string;
  }>(),
  { mode: "full", chatId: "", status: undefined, maxHeight: "" },
);

const pulses = usePulsesStore();
const composer = useComposerStore();
const table = ref<InstanceType<typeof DataTable> | null>(null);

const detail = computed(() => pulses.details[props.pulseId] ?? null);
const feed = computed(() => pulses.feeds[props.pulseId] ?? null);
const loading = computed(() => !!pulses.feedLoading[props.pulseId]);
const status = computed<PulseEntryStatus>(() => pulses.feedQuery[props.pulseId]?.status ?? "current");
const display = computed<PulseDisplay | null>(() => feed.value?.display ?? detail.value?.display ?? null);
const entries = computed<PulseEntry[]>(() => feed.value?.entries ?? []);
const columns = computed(() => feedColumns(display.value, entries.value));
const rows = computed(() => feedRows(entries.value));
const view = ref<"table" | "cards">("table");
const sort = ref<{ field: string; desc: boolean } | null>(null);
const hidden = ref<string[] | null>(null);
const selected = ref<string[]>([]);
const runs = computed(() => pulses.series[props.pulseId] ?? []);
const charts = computed(() =>
  (display.value?.charts ?? [{ kind: "bar", y: "new" }, { kind: "line", y: "count" }]).filter((c) => c.kind !== "spark"),
);
const dirty = computed(() => {
  const d = display.value;
  if (!d) return false;
  const sortChanged = !!sort.value && (sort.value.field !== d.sort?.field || sort.value.desc !== !!d.sort?.desc);
  const hiddenNow = hidden.value;
  const hiddenBefore = (d.columns ?? []).filter((c) => c.hidden).map((c) => c.field);
  const hiddenChanged = !!hiddenNow && hiddenNow.slice().sort().join() !== hiddenBefore.slice().sort().join();
  return sortChanged || hiddenChanged || view.value !== (d.view ?? "table");
});

const TILES: { status: PulseEntryStatus; label: string; tone: "neon" | "hot" | "ok" | "muted"; hint: string }[] = [
  { status: "current", label: "entries", tone: "neon", hint: "Everything in the latest run" },
  { status: "unread", label: "unread", tone: "neon", hint: "Not opened or marked read yet" },
  { status: "new", label: "new", tone: "ok", hint: "Appeared in the latest run" },
  { status: "alerted", label: "alerted", tone: "hot", hint: "Matched the pulse's condition" },
  { status: "saved", label: "saved", tone: "muted", hint: "Kept by you or Pawn" },
  { status: "gone", label: "gone", tone: "muted", hint: "No longer in the output" },
];
const tiles = computed(() => (props.mode === "compact" ? TILES.slice(0, 4) : TILES));

async function reload(next?: PulseEntryStatus): Promise<void> {
  await pulses.loadFeed(props.pulseId, next ? { status: next } : {});
}

onMounted(() => {
  void pulses.load(props.pulseId);
  void reload(props.status);
  if (props.mode === "full") void pulses.loadSeries(props.pulseId);
});

watch(
  () => props.pulseId,
  () => {
    selected.value = [];
    sort.value = null;
    hidden.value = null;
    void reload(props.status ?? "current");
    if (props.mode === "full") void pulses.loadSeries(props.pulseId);
  },
);

// A finished run (last_run_at moves) refreshes the feed.
watch(
  () => detail.value?.last_run_at,
  (now, before) => {
    if (before && now && now !== before) {
      void reload();
      if (props.mode === "full") void pulses.loadSeries(props.pulseId);
    }
  },
);

watch(
  display,
  (d) => {
    if (d && !sort.value) view.value = d.view ?? "table";
  },
  { immediate: true },
);

function chartPoints(y: string) {
  return runs.value.map((r) => ({ t: toTime(r.t), v: runValue(r, y) })).filter((p) => Number.isFinite(p.t));
}

/** Read the entry's page and keep it in the library (docs/LIBRARY.md). */
async function saveToLibrary(e: PulseEntry, url: string): Promise<void> {
  try {
    const out = await api().librarySave({ url, origin: { kind: "pulse", ref: props.pulseId, key: e.key } });
    Notify.create({
      message: out.created ? "Saved to the library · tagging…" : "Already in the library",
      timeout: 1800,
      position: "bottom-right",
    });
    pulses.mark(props.pulseId, "save", [e.key]);
  } catch (err) {
    Notify.create({ type: "negative", message: errorText(err), position: "bottom-right" });
  }
}

function entryOf(row: Row): PulseEntry {
  return (row as FeedRow).__entry;
}

function open(entry: PulseEntry, url: string): void {
  openPreview(url);
  if (!entry.read) void pulses.mark(props.pulseId, "read", [entry.key]);
}

function visit(entry: PulseEntry): void {
  if (!entry.read) void pulses.mark(props.pulseId, "read", [entry.key]);
}

function discuss(list: PulseEntry[]): void {
  if (!list.length) return;
  const draft = discussDraft(detail.value?.name ?? "pulse", list, display.value);
  if (props.chatId) composer.setDraft(props.chatId, draft);
  else void pulses.openPulseChat(props.pulseId, draft);
  void pulses.mark(
    props.pulseId,
    "read",
    list.filter((e) => !e.read).map((e) => e.key),
  );
}

function picked(): PulseEntry[] {
  const keys = new Set(selected.value);
  return entries.value.filter((e) => keys.has(e.key));
}

function markPicked(action: "read" | "unread" | "save"): void {
  void pulses.mark(props.pulseId, action, selected.value.slice());
  table.value?.clearSelection();
}

function rowClass(row: Row): Record<string, boolean> {
  const e = entryOf(row);
  return { unread: !e.read, alerted: !!e.alerted_at, gone: !!e.gone_at, fresh: e.fresh };
}

async function saveView(): Promise<void> {
  const d = display.value;
  if (!d) return;
  const hide = new Set(hidden.value ?? (d.columns ?? []).filter((c) => c.hidden).map((c) => c.field));
  await pulses.setDisplay(props.pulseId, {
    ...d,
    columns: (d.columns ?? []).map((c) => ({ ...c, hidden: hide.has(c.field) || undefined })),
    sort: sort.value ?? d.sort,
    view: view.value,
    inferred: false,
  });
}
</script>

<template>
  <div class="pulse-block" :class="mode">
    <div class="tiles row items-center q-gutter-xs">
      <StatTile
        v-for="t in tiles"
        :key="t.status"
        :label="t.label"
        :value="feed?.totals?.[t.status] ?? '–'"
        :tone="t.tone"
        :hint="t.hint"
        :active="status === t.status"
        @click="reload(t.status)"
      />
      <q-space />
      <span v-if="detail?.last_run_at" class="text-caption text-muted q-mr-sm">ran {{ relativeTime(detail.last_run_at) }}</span>
      <q-btn-toggle
        v-model="view"
        dense
        flat
        size="sm"
        toggle-color="primary"
        :options="[
          { value: 'table', icon: 'table_rows', attrs: { 'aria-label': 'Table' } },
          { value: 'cards', icon: 'view_agenda', attrs: { 'aria-label': 'Cards' } },
        ]"
      />
      <q-btn
        flat
        dense
        no-caps
        size="sm"
        icon="done_all"
        label="All read"
        :disable="!feed?.totals?.unread"
        @click="pulses.mark(pulseId, 'read', null)"
      />
      <q-btn v-if="dirty" flat dense no-caps size="sm" icon="save" label="Save view" @click="saveView">
        <q-tooltip>Keep this sort, columns and view as the pulse's default (undo in History)</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="refresh" :loading="loading" aria-label="Reload feed" @click="reload()" />
    </div>

    <div v-if="mode === 'full' && runs.length" class="charts q-mt-sm">
      <MiniChart v-for="c in charts" :key="c.y" :points="chartPoints(c.y)" :kind="c.kind === 'bar' ? 'bar' : 'line'" :label="chartLabel(c.y)" />
    </div>

    <div v-if="feed && !feed.totals.all && !loading" class="empty q-mt-sm">
      Nothing seen yet. The feed fills from the next successful run<span v-if="detail?.status === 'active'"> — try Run now</span>.
    </div>

    <DataTable
      v-else-if="view === 'table'"
      ref="table"
      class="q-mt-sm"
      :columns="columns"
      :rows="rows"
      :sort="sort ?? display?.sort ?? null"
      :row-class="rowClass"
      :max-height="maxHeight"
      :dense="mode === 'compact'"
      selectable
      :empty-text="loading ? 'Loading…' : 'Nothing here.'"
      @open="(row, url) => open(entryOf(row), url)"
      @visit="(row) => visit(entryOf(row))"
      @update:sort="(s) => (sort = s)"
      @update:hidden="(h) => (hidden = h)"
      @selection="(k) => (selected = k)"
    >
      <template #badges="{ row }">
        <span v-if="entryOf(row).alerted_at" class="badge hot">alert</span>
        <span v-else-if="entryOf(row).fresh" class="badge neon">new</span>
        <span v-else-if="entryOf(row).updated" class="badge" title="Changed in the latest run">Δ</span>
        <span v-if="entryOf(row).gone_at" class="badge">gone</span>
        <q-icon v-if="entryOf(row).saved" name="bookmark" size="14px" class="text-warning" />
      </template>
      <template #toolbar="{ selected: sel }">
        <template v-if="sel.length">
          <q-btn flat dense no-caps size="sm" icon="forum" :label="`Discuss ${sel.length}`" @click="discuss(picked())" />
          <q-btn flat dense round size="sm" icon="done" aria-label="Mark read" @click="markPicked('read')"><q-tooltip>Mark read</q-tooltip></q-btn>
          <q-btn flat dense round size="sm" icon="bookmark_add" aria-label="Save" @click="markPicked('save')"><q-tooltip>Save</q-tooltip></q-btn>
        </template>
      </template>
      <template #actions="{ row }">
        <q-btn flat dense round size="sm" icon="more_vert" aria-label="Entry actions">
          <q-menu anchor="bottom right" self="top right">
            <q-list dense style="min-width: 190px">
              <q-item v-if="entryLink(entryOf(row).data, display)" v-close-popup clickable @click="open(entryOf(row), entryLink(entryOf(row).data, display)!)">
                <q-item-section side><q-icon name="preview" /></q-item-section>
                <q-item-section>Preview / read with Pawn</q-item-section>
              </q-item>
              <q-item
                v-if="entryLink(entryOf(row).data, display)"
                v-close-popup
                clickable
                tag="a"
                :href="entryLink(entryOf(row).data, display)!"
                target="_blank"
                rel="noopener noreferrer"
                @click="visit(entryOf(row))"
              >
                <q-item-section side><q-icon name="open_in_new" /></q-item-section>
                <q-item-section>Open in browser</q-item-section>
              </q-item>
              <q-item v-if="entryLink(entryOf(row).data, display)" v-close-popup clickable @click="saveToLibrary(entryOf(row), entryLink(entryOf(row).data, display)!)">
                <q-item-section side><q-icon name="local_library" /></q-item-section>
                <q-item-section>Save to library</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="discuss([entryOf(row)])">
                <q-item-section side><q-icon name="forum" /></q-item-section>
                <q-item-section>Discuss in chat</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="pulses.mark(pulseId, entryOf(row).read ? 'unread' : 'read', [entryOf(row).key])">
                <q-item-section side><q-icon :name="entryOf(row).read ? 'mark_email_unread' : 'done'" /></q-item-section>
                <q-item-section>{{ entryOf(row).read ? "Mark unread" : "Mark read" }}</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="pulses.mark(pulseId, entryOf(row).saved ? 'unsave' : 'save', [entryOf(row).key])">
                <q-item-section side><q-icon :name="entryOf(row).saved ? 'bookmark_remove' : 'bookmark_add'" /></q-item-section>
                <q-item-section>{{ entryOf(row).saved ? "Unsave" : "Save" }}</q-item-section>
              </q-item>
            </q-list>
          </q-menu>
        </q-btn>
      </template>
    </DataTable>

    <div v-else class="cards q-mt-sm pawn-scroll" :style="maxHeight ? { maxHeight } : undefined">
      <EntryCard
        v-for="e in entries"
        :key="e.key"
        :entry="e"
        :display="display"
        :compact="mode === 'compact'"
        @open="(url) => open(e, url)"
        @visit="() => visit(e)"
      >
        <template #actions>
          <q-btn flat dense round size="sm" icon="forum" aria-label="Discuss" @click="discuss([e])"><q-tooltip>Discuss in chat</q-tooltip></q-btn>
          <q-btn
            flat
            dense
            round
            size="sm"
            :icon="e.saved ? 'bookmark' : 'bookmark_border'"
            aria-label="Save"
            @click="pulses.mark(pulseId, e.saved ? 'unsave' : 'save', [e.key])"
          />
        </template>
      </EntryCard>
      <div v-if="!entries.length" class="empty">{{ loading ? "Loading…" : "Nothing here." }}</div>
    </div>
  </div>
</template>

<style scoped>
.pulse-block {
  min-width: 0;
}
.charts {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 8px;
}
.cards {
  border: 1px solid var(--pawn-border);
  overflow: auto;
}
.empty {
  color: var(--pawn-muted);
  padding: 12px 8px;
  font-size: 13px;
}
.badge {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 0 4px;
  border: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
  white-space: nowrap;
}
.badge.neon {
  color: var(--pawn-neon, var(--q-primary));
  border-color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 4px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 60%, transparent);
}
.badge.hot {
  color: var(--pawn-hot, var(--q-accent));
  border-color: var(--pawn-hot, var(--q-accent));
}
:deep(tr.unread td.t-title) {
  font-weight: 500;
}
:deep(tr:not(.unread) .title-link) {
  color: var(--pawn-muted);
}
:deep(tr.alerted) {
  box-shadow: inset 2px 0 0 var(--pawn-hot, var(--q-accent));
}
:deep(tr.fresh:not(.alerted)) {
  box-shadow: inset 2px 0 0 var(--pawn-neon, var(--q-primary));
}
:deep(tr.gone) {
  opacity: 0.55;
}
</style>
