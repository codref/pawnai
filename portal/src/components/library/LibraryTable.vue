<script setup lang="ts">
// The Library console's table: a dense, sortable, virtual-scrolled readout.
// Click selects (shift extends, ctrl/⌘ toggles), the checkbox toggles, double
// click opens the reader. Rows drag onto a collection in the rail; inside a
// collection they drag to reorder. Optional grouping by site / tag / month /
// collection inserts group header rows.
import { computed, ref } from "vue";
import type { LibraryItem } from "@/api";
import { DRAG_TYPE, ageLabel, clock, ledOf, positionBetween, withToken } from "@/lib/library";
import { useLibraryStore } from "@/stores/library";

const emit = defineEmits<{ (e: "open", item: LibraryItem): void }>();
const lib = useLibraryStore();

const COLUMNS: { key: string; label: string; sort?: string; cls: string }[] = [
  { key: "title", label: "Title", sort: "title", cls: "c-title" },
  { key: "site", label: "Src", sort: "site", cls: "c-site" },
  { key: "tags", label: "Tags", cls: "c-tags" },
  { key: "saved", label: "Saved", sort: "saved", cls: "c-age" },
  { key: "read", label: "Read", sort: "read", cls: "c-age" },
  { key: "words", label: "Min", sort: "words", cls: "c-num" },
  { key: "audio", label: "Aud", cls: "c-icon" },
  { key: "relevance", label: "Rel", sort: "relevance", cls: "c-rel" },
  { key: "enrich", label: "Enr", cls: "c-icon" },
];

type Row = { kind: "group"; key: string; label: string; count: number } | { kind: "item"; item: LibraryItem };

const rows = computed<Row[]>(() => {
  const g = lib.view.group;
  if (!g) return lib.items.map((item) => ({ kind: "item", item }));
  const groups = new Map<string, LibraryItem[]>();
  for (const it of lib.items) {
    const keys =
      g === "site"
        ? [it.site || "—"]
        : g === "collection"
          ? [it.collection || "no collection"]
          : g === "month"
            ? [(it.saved_at ?? "").slice(0, 7) || "—"]
            : it.tags.length
              ? it.tags.slice(0, 1)
              : ["untagged"];
    for (const k of keys) groups.set(k, [...(groups.get(k) ?? []), it]);
  }
  const out: Row[] = [];
  for (const [k, list] of [...groups].sort((a, b) => (g === "month" ? b[0].localeCompare(a[0]) : a[0].localeCompare(b[0])))) {
    out.push({ kind: "group", key: `g:${k}`, label: k, count: list.length });
    for (const item of list) out.push({ kind: "item", item });
  }
  return out;
});

const allChecked = computed(() => lib.items.length > 0 && lib.selected.size === lib.items.length);
const reorderable = computed(() => !!lib.view.collection && !lib.view.group);
const dropBefore = ref("");

function sortBy(key?: string): void {
  if (!key) return;
  const same = lib.view.sort === key;
  lib.setView({ sort: key, desc: same ? !lib.view.desc : key !== "title" && key !== "site" });
}

function onRowClick(ev: MouseEvent, item: LibraryItem): void {
  lib.click(item.id, { shift: ev.shiftKey, toggle: ev.ctrlKey || ev.metaKey });
}

function onDragStart(ev: DragEvent, item: LibraryItem): void {
  if (!ev.dataTransfer) return;
  const ids = lib.selected.has(item.id) ? [...lib.selected] : [item.id];
  ev.dataTransfer.setData(DRAG_TYPE, JSON.stringify(ids));
  ev.dataTransfer.effectAllowed = "move";
}

function onDragOver(ev: DragEvent, item: LibraryItem): void {
  if (!reorderable.value || !ev.dataTransfer?.types.includes(DRAG_TYPE)) return;
  ev.preventDefault();
  dropBefore.value = item.id;
}

async function onDrop(ev: DragEvent, item: LibraryItem): Promise<void> {
  dropBefore.value = "";
  const raw = ev.dataTransfer?.getData(DRAG_TYPE);
  if (!reorderable.value || !raw) return;
  ev.preventDefault();
  const moving = (JSON.parse(raw) as string[]).filter((id) => id !== item.id);
  const list = lib.items.filter((i) => !moving.includes(i.id));
  const at = list.findIndex((i) => i.id === item.id);
  let before = at > 0 ? list[at - 1].position : null;
  const after = list[at]?.position ?? null;
  for (const id of moving) {
    const pos = positionBetween(before, after);
    await lib.patch(id, { position: pos });
    before = pos;
  }
  await lib.refresh();
}

function tagClick(ev: MouseEvent, tag: string): void {
  ev.stopPropagation();
  lib.setView({ q: withToken(lib.view.q, "tag", tag) });
}

function relWidth(r: number | null): string {
  return `${Math.round((r ?? 0) * 100)}%`;
}
</script>

<template>
  <div class="lt">
    <div class="lt__head">
      <span class="c-check">
        <q-checkbox dense size="xs" :model-value="allChecked" @update:model-value="lib.selectAll()" />
      </span>
      <span class="c-led" />
      <button
        v-for="c in COLUMNS"
        :key="c.key"
        type="button"
        class="lt__th"
        :class="[c.cls, { 'lt__th--sort': lib.view.sort === c.sort }]"
        :disabled="!c.sort"
        @click="sortBy(c.sort)"
      >
        {{ c.label }}
        <q-icon v-if="c.sort && lib.view.sort === c.sort" :name="lib.view.desc ? 'arrow_downward' : 'arrow_upward'" size="11px" />
      </button>
    </div>

    <div v-if="!lib.items.length && !lib.loading" class="lt__empty">
      <span>&gt; shelf clear<span class="caret">_</span></span>
      <span v-if="lib.view.q" class="age">no match for “{{ lib.view.q }}”</span>
    </div>

    <q-virtual-scroll
      v-else
      class="lt__body"
      :items="rows"
      :virtual-scroll-item-size="34"
      separator
      v-slot="{ item: row }"
    >
      <div v-if="row.kind === 'group'" :key="row.key" class="lt__group section-label">
        {{ row.label }} <span class="count">· {{ row.count }}</span>
      </div>
      <div
        v-else
        :key="row.item.id"
        class="lt__row"
        :class="{
          'lt__row--sel': lib.selected.has(row.item.id),
          'lt__row--focus': lib.focusId === row.item.id,
          'lt__row--archived': row.item.status === 'archived',
          'lt__row--drop': dropBefore === row.item.id,
        }"
        draggable="true"
        :data-id="row.item.id"
        @click="onRowClick($event, row.item)"
        @dblclick="emit('open', row.item)"
        @dragstart="onDragStart($event, row.item)"
        @dragover="onDragOver($event, row.item)"
        @dragleave="dropBefore = ''"
        @drop="onDrop($event, row.item)"
      >
        <span class="c-check" @click.stop>
          <q-checkbox dense size="xs" :model-value="lib.selected.has(row.item.id)" @update:model-value="lib.toggle(row.item.id)" />
        </span>
        <span class="c-led"><span class="led" :class="`led--${ledOf(row.item)}`" /></span>
        <span class="c-title">
          <span class="lt__title ellipsis" :class="{ 'lt__title--unread': row.item.status === 'unread' }">{{ row.item.title }}</span>
          <span v-if="row.item.kind === 'book'" class="lt__flag">{{ (row.item.book?.format || "book").toUpperCase() }}</span>
          <span v-if="row.item.duplicate_of" class="lt__flag">DUP</span>
          <span v-if="row.item.check_status && row.item.check_status !== 'ok'" class="lt__flag lt__flag--hot">{{ row.item.check_status.toUpperCase() }}</span>
        </span>
        <span class="c-site ellipsis age">{{ row.item.site }}</span>
        <span class="c-tags">
          <button
            v-for="t in row.item.tags.slice(0, 4)"
            :key="t"
            type="button"
            class="tag-chip lt__tag"
            :class="{ 'lt__tag--auto': row.item.auto_tags.includes(t) }"
            @click="tagClick($event, t)"
          >
            {{ t }}
          </button>
          <span v-if="row.item.tags.length > 4" class="age">+{{ row.item.tags.length - 4 }}</span>
        </span>
        <span class="c-age age">{{ ageLabel(row.item.saved_at) }}</span>
        <span class="c-age age">{{ ageLabel(row.item.read_at) }}</span>
        <span class="c-num age">{{ row.item.reading_minutes || "" }}</span>
        <span class="c-icon">
          <q-icon v-if="row.item.audio_path" name="headphones" size="14px" class="text-neon">
            <q-tooltip>{{ clock(row.item.audio_seconds) }} narration</q-tooltip>
          </q-icon>
          <q-spinner-bars v-else-if="row.item.narration_status !== 'none' && row.item.narration_status !== 'failed'" size="12px" />
        </span>
        <span class="c-rel">
          <span v-if="row.item.relevance !== null" class="rel"><span class="rel__bar" :style="{ width: relWidth(row.item.relevance) }" /></span>
        </span>
        <span class="c-icon">
          <q-spinner-dots v-if="row.item.enrich_status === 'running' || row.item.enrich_status === 'pending'" size="14px" />
          <q-icon v-else-if="row.item.enrich_status === 'failed'" name="error_outline" size="14px" color="negative" />
          <q-icon v-else name="check" size="12px" class="text-muted" />
        </span>
      </div>
    </q-virtual-scroll>
  </div>
</template>

<style scoped>
.lt {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  font-size: 13px;
  container-type: inline-size;
}
.lt__head,
.lt__row {
  display: grid;
  grid-template-columns: 28px 16px minmax(180px, 1fr) 120px minmax(120px, 220px) 44px 44px 36px 30px 52px 30px;
  align-items: center;
  column-gap: 6px;
  padding: 0 8px;
}
/* Narrow table: drop the least useful columns first (read age, relevance,
   enrich state, then source and minutes). Tags stay; titles get the room. */
@container (max-width: 860px) {
  .lt__head,
  .lt__row {
    grid-template-columns: 28px 16px minmax(160px, 1fr) 100px minmax(90px, 160px) 40px 36px 30px;
  }
  .lt__head > :nth-child(7),
  .lt__row > :nth-child(7),
  .lt__head > :nth-child(10),
  .lt__row > :nth-child(10),
  .lt__head > :nth-child(11),
  .lt__row > :nth-child(11) {
    display: none;
  }
}
@container (max-width: 600px) {
  .lt__head,
  .lt__row {
    grid-template-columns: 28px 16px minmax(120px, 1fr) minmax(70px, 120px) 36px 26px;
  }
  .lt__head > :nth-child(4),
  .lt__row > :nth-child(4),
  .lt__head > :nth-child(8),
  .lt__row > :nth-child(8) {
    display: none;
  }
}
.lt__head {
  height: 30px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  font-family: var(--pawn-mono);
  font-size: 10px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--pawn-muted);
}
.lt__th {
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  text-align: left;
  padding: 0;
  cursor: pointer;
  white-space: nowrap;
}
.lt__th:disabled {
  cursor: default;
}
.lt__th--sort {
  color: var(--pawn-neon, var(--q-primary));
}
.lt__body {
  flex: 1;
  min-height: 0;
  overflow-x: hidden;
}
.lt__row {
  position: relative;
  height: 34px;
  cursor: default;
  border-left: 2px solid transparent;
}
.lt__row:hover {
  background: var(--pawn-hover);
}
.lt__row--sel {
  background: var(--pawn-active);
}
.lt__row--focus {
  border-left-color: var(--pawn-neon, var(--q-primary));
}
.lt__row--archived {
  opacity: 0.55;
}
.lt__row--drop {
  box-shadow: inset 0 2px 0 var(--pawn-neon, var(--q-primary));
}
.lt__group {
  padding: 8px 12px 4px;
  font-size: 11px;
  text-transform: uppercase;
  background: var(--pawn-bg);
}
.c-title {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.lt__title {
  min-width: 0;
}
.lt__title--unread {
  font-weight: 600;
}
.lt__flag {
  font-family: var(--pawn-mono);
  font-size: 9px;
  letter-spacing: 0.08em;
  padding: 0 4px;
  border: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
}
.lt__flag--hot {
  color: var(--pawn-hot, var(--q-negative));
  border-color: currentColor;
}
.c-tags {
  display: flex;
  gap: 3px;
  overflow: hidden;
  white-space: nowrap;
}
.lt__tag {
  border: 1px solid var(--pawn-border);
  border-radius: 3px;
  background: var(--pawn-chip);
  color: inherit;
  font-size: 11px;
  padding: 0 5px;
  cursor: pointer;
}
.lt__tag--auto {
  border-style: dashed;
}
.c-age,
.c-num,
.c-site {
  font-size: 11px;
  color: var(--pawn-muted);
}
.c-icon {
  text-align: center;
}
.led {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--pawn-muted);
  opacity: 0.4;
}
.led--unread {
  background: var(--pawn-neon, var(--q-primary));
  opacity: 1;
}
.led--fresh {
  background: var(--pawn-hot, var(--q-secondary));
  opacity: 1;
}
.led--dead {
  background: var(--pawn-danger);
  opacity: 1;
}
.led--busy {
  background: var(--q-warning);
  opacity: 1;
  animation: led-pulse 1.2s ease-in-out infinite;
}
.rel {
  display: block;
  height: 4px;
  background: var(--pawn-chip);
}
.rel__bar {
  display: block;
  height: 100%;
  background: var(--pawn-neon, var(--q-primary));
}
.lt__empty {
  flex: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 6px;
  font-family: var(--pawn-mono);
  color: var(--pawn-muted);
}
.caret {
  animation: lt-blink 1s steps(1) infinite;
}
.text-neon {
  color: var(--pawn-neon, var(--q-primary));
}
.text-muted {
  color: var(--pawn-muted);
}
@keyframes lt-blink {
  50% {
    opacity: 0;
  }
}
@keyframes led-pulse {
  50% {
    opacity: 0.35;
  }
}
@keyframes lt-scan {
  from {
    background-position: -40% 0;
  }
  to {
    background-position: 140% 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .caret,
  .led--busy {
    animation: none;
  }
  body.pawn-skin-cyberpunk.body--dark .lt__row--focus::after {
    animation: none;
  }
}
/* Cyberpunk: glowing LEDs, a neon rail on the focused row and a faint scan sweep. */
body.pawn-skin-cyberpunk .lt__tag {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .led--unread,
body.pawn-skin-cyberpunk.body--dark .led--fresh,
body.pawn-skin-cyberpunk.body--dark .led--dead {
  box-shadow: 0 0 6px currentColor, 0 0 8px var(--pawn-neon);
}
body.pawn-skin-cyberpunk.body--dark .led--fresh {
  box-shadow: 0 0 8px var(--pawn-hot);
}
body.pawn-skin-cyberpunk.body--dark .led--dead {
  box-shadow: 0 0 8px var(--pawn-danger);
}
body.pawn-skin-cyberpunk.body--dark .lt__row--focus {
  box-shadow: inset 3px 0 12px -6px var(--pawn-neon);
}
body.pawn-skin-cyberpunk.body--dark .lt__row--focus::after {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(90deg, transparent, color-mix(in srgb, var(--pawn-neon) 7%, transparent), transparent);
  background-size: 40% 100%;
  background-repeat: no-repeat;
  animation: lt-scan 2.6s linear infinite;
}
body.pawn-skin-cyberpunk .lt__th--sort {
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon) 50%, transparent);
}
</style>
