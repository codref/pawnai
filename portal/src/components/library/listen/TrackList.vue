<script setup lang="ts">
// The listening view's track list: play from here, queue, file into
// playlists, and (inside a playlist) drag to reorder. Keys: j/k move, x
// select, enter play, q queue, Q play next, p playlist, delete take off.
import { computed, ref, watch } from "vue";
import type { LibraryItem } from "@/api";
import { DRAG_TYPE, clickSelect } from "@/lib/library";
import { addToPlaylist } from "@/lib/playlistPicker";
import { trackTime } from "@/lib/queue";
import { useDeckStore } from "@/stores/deck";
import { useLibraryStore } from "@/stores/library";

export interface TrackRow {
  /** Unique in the list (a playlist may hold a track twice). */
  key: string;
  item: LibraryItem;
}

const props = defineProps<{ rows: TrackRow[]; playlist?: boolean }>();
const emit = defineEmits<{ move: [key: string, after: string]; remove: [keys: string[]] }>();

const deck = useDeckStore();
const lib = useLibraryStore();
const selected = ref<Set<string>>(new Set());
const anchor = ref(-1);
const focus = ref(0);
const dragKey = ref("");
const dropKey = ref("");
const keys = computed(() => props.rows.map((r) => r.key));

watch(keys, (next) => {
  selected.value = new Set([...selected.value].filter((k) => next.includes(k)));
  focus.value = Math.min(focus.value, Math.max(0, next.length - 1));
});

/** The playlists each item is in, as coloured dots. */
const listsOf = computed(() => {
  const map = new Map<string, { name: string; color: string }[]>();
  for (const p of lib.playlists) {
    for (const id of new Set(p.item_ids)) map.set(id, [...(map.get(id) ?? []), p]);
  }
  return map;
});

function chosen(): TrackRow[] {
  if (selected.value.size) return props.rows.filter((r) => selected.value.has(r.key));
  return props.rows[focus.value] ? [props.rows[focus.value]] : [];
}

const ids = (rows: TrackRow[]): string[] => rows.filter((r) => r.item.audio_path).map((r) => r.item.id);

function playFrom(index: number): void {
  const playable = props.rows.filter((r) => r.item.audio_path);
  const at = playable.findIndex((r) => r.key === props.rows[index]?.key);
  void deck.play(
    playable.map((r) => r.item.id),
    Math.max(0, at),
  );
}

function click(ev: MouseEvent, index: number): void {
  const out = clickSelect(keys.value, selected.value, anchor.value, index, { shift: ev.shiftKey, toggle: ev.ctrlKey || ev.metaKey });
  selected.value = out.selected;
  anchor.value = out.anchor;
  focus.value = index;
  lib.focusId = props.rows[index].item.id;
}

function onDragStart(ev: DragEvent, row: TrackRow): void {
  if (!ev.dataTransfer) return;
  dragKey.value = row.key;
  const rows = selected.value.has(row.key) ? chosen() : [row];
  ev.dataTransfer.setData(DRAG_TYPE, JSON.stringify(rows.map((r) => r.item.id)));
  ev.dataTransfer.effectAllowed = "copyMove";
}

function onDrop(row: TrackRow): void {
  const moving = dragKey.value;
  dragKey.value = dropKey.value = "";
  if (!props.playlist || !moving || moving === row.key) return;
  // Dropped on a row: the track goes in front of it.
  const rest = keys.value.filter((k) => k !== moving);
  emit("move", moving, rest[rest.indexOf(row.key) - 1] ?? "");
}

function onKey(ev: KeyboardEvent): void {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const run = (fn: () => void): void => {
    ev.preventDefault();
    ev.stopPropagation();
    fn();
  };
  const move = (d: number): void => {
    focus.value = Math.min(props.rows.length - 1, Math.max(0, focus.value + d));
  };
  switch (ev.key) {
    case "j":
    case "ArrowDown":
      return run(() => move(1));
    case "k":
    case "ArrowUp":
      return run(() => move(-1));
    case "x":
      return run(() => {
        const key = keys.value[focus.value];
        const next = new Set(selected.value);
        if (!next.delete(key)) next.add(key);
        selected.value = next;
      });
    case "Enter":
      return run(() => playFrom(focus.value));
    case "q":
      return run(() => void deck.enqueue(ids(chosen())));
    case "Q":
      return run(() => void deck.enqueue(ids(chosen()), "next"));
    case "p":
      return run(() => void addToPlaylist(chosen().map((r) => r.item.id)));
    case "Delete":
      return props.playlist ? run(() => emit("remove", chosen().map((r) => r.key))) : undefined;
    case "Escape":
      return run(() => (selected.value = new Set()));
  }
}
</script>

<template>
  <div class="tl" tabindex="0" role="listbox" aria-label="Tracks" @keydown="onKey">
    <div
      v-for="(row, i) in rows"
      :key="row.key"
      class="tl__row"
      role="option"
      :aria-selected="selected.has(row.key)"
      :class="{
        'tl__row--on': deck.current?.item_id === row.item.id,
        'tl__row--sel': selected.has(row.key),
        'tl__row--focus': i === focus,
        'tl__row--drop': dropKey === row.key,
      }"
      draggable="true"
      @click="click($event, i)"
      @dblclick="playFrom(i)"
      @dragstart="onDragStart($event, row)"
      @dragend="dragKey = dropKey = ''"
      @dragover="playlist && dragKey && ($event.preventDefault(), (dropKey = row.key))"
      @drop.prevent="onDrop(row)"
    >
      <span class="tl__num">
        <span v-if="deck.current?.item_id === row.item.id" class="tl__levels" :class="{ 'tl__levels--on': deck.sounding }"><i /><i /><i /></span>
        <template v-else>{{ String(i + 1).padStart(2, "0") }}</template>
      </span>
      <q-btn flat dense round size="xs" icon="play_arrow" class="tl__play" :aria-label="`Play ${row.item.title}`" @click.stop="playFrom(i)" />
      <span class="tl__title ellipsis">{{ row.item.title }}</span>
      <span class="tl__artist ellipsis">{{ row.item.artist || row.item.author }}</span>
      <span class="tl__album ellipsis">{{ row.item.album || row.item.site }}</span>
      <span class="tl__dots">
        <i v-for="p in listsOf.get(row.item.id) ?? []" :key="p.name" :title="p.name" :style="{ background: `var(--pawn-sw-${p.color || 'steel'})` }" />
      </span>
      <span class="tl__time">{{ trackTime(row.item.audio_seconds) }}</span>
      <q-btn flat dense round size="xs" icon="more_horiz" class="tl__more" aria-label="Track actions" @click.stop>
        <q-menu>
          <q-list dense>
            <q-item v-close-popup clickable @click="deck.enqueue([row.item.id], 'next')"><q-item-section>Play next</q-item-section></q-item>
            <q-item v-close-popup clickable @click="deck.enqueue([row.item.id])"><q-item-section>Add to queue</q-item-section></q-item>
            <q-item v-close-popup clickable @click="addToPlaylist([row.item.id])"><q-item-section>Add to playlist…</q-item-section></q-item>
            <q-item v-if="playlist" v-close-popup clickable @click="emit('remove', [row.key])"><q-item-section>Remove from playlist</q-item-section></q-item>
          </q-list>
        </q-menu>
      </q-btn>
    </div>
  </div>
</template>

<style scoped>
.tl {
  outline: none;
  padding-bottom: 8px;
}
.tl__row {
  display: grid;
  grid-template-columns: 3ch 28px minmax(0, 3fr) minmax(0, 2fr) minmax(0, 2fr) 44px 56px 28px;
  align-items: center;
  gap: 8px;
  padding: 2px 10px;
  min-height: 34px;
  cursor: pointer;
  border-top: 2px solid transparent;
  font-size: 13px;
}
@media (max-width: 800px) {
  .tl__row {
    grid-template-columns: 3ch 28px minmax(0, 3fr) minmax(0, 2fr) 56px 28px;
  }
  .tl__album,
  .tl__dots {
    display: none;
  }
}
.tl__row:hover {
  background: var(--pawn-hover);
}
.tl__row--sel {
  background: var(--pawn-active);
}
.tl:focus .tl__row--focus {
  box-shadow: inset 0 0 0 1px var(--pawn-neon, var(--q-primary));
}
.tl__row--on {
  box-shadow: inset 2px 0 0 var(--pawn-neon, var(--q-primary));
}
.tl__row--on .tl__title {
  color: var(--pawn-ink, var(--q-primary));
  font-weight: 600;
}
.tl__row--drop {
  border-top-color: var(--pawn-hot, var(--q-secondary));
}
.tl__num,
.tl__time {
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
  font-variant-numeric: tabular-nums;
}
.tl__time {
  text-align: right;
}
.tl__artist,
.tl__album {
  color: var(--pawn-muted);
}
.tl__play,
.tl__more {
  opacity: 0;
}
.tl__row:hover .tl__play,
.tl__row:hover .tl__more,
.tl__row--focus .tl__more,
.tl__play:focus-visible,
.tl__more:focus-visible {
  opacity: 1;
}
@media (pointer: coarse) {
  .tl__play,
  .tl__more {
    opacity: 1;
  }
}
.tl__dots {
  display: flex;
  gap: 3px;
}
.tl__dots i {
  width: 6px;
  height: 6px;
}
.tl__levels {
  display: inline-flex;
  align-items: flex-end;
  gap: 2px;
  height: 11px;
}
.tl__levels i {
  width: 3px;
  height: 5px;
  background: var(--pawn-neon, var(--q-primary));
}
.tl__levels--on i {
  animation: tl-level 0.7s ease-in-out infinite alternate;
}
.tl__levels--on i:nth-child(2) {
  animation-delay: 0.25s;
}
.tl__levels--on i:nth-child(3) {
  animation-delay: 0.45s;
}
@keyframes tl-level {
  to {
    height: 11px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .tl__levels--on i {
    animation: none;
    height: 8px;
  }
}
body.pawn-skin-cyberpunk .tl__row--on {
  background: linear-gradient(90deg, color-mix(in srgb, var(--pawn-neon) 16%, transparent), transparent 70%);
}
body.pawn-skin-cyberpunk.body--dark .tl__levels i {
  box-shadow: 0 0 6px var(--pawn-neon);
}
</style>
