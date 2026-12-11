<script setup lang="ts">
// Left rail of the Library console: shelves (smart filters with live counts),
// collections (user-ordered; drop rows on one to file them, drag one to
// reorder) and tags (click filters, counts).
import { computed, ref } from "vue";
import { Dialog } from "quasar";
import { api, type LibraryShelf } from "@/api";
import { DRAG_TYPE, SHELF_LABELS, positionBetween, withToken } from "@/lib/library";
import { useLibraryStore } from "@/stores/library";

const lib = useLibraryStore();
const SHELVES: { id: LibraryShelf; icon: string }[] = [
  { id: "intake", icon: "move_to_inbox" },
  { id: "all", icon: "local_library" },
  { id: "untagged", icon: "label_off" },
  { id: "duplicates", icon: "content_copy" },
  { id: "dead", icon: "link_off" },
  { id: "stale", icon: "hourglass_bottom" },
  { id: "listen", icon: "headphones" },
  { id: "music", icon: "library_music" },
  { id: "podcasts", icon: "podcasts" },
  { id: "archived", icon: "inventory_2" },
];

const dropTarget = ref("");
const dragCol = ref("");
const tagFilter = ref("");
const collections = computed(() => lib.counts?.collections ?? []);
const tags = computed(() => {
  const all = lib.counts?.tags ?? [];
  const f = tagFilter.value.trim().toLowerCase();
  return (f ? all.filter((t) => t.tag.includes(f)) : all).slice(0, 80);
});

function count(id: LibraryShelf): number {
  return lib.counts?.shelves?.[id] ?? 0;
}

function pickShelf(id: LibraryShelf): void {
  lib.mode = id === "duplicates" ? "duplicates" : "table";
  lib.setView({ shelf: id, collection: "" });
}

function pickCollection(name: string): void {
  lib.mode = "table";
  lib.setView({ collection: name });
}

function pickTag(tag: string): void {
  lib.mode = "table";
  lib.setView({ q: withToken(lib.view.q, "tag", tag) });
}

function onDragOver(ev: DragEvent, name: string): void {
  if (!ev.dataTransfer) return;
  if (ev.dataTransfer.types.includes(DRAG_TYPE) || (dragCol.value && dragCol.value !== name)) {
    ev.preventDefault();
    dropTarget.value = name;
  }
}

async function onDrop(ev: DragEvent, name: string): Promise<void> {
  dropTarget.value = "";
  const raw = ev.dataTransfer?.getData(DRAG_TYPE);
  if (raw) {
    ev.preventDefault();
    const ids = JSON.parse(raw) as string[];
    await lib.bulk("collection", { collection: name }, ids);
    return;
  }
  if (dragCol.value && dragCol.value !== name) {
    const list = collections.value;
    const to = list.findIndex((c) => c.name === name);
    const before = to > 0 ? list[to - 1].position : null;
    const moving = dragCol.value;
    dragCol.value = "";
    await api().libraryUpsertCollection({
      name: moving,
      position: positionBetween(before, list[to].position),
    });
    await lib.refreshCounts();
  }
}

function newCollection(): void {
  Dialog.create({
    title: "New collection",
    prompt: { model: "", type: "text", isValid: (v: string) => v.trim().length > 0 },
    cancel: true,
  }).onOk(async (name: string) => {
    await api().libraryUpsertCollection({ name: name.trim() });
    const ids = lib.targets();
    if (lib.selected.size && ids.length) await lib.bulk("collection", { collection: name.trim() }, ids);
    await lib.refreshCounts();
  });
}

function renameCollection(name: string): void {
  Dialog.create({
    title: "Rename collection",
    prompt: { model: name, type: "text", isValid: (v: string) => v.trim().length > 0 },
    cancel: true,
  }).onOk(async (next: string) => {
    await api().libraryUpsertCollection({ name, new_name: next.trim() });
    if (lib.view.collection === name) lib.setView({ collection: next.trim() });
    else await lib.refresh();
  });
}

function deleteCollection(name: string): void {
  Dialog.create({
    title: "Remove collection",
    message: `“${name}” goes away; its articles stay in the library.`,
    cancel: true,
  }).onOk(async () => {
    await api().libraryDeleteCollection(name);
    if (lib.view.collection === name) lib.setView({ collection: "", shelf: "all" });
    else await lib.refresh();
  });
}
</script>

<template>
  <nav class="rail">
    <div class="section-label rail__label">Shelves</div>
    <button
      v-for="s in SHELVES"
      :key="s.id"
      type="button"
      class="rail__row"
      :class="{
        'rail__row--on': !lib.view.collection && lib.view.shelf === s.id,
        'rail__row--alert': (s.id === 'dead' || s.id === 'untagged') && count(s.id) > 0,
      }"
      @click="pickShelf(s.id)"
    >
      <q-icon :name="s.icon" size="16px" />
      <span class="rail__name">{{ SHELF_LABELS[s.id] }}</span>
      <span class="count rail__count">{{ count(s.id) }}</span>
    </button>
    <div v-if="lib.counts?.listen_minutes" class="rail__hint age">{{ lib.counts.listen_minutes }} min to listen</div>

    <div class="section-label rail__label row items-center">
      <span class="col">Collections</span>
      <q-btn flat dense round size="xs" icon="add" @click="newCollection">
        <q-tooltip>New collection{{ lib.selected.size ? " with the selection" : "" }}</q-tooltip>
      </q-btn>
    </div>
    <div v-if="!collections.length" class="rail__empty">&gt; no shelves yet<span class="caret">_</span></div>
    <button
      v-for="c in collections"
      :key="c.name"
      type="button"
      class="rail__row"
      draggable="true"
      :class="{ 'rail__row--on': lib.view.collection === c.name, 'rail__row--drop': dropTarget === c.name }"
      @click="pickCollection(c.name)"
      @dragstart="dragCol = c.name"
      @dragend="dragCol = ''"
      @dragover="onDragOver($event, c.name)"
      @dragleave="dropTarget = ''"
      @drop="onDrop($event, c.name)"
    >
      <q-icon name="folder_special" size="16px" :style="c.color ? { color: c.color } : undefined" />
      <span class="rail__name ellipsis">{{ c.name }}</span>
      <span class="count rail__count">{{ c.count }}</span>
      <q-menu context-menu>
        <q-list dense>
          <q-item v-close-popup clickable @click="renameCollection(c.name)"><q-item-section>Rename</q-item-section></q-item>
          <q-item v-close-popup clickable @click="deleteCollection(c.name)"><q-item-section>Remove</q-item-section></q-item>
        </q-list>
      </q-menu>
    </button>

    <div class="section-label rail__label row items-center">
      <span class="col">Tags</span>
      <q-btn flat dense round size="xs" icon="cleaning_services" @click="lib.mode = 'tags'">
        <q-tooltip>Tag hygiene: rename, merge, delete</q-tooltip>
      </q-btn>
    </div>
    <q-input v-model="tagFilter" dense borderless placeholder="filter tags" class="rail__filter" />
    <div class="rail__tags">
      <button
        v-for="t in tags"
        :key="t.tag"
        type="button"
        class="tag-chip rail__tag"
        :class="{ 'rail__tag--on': lib.view.q.includes(`tag:${t.tag}`) }"
        @click="pickTag(t.tag)"
      >
        #{{ t.tag }} <span class="count">{{ t.count }}</span>
      </button>
    </div>
  </nav>
</template>

<style scoped>
.rail {
  height: 100%;
  overflow: auto;
  padding: 8px 6px 16px;
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.rail__label {
  margin: 12px 6px 4px;
  font-size: 11px;
  text-transform: uppercase;
}
.rail__label:first-child {
  margin-top: 2px;
}
.rail__row {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 4px 8px;
  border: 0;
  border-left: 2px solid transparent;
  border-radius: 3px;
  background: transparent;
  color: inherit;
  font: inherit;
  font-size: 13px;
  text-align: left;
  cursor: pointer;
}
.rail__row:hover {
  background: var(--pawn-hover);
}
.rail__row--on {
  background: var(--pawn-active);
  border-left-color: var(--pawn-neon, var(--q-primary));
}
.rail__row--drop {
  outline: 1px dashed var(--pawn-neon, var(--q-primary));
}
.rail__row--alert .rail__count {
  color: var(--pawn-hot, var(--q-negative));
}
.rail__name {
  flex: 1;
  min-width: 0;
}
.rail__count {
  font-size: 11px;
  color: var(--pawn-muted);
}
.rail__hint {
  padding: 2px 34px;
  font-size: 11px;
  color: var(--pawn-muted);
}
.rail__empty {
  padding: 2px 10px;
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-muted);
}
.caret {
  animation: rail-blink 1s steps(1) infinite;
}
.rail__filter {
  padding: 0 8px;
  font-size: 12px;
}
.rail__tags {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 2px 8px;
}
.rail__tag {
  border: 1px solid var(--pawn-border);
  border-radius: 3px;
  padding: 0 6px;
  background: var(--pawn-chip);
  color: inherit;
  font-size: 11px;
  cursor: pointer;
}
.rail__tag--on {
  border-color: var(--pawn-neon, var(--q-primary));
  color: var(--pawn-neon, var(--q-primary));
}
@keyframes rail-blink {
  50% {
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .caret {
    animation: none;
  }
}
body.pawn-skin-cyberpunk .rail__row {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .rail__row--on {
  box-shadow: inset 2px 0 10px -4px var(--pawn-neon);
}
</style>
