<script setup lang="ts">
// Library console (tab kind `library`, docs/LIBRARY.md#console): the operator's
// workbench for the saved-articles library. Shelves and collections on the
// left, a dense table in the middle, the focused entry on the right; a command
// bar (`tag:pqc site:schneier status:unread before:2026-11 words`) and a bulk
// bar for the selection. Keyboard first: j/k move, x select, space read,
// t tag, c collection, e archive, r read/unread, l listen, / filter, ? help.
import { computed, onMounted, ref, watch } from "vue";
import { Dialog } from "quasar";
import { Notify } from "quasar";
import { api, type LibraryItem } from "@/api";
import { errorText } from "@/lib/errors";
import { openPreview } from "@/lib/linkPreview";
import { parseQuery, withoutToken } from "@/lib/library";
import { loadJson, saveJson } from "@/lib/storage";
import { useLibraryStore } from "@/stores/library";
import { useTabsStore } from "@/stores/tabs";
import ResizeHandle from "@/components/ResizeHandle.vue";
import ShelfRail from "@/components/library/ShelfRail.vue";
import LibraryTable from "@/components/library/LibraryTable.vue";
import LibraryInspector from "@/components/library/LibraryInspector.vue";
import DuplicateResolver from "@/components/library/DuplicateResolver.vue";
import TagHygiene from "@/components/library/TagHygiene.vue";
import ListenButton from "@/components/library/ListenButton.vue";
import AddFromLink from "@/components/library/AddFromLink.vue";
import ListenView from "@/components/library/listen/ListenView.vue";
import { addToPlaylist } from "@/lib/playlistPicker";
import { useDeckStore } from "@/stores/deck";

const props = defineProps<{ tabId: string }>();
const lib = useLibraryStore();
const deck = useDeckStore();
/** The listening view hides the inspector until asked (the "info" button). */
const showInfo = ref(false);
const tabs = useTabsStore();
const query = ref(lib.view.q);
const queryInput = ref<{ focus: () => void } | null>(null);
const widths = ref(loadJson("library.widths", { rail: 220, insp: 380 }));
watch(widths, (w) => saveJson("library.widths", w), { deep: true });

const tokens = computed(() => parseQuery(lib.view.q).filter((t) => t.key));
const playlistName = computed(() => lib.playlists.find((p) => p.id === lib.view.playlist)?.name ?? "");
const shelfTitle = computed(() =>
  lib.view.playlist ? `LIST // ${playlistName.value}` : lib.view.collection ? `COL // ${lib.view.collection}` : `SHELF // ${lib.view.shelf}`,
);
const GROUPS = [
  { label: "No grouping", value: "" },
  { label: "Site", value: "site" },
  { label: "First tag", value: "tag" },
  { label: "Month", value: "month" },
  { label: "Collection", value: "collection" },
];

watch(
  () => lib.view.q,
  (q) => (query.value = q),
);
watch(
  () => lib.counts?.shelves?.intake,
  (n) => tabs.setStatus(props.tabId, { title: n ? `Library (${n})` : "Library" }),
);

onMounted(() => {
  if (lib.view.shelf === "duplicates") lib.mode = "duplicates";
  void lib.refresh();
});

function submitQuery(): void {
  lib.setView({ q: query.value.trim() });
}

function dropToken(raw: string): void {
  lib.setView({ q: withoutToken(lib.view.q, raw) });
}

/** Play, queue or file the selected rows' audio. */
function queueTargets(how: "play" | "next" | "add" | "playlist"): void {
  const ids = lib.targets().filter((id) => lib.items.find((i) => i.id === id)?.audio_path);
  if (!ids.length) return;
  if (how === "play") void deck.play(ids);
  else if (how === "playlist") void addToPlaylist(ids);
  else void deck.enqueue(ids, how);
}

function openItem(item: LibraryItem): void {
  if (item.kind === "audio") return void deck.play([item.id]);
  lib.click(item.id);
  lib.inspectorTab = "read";
}

function promptTags(remove = false): void {
  const ids = lib.targets();
  if (!ids.length) return;
  Dialog.create({
    title: remove ? `Remove tags · ${ids.length}` : `Add tags · ${ids.length}`,
    message: "Comma or space separated",
    prompt: { model: "", type: "text" },
    cancel: true,
  }).onOk((raw: string) => {
    const tags = raw.split(/[\s,]+/).map((t) => t.replace(/^#/, "").trim()).filter(Boolean);
    if (tags.length) void lib.bulk(remove ? "tag_remove" : "tag_add", { tags }, ids);
  });
}

function promptCollection(): void {
  const ids = lib.targets();
  if (!ids.length) return;
  const names = (lib.counts?.collections ?? []).map((c) => c.name);
  Dialog.create({
    title: `Move to collection · ${ids.length}`,
    message: names.length ? `Existing: ${names.join(", ")}. Empty removes it.` : "Name a new collection; empty removes it.",
    prompt: { model: lib.view.collection, type: "text" },
    cancel: true,
  }).onOk((name: string) => void lib.bulk("collection", { collection: name.trim() }, ids));
}

function confirmDelete(): void {
  const ids = lib.targets();
  if (!ids.length) return;
  Dialog.create({
    title: `Delete ${ids.length} article${ids.length === 1 ? "" : "s"}?`,
    message: "Removes the vault notes and narrations too. This cannot be undone; archive keeps them.",
    cancel: true,
    ok: { label: "Delete", color: "negative", flat: true },
  }).onOk(() => void lib.bulk("delete", { confirm: true }, ids));
}

function toggleRead(): void {
  const ids = lib.targets();
  if (!ids.length) return;
  const anyUnread = lib.items.some((i) => ids.includes(i.id) && i.status === "unread");
  void lib.bulk("status", { status: anyUnread ? "read" : "unread" }, ids);
}

async function checkLinks(): Promise<void> {
  const ids = lib.selected.size ? [...lib.selected] : undefined;
  try {
    await api().libraryCheck(ids);
    Notify.create({
      message: `Checking ${ids ? ids.length : "all"} link${ids?.length === 1 ? "" : "s"} in the background`,
      position: "bottom-right",
    });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
}

// Audio uploads (music, podcasts) become `audio` items, into the open collection.
const uploadInput = ref<HTMLInputElement | null>(null);
const uploading = ref(false);

async function uploadAudio(ev: Event): Promise<void> {
  const input = ev.target as HTMLInputElement;
  const files = [...(input.files ?? [])];
  input.value = "";
  if (!files.length) return;
  uploading.value = true;
  let added = 0;
  try {
    for (const file of files) {
      const got = await api().libraryUpload(file, { collection: lib.view.collection || undefined });
      if (got.created) added += 1;
    }
    Notify.create({
      message: `${added} track${added === 1 ? "" : "s"} added${files.length > added ? `, ${files.length - added} already there` : ""}`,
      position: "bottom-right",
    });
    await lib.refresh();
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    uploading.value = false;
  }
}

// "Add from link": podcast episodes (source card) or any page as an article.
const addLinkOpen = ref(false);

async function onLinkAdded(item: LibraryItem): Promise<void> {
  await lib.refresh();
  lib.focusId = item.id;
}

const inspector = ref<InstanceType<typeof LibraryInspector> | null>(null);

function renameFocused(): void {
  if (lib.focusId) void inspector.value?.startEdit();
}

function showHelp(): void {
  Dialog.create({
    title: "Library keys",
    html: true,
    message: `<pre style="font-family:var(--pawn-mono);font-size:12px;margin:0">j / k        move          J / K   extend selection
x            select        ⌘/ctrl a  select all
space        read it       enter     open the live page (or the book)
t / T        add / remove tags
c            move to collection
e            archive       r         read / unread
l            narrate       delete    delete (asks)
q / Q        add to queue / play next
p            add to a playlist
F2           rename (note and file follow)
/            filter        esc       clear selection
a            add from link (podcast episode or page)
?            this help</pre>`,
  });
}

function onKey(ev: KeyboardEvent): void {
  const el = ev.target as HTMLElement | null;
  if (el && (el.closest("input, textarea, [contenteditable=true], .q-field") || el.isContentEditable)) {
    if (ev.key === "Escape") (el as HTMLInputElement).blur?.();
    return;
  }
  // The listening view has its own keys.
  if (lib.mode !== "table" || lib.listening) return;
  const k = ev.key;
  const handled = (fn: () => void): void => {
    ev.preventDefault();
    fn();
  };
  if ((ev.ctrlKey || ev.metaKey) && k.toLowerCase() === "a") return handled(() => lib.selectAll());
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  switch (k) {
    case "j":
    case "ArrowDown":
      return handled(() => lib.move(1));
    case "k":
    case "ArrowUp":
      return handled(() => lib.move(-1));
    case "J":
      return handled(() => lib.move(1, true));
    case "K":
      return handled(() => lib.move(-1, true));
    case "x":
      return handled(() => lib.focusId && lib.toggle(lib.focusId));
    case " ":
      return handled(() => (lib.inspectorTab = lib.inspectorTab === "read" ? "info" : "read"));
    case "Enter":
      return handled(() => {
        if (lib.focused?.kind === "book") lib.inspectorTab = "read";
        else if (lib.focused) openPreview(lib.focused.url);
      });
    case "t":
      return handled(() => promptTags(false));
    case "T":
      return handled(() => promptTags(true));
    case "c":
      return handled(promptCollection);
    case "e":
      return handled(() => void lib.bulk("status", { status: "archived" }));
    case "r":
      return handled(toggleRead);
    case "l":
      return handled(() => void lib.bulk("narrate"));
    case "q":
      return handled(() => queueTargets("add"));
    case "Q":
      return handled(() => queueTargets("next"));
    case "p":
      return handled(() => queueTargets("playlist"));
    case "Delete":
      return handled(confirmDelete);
    case "F2":
      return handled(renameFocused);
    case "/":
      return handled(() => queryInput.value?.focus());
    case "?":
      return handled(showHelp);
    case "a":
      return handled(() => (addLinkOpen.value = true));
    case "Escape":
      return handled(() => (lib.selected = new Set()));
  }
}
</script>

<template>
  <div class="libp" tabindex="0" @keydown="onKey">
    <header class="libp__bar">
      <span class="libp__sigil">{{ shelfTitle }}</span>
      <span class="count libp__total">· {{ lib.total }}</span>
      <q-input
        ref="queryInput"
        v-model="query"
        dense
        borderless
        class="libp__query"
        placeholder="filter… (tag:x site:y status:unread before:2026-11)"
        @keydown.enter.prevent="submitQuery"
        @keydown.escape="query = lib.view.q"
      >
        <template #prepend><q-icon name="terminal" size="16px" /></template>
        <template #append>
          <q-icon v-if="query" name="close" size="14px" class="cursor-pointer" @click="(query = ''), submitQuery()" />
        </template>
      </q-input>
      <span v-for="t in tokens" :key="t.raw" class="tag-chip libp__token">
        {{ t.raw }} <q-icon name="close" size="11px" class="cursor-pointer" @click="dropToken(t.raw)" />
      </span>
      <div class="col" />
      <q-btn
        v-if="lib.view.collection && lib.items.some((i) => i.kind === 'audio')"
        flat
        dense
        round
        size="sm"
        :icon="lib.view.table ? 'grid_view' : 'table_rows'"
        :aria-label="lib.view.table ? 'Listening view' : 'Table view'"
        @click="lib.setView({ table: !lib.view.table })"
      />
      <q-btn v-if="lib.listening" flat dense round size="sm" icon="info" aria-label="Details" @click="showInfo = !showInfo" />
      <q-select
        v-if="!lib.listening"
        :model-value="lib.view.group"
        dense
        borderless
        emit-value
        map-options
        options-dense
        :options="GROUPS"
        class="libp__group"
        @update:model-value="(g) => lib.setView({ group: g })"
      />
      <q-btn flat dense round size="sm" icon="cleaning_services" @click="lib.mode = 'tags'"><q-tooltip>Tag hygiene</q-tooltip></q-btn>
      <q-btn flat dense round size="sm" icon="content_copy" @click="lib.mode = 'duplicates'"><q-tooltip>Duplicate resolver</q-tooltip></q-btn>
      <q-btn flat dense round size="sm" icon="travel_explore" @click="checkLinks">
        <q-tooltip>Check links ({{ lib.selected.size ? "selection" : "all" }}): marks dead, moved and changed pages</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="add_link" @click="addLinkOpen = true">
        <q-tooltip>Add from link: a podcast episode (Spotify, Apple, RSS…) or any web page (a)</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="upload" :loading="uploading" @click="uploadInput?.click()">
        <q-tooltip>Add audio (music, podcasts){{ lib.view.collection ? ` to ${lib.view.collection}` : "" }}</q-tooltip>
      </q-btn>
      <input ref="uploadInput" type="file" accept="audio/*,.mp3,.m4a,.ogg,.opus,.flac,.wav,.aac,.webm" multiple hidden @change="uploadAudio" />
      <q-btn flat dense round size="sm" icon="refresh" :loading="lib.loading" @click="lib.refresh()" />
      <q-btn flat dense round size="sm" icon="keyboard" @click="showHelp"><q-tooltip>Keys (?)</q-tooltip></q-btn>
    </header>

    <AddFromLink v-model="addLinkOpen" :collection="lib.view.collection || undefined" @added="onLinkAdded" />

    <div v-if="lib.selected.size" class="libp__bulk">
      <span class="libp__bulk-count">{{ lib.selected.size }} SELECTED</span>
      <q-btn flat dense no-caps size="sm" icon="play_arrow" label="Play" @click="queueTargets('play')" />
      <q-btn flat dense no-caps size="sm" icon="add_to_queue" label="Queue" @click="queueTargets('add')" />
      <q-btn flat dense no-caps size="sm" icon="playlist_add" label="Playlist" @click="queueTargets('playlist')" />
      <q-btn flat dense no-caps size="sm" icon="sell" label="Tag" @click="promptTags(false)" />
      <q-btn flat dense no-caps size="sm" icon="label_off" label="Untag" @click="promptTags(true)" />
      <q-btn flat dense no-caps size="sm" icon="folder_special" label="Collection" @click="promptCollection" />
      <q-btn flat dense no-caps size="sm" icon="done" label="Read" @click="lib.bulk('status', { status: 'read' })" />
      <q-btn flat dense no-caps size="sm" icon="mark_email_unread" label="Unread" @click="lib.bulk('status', { status: 'unread' })" />
      <q-btn flat dense no-caps size="sm" icon="inventory_2" label="Archive" @click="lib.bulk('status', { status: 'archived' })" />
      <q-btn flat dense no-caps size="sm" icon="auto_fix_high" label="Re-tag" @click="lib.bulk('enrich')" />
      <ListenButton icon="graphic_eq" label="Narrate" @listen="(lang, voice) => lib.bulk('narrate', { ...(lang && { lang }), ...(voice && { voice }) })" />
      <q-btn flat dense no-caps size="sm" icon="delete_outline" label="Delete" color="negative" @click="confirmDelete" />
      <div class="col" />
      <q-btn flat dense round size="sm" icon="close" @click="lib.selected = new Set()" />
    </div>

    <div v-if="lib.error" class="libp__error">&gt; {{ lib.error }}</div>

    <div class="libp__main">
      <div class="libp__rail" :style="{ width: `${widths.rail}px` }">
        <ShelfRail />
        <ResizeHandle v-model:width="widths.rail" side="left" :min="160" :max="360" :reset="220" />
      </div>
      <div class="libp__center">
        <ListenView v-if="lib.mode === 'table' && lib.listening" />
        <LibraryTable v-else-if="lib.mode === 'table'" @open="openItem" />
        <DuplicateResolver v-else-if="lib.mode === 'duplicates'" />
        <TagHygiene v-else />
      </div>
      <div v-if="!lib.listening || showInfo" class="libp__insp" :style="{ width: `${widths.insp}px` }">
        <ResizeHandle v-model:width="widths.insp" side="right" :min="280" :max="760" :reset="380" />
        <LibraryInspector ref="inspector" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.libp {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  outline: none;
  background: var(--pawn-bg);
}
.libp__bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 2px 10px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  min-height: 38px;
  flex-wrap: wrap;
}
.libp__sigil {
  font-family: var(--pawn-mono);
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--pawn-neon, var(--q-primary));
}
.libp__total {
  font-size: 11px;
  color: var(--pawn-muted);
  margin-right: 8px;
}
.libp__query :deep(input::placeholder) {
  color: var(--pawn-muted);
  opacity: 0.6;
}
.libp__query {
  flex: 1 1 280px;
  max-width: 520px;
  font-family: var(--pawn-mono);
  font-size: 12px;
}
.libp__token {
  border: 1px solid var(--pawn-border);
  padding: 0 6px;
  font-size: 11px;
}
.libp__group {
  width: 130px;
  font-size: 12px;
}
.libp__bulk {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 2px 10px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-active);
}
.libp__bulk-count {
  font-family: var(--pawn-mono);
  font-size: 11px;
  letter-spacing: 0.12em;
  color: var(--pawn-hot, var(--q-secondary));
  margin-right: 8px;
}
.libp__error {
  padding: 4px 12px;
  font-family: var(--pawn-mono);
  font-size: 12px;
  color: var(--pawn-danger);
}
.libp__main {
  flex: 1;
  min-height: 0;
  display: flex;
}
.libp__rail,
.libp__insp {
  position: relative;
  flex: none;
  min-height: 0;
}
.libp__rail {
  border-right: 1px solid var(--pawn-border);
}
.libp__center {
  flex: 1;
  min-width: 0;
  min-height: 0;
}
@media (max-width: 900px) {
  .libp__rail {
    display: none;
  }
  .libp__insp {
    width: 300px !important;
  }
}
@media (max-width: 640px) {
  .libp__insp {
    display: none;
  }
}
body.pawn-skin-cyberpunk.body--dark .libp__sigil {
  text-shadow: 0 0 8px color-mix(in srgb, var(--pawn-neon) 60%, transparent);
}
body.pawn-skin-cyberpunk .libp__bulk {
  border-bottom-color: var(--pawn-hot);
  box-shadow: inset 0 -1px 0 var(--pawn-hot);
}
</style>
