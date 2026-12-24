<script setup lang="ts">
// The Library's listening view (docs/LIBRARY.md#listening-view): cover grids
// for albums, artists and collections, the track list, one collection or one
// playlist. It takes the article table's place for Music, Podcasts, playlists
// and collections that hold tracks.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type PlaylistDetail } from "@/api";
import SegmentedControl from "@/components/SegmentedControl.vue";
import CoverArt from "@/components/deck/CoverArt.vue";
import { errorText } from "@/lib/errors";
import { groupTracks, type ListenGroup, type ListenGroupKind } from "@/lib/listen";
import { runLength, totalSeconds } from "@/lib/queue";
import { loadString, saveString } from "@/lib/storage";
import { useDeckStore } from "@/stores/deck";
import { useLibraryStore } from "@/stores/library";
import TrackList, { type TrackRow } from "./TrackList.vue";

type Tab = ListenGroupKind | "tracks";

const lib = useLibraryStore();
const deck = useDeckStore();
const tab = ref<Tab>(loadString("listen.tab", "albums") as Tab);
const open = ref("");
const list = ref<PlaylistDetail | null>(null);
watch(tab, (t) => {
  saveString("listen.tab", t);
  open.value = "";
});
watch(
  () => [lib.view.shelf, lib.view.collection, lib.view.playlist],
  () => (open.value = ""),
);

const TABS: { value: Tab; label: string }[] = [
  { value: "albums", label: "Albums" },
  { value: "artists", label: "Artists" },
  { value: "tracks", label: "Tracks" },
  { value: "collections", label: "Collections" },
];

const tracks = computed(() => lib.items.filter((i) => i.audio_path));
const groups = computed<ListenGroup[]>(() => (tab.value === "tracks" ? [] : groupTracks(tracks.value, tab.value)));
const openGroup = computed(() => groups.value.find((g) => g.id === open.value) ?? null);
/** One collection from the rail, a group opened in the grid, or all tracks. */
const single = computed(() => !!lib.view.collection);
const showGrid = computed(() => !lib.view.playlist && !single.value && tab.value !== "tracks" && !openGroup.value);

const rows = computed<TrackRow[]>(() => {
  if (lib.view.playlist) return (list.value?.entries ?? []).map((e) => ({ key: e.entry_id, item: e.item }));
  const items = single.value ? lib.items : (openGroup.value?.tracks ?? tracks.value);
  return items.map((item) => ({ key: item.id, item }));
});

const header = computed(() => {
  if (lib.view.playlist) return list.value ? { name: list.value.name, sub: "Playlist", cover: list.value.cover_url ?? "" } : null;
  if (single.value) return { name: lib.view.collection, sub: "Collection", cover: lib.items.find((i) => i.cover_url)?.cover_url ?? "" };
  const g = openGroup.value;
  return g ? { name: g.name, sub: g.sub, cover: g.cover_url } : null;
});

const playable = computed(() => rows.value.filter((r) => r.item.audio_path).map((r) => r.item.id));
const length = computed(() => runLength(totalSeconds(rows.value.map((r) => ({ seconds: r.item.audio_seconds })))));

// ── the open playlist ──

async function loadList(): Promise<void> {
  const id = lib.view.playlist;
  if (!id) {
    list.value = null;
    return;
  }
  try {
    list.value = await api().libraryPlaylist(id);
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
    lib.setView({ shelf: "music", collection: "" });
  }
}

// The rail's counts change when anything is added or removed elsewhere.
watch(() => [lib.view.playlist, lib.playlists], loadList, { immediate: true });
onBeforeUnmount(() => (list.value = null));

async function change(work: () => Promise<PlaylistDetail>): Promise<void> {
  try {
    list.value = await work();
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
  await lib.refreshPlaylists();
}

function onMove(key: string, after: string): void {
  const id = lib.view.playlist;
  void change(() => api().libraryPlaylistMove(id, key, after));
}

function onRemove(keys: string[]): void {
  const id = lib.view.playlist;
  void change(() => api().libraryPlaylistRemove(id, keys));
}

function play(ids: string[], shuffle = false): void {
  if (!ids.length) return;
  const order = shuffle ? [...ids].sort(() => Math.random() - 0.5) : ids;
  void deck.play(order);
}
</script>

<template>
  <div class="lv pawn-scroll">
    <div v-if="!lib.view.playlist && !single" class="lv__tabs">
      <SegmentedControl v-model="tab" :options="TABS" size="sm" aria-label="Group tracks by" />
    </div>

    <div v-if="header" class="lv__head">
      <q-btn v-if="openGroup" flat dense round icon="arrow_back" aria-label="Back to the grid" @click="open = ''" />
      <CoverArt class="lv__headcover" :url="header.cover" :seed="`${header.name}|${header.sub}`" :size="88" />
      <div class="lv__headtext">
        <div class="section-label">{{ header.sub || "Album" }}</div>
        <div class="lv__name ellipsis">{{ header.name }}</div>
        <div class="lv__stats">{{ rows.length }} track{{ rows.length === 1 ? "" : "s" }} · {{ length }}</div>
        <div class="lv__actions">
          <q-btn outline dense no-caps size="sm" icon="play_arrow" label="Play" :disable="!playable.length" @click="play(playable)" />
          <q-btn flat dense no-caps size="sm" icon="shuffle" label="Shuffle" :disable="!playable.length" @click="play(playable, true)" />
          <q-btn flat dense no-caps size="sm" icon="add_to_queue" label="Queue" :disable="!playable.length" @click="deck.enqueue(playable)" />
        </div>
      </div>
    </div>

    <div v-if="showGrid" class="lv__grid">
      <div v-for="g in groups" :key="g.id" class="lv__card">
        <button type="button" class="lv__open" :aria-label="`Open ${g.name}`" @click="open = g.id">
          <CoverArt class="lv__cover" :url="g.cover_url" :seed="`${g.name}|${g.sub}`" />
          <span class="lv__title ellipsis">{{ g.name }}</span>
          <span class="lv__sub ellipsis">{{ g.sub || `${g.tracks.length} track${g.tracks.length === 1 ? "" : "s"}` }}</span>
        </button>
        <q-btn round dense icon="play_arrow" class="lv__play" :aria-label="`Play ${g.name}`" @click="play(g.tracks.map((t) => t.id))" />
      </div>
    </div>

    <TrackList v-else-if="rows.length" :rows="rows" :playlist="!!lib.view.playlist" @move="onMove" @remove="onRemove" />

    <div v-if="!rows.length && !lib.loading && !showGrid" class="lv__empty">
      &gt; {{ lib.view.playlist ? "empty playlist: drag tracks onto it in the rail" : "nothing to play here" }}<span class="caret">_</span>
    </div>
    <div v-if="showGrid && !groups.length && !lib.loading" class="lv__empty">&gt; no tracks yet: upload some<span class="caret">_</span></div>
  </div>
</template>

<style scoped>
.lv {
  height: 100%;
  overflow: auto;
}
.lv__tabs {
  padding: 8px 10px 4px;
}
.lv__head {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--pawn-border);
}
.lv__headtext {
  min-width: 0;
}
.lv__name {
  font-size: 18px;
  font-weight: 600;
}
.lv__stats {
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
  margin-bottom: 6px;
}
.lv__actions {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.lv__grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 14px;
  padding: 10px 12px 24px;
}
.lv__card {
  position: relative;
  min-width: 0;
}
.lv__open {
  display: flex;
  flex-direction: column;
  width: 100%;
  border: 0;
  background: transparent;
  color: inherit;
  padding: 0;
  text-align: left;
  cursor: pointer;
}
.lv__cover {
  width: 100%;
  border: 1px solid var(--pawn-border);
}
.lv__title {
  margin-top: 6px;
  font-size: 13px;
  font-weight: 600;
}
.lv__sub {
  font-size: 11px;
  color: var(--pawn-muted);
}
.lv__play {
  position: absolute;
  right: 8px;
  bottom: 46px;
  background: var(--pawn-bg);
  color: var(--pawn-neon, var(--q-primary));
  border: 1px solid currentColor;
  opacity: 0;
}
.lv__card:hover .lv__play,
.lv__play:focus-visible {
  opacity: 1;
}
@media (pointer: coarse) {
  .lv__play {
    opacity: 1;
  }
}
.lv__empty {
  padding: 24px;
  font: 12px var(--pawn-mono);
  color: var(--pawn-muted);
}
body.pawn-skin-cyberpunk .lv__cover {
  clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%);
  transition: filter 0.15s;
}
body.pawn-skin-cyberpunk .lv__card:hover .lv__cover {
  border-color: var(--pawn-neon);
  filter: saturate(1.25) brightness(1.08);
}
body.pawn-skin-cyberpunk .lv__card:hover .lv__title {
  color: var(--pawn-neon);
}
body.pawn-skin-cyberpunk .lv__name {
  font-family: var(--pawn-mono);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
body.pawn-skin-cyberpunk .lv__play {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .lv__play {
  box-shadow: 0 0 10px var(--pawn-neon);
}
</style>
