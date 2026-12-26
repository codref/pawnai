<script setup lang="ts">
// The Deck (docs/LIBRARY.md#player): the one player of the portal, floating
// above every tab. Three sizes (chip, bar, console); the console holds the
// cover, the spectrum and the shared queue. Narrow screens get a bottom bar
// and a full-height console. Sound and state live in stores/deck.ts.
import { computed, ref, watch } from "vue";
import { useQuasar } from "quasar";
import { confirmAction, promptText } from "@/lib/dialogs";
import { errorText } from "@/lib/errors";
import { api } from "@/api";
import { runLength, totalSeconds, trackTime } from "@/lib/queue";
import { loadJson, saveJson } from "@/lib/storage";
import { useDeckStore } from "@/stores/deck";
import { useLibraryStore } from "@/stores/library";
import CoverArt from "./CoverArt.vue";
import DeckSpectrum from "./DeckSpectrum.vue";

type Corner = "br" | "bl" | "tr" | "tl";

const deck = useDeckStore();
const lib = useLibraryStore();
const $q = useQuasar();
const narrow = computed(() => $q.screen.lt.md);
const mode = computed(() => deck.prefs.mode);
const corner = ref<Corner>(loadJson("deck.corner", "br" as Corner));
const queueHeight = ref(loadJson("deck.queueHeight", 220));
const root = ref<HTMLElement | null>(null);
const drag = ref<{ x: number; y: number } | null>(null);
const cursor = ref(0);
const dragKey = ref("");
const dropKey = ref("");

const cur = computed(() => deck.current);
const seed = computed(() => `${cur.value?.album || cur.value?.title}|${cur.value?.artist}`);
const progress = computed(() => (deck.length ? Math.min(100, (deck.time / deck.length) * 100) : 0));
const ticks = computed(() =>
  deck.length ? (cur.value?.chapters ?? []).map((c) => ({ left: (c.start_s / deck.length) * 100, at: c.start_s, title: c.title })) : [],
);
const summary = computed(() => `${deck.entries.length} track${deck.entries.length === 1 ? "" : "s"} · ${runLength(totalSeconds(deck.entries))}`);
const shuffle = computed(() => !!deck.state?.shuffle);
const repeat = computed(() => deck.state?.repeat ?? "off");
const RATES = [1, 1.25, 1.5, 2, 0.9];

watch(
  () => deck.current?.key,
  () => (cursor.value = Math.max(0, deck.state?.index ?? 0)),
);

function setMode(m: "chip" | "bar" | "console"): void {
  deck.prefs.mode = m;
}

function cycleRate(): void {
  deck.setRate(RATES[(RATES.indexOf(deck.prefs.rate) + 1) % RATES.length]);
}

function cycleRepeat(): void {
  const next = { off: "all", all: "one", one: "off" } as const;
  void deck.setRepeat(next[repeat.value]);
}

async function close(): Promise<void> {
  if (deck.entries.length > 1) {
    const ok = await confirmAction("Clear the queue?", `Stops playback and empties the queue (${summary.value}) on every device.`, "Clear");
    if (!ok) return;
  }
  await deck.clear();
}

async function saveAsPlaylist(): Promise<void> {
  const name = await promptText("Save queue as playlist", "", { label: "Name" });
  if (!name) return;
  try {
    await api().libraryPlaylistCreate(name, deck.entries.map((e) => e.item_id));
    $q.notify({ message: `Playlist “${name}” saved`, position: "bottom-right", timeout: 2000 });
    await lib.refreshPlaylists();
  } catch (e) {
    $q.notify({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
}

// ── drag the header; it snaps to the nearest corner ──

function startDrag(ev: PointerEvent): void {
  if (narrow.value || (ev.target as HTMLElement).closest("button")) return;
  const el = root.value;
  if (!el) return;
  const rect = el.getBoundingClientRect();
  const dx = ev.clientX - rect.left;
  const dy = ev.clientY - rect.top;
  const move = (e: PointerEvent): void => {
    drag.value = { x: e.clientX - dx, y: e.clientY - dy };
  };
  const up = (e: PointerEvent): void => {
    window.removeEventListener("pointermove", move);
    if (drag.value) {
      corner.value = `${e.clientY < window.innerHeight / 2 ? "t" : "b"}${e.clientX < window.innerWidth / 2 ? "l" : "r"}` as Corner;
      saveJson("deck.corner", corner.value);
    }
    drag.value = null;
  };
  window.addEventListener("pointermove", move);
  window.addEventListener("pointerup", up, { once: true });
}

function rememberHeight(ev: PointerEvent): void {
  const h = (ev.currentTarget as HTMLElement).offsetHeight;
  if (h && h !== queueHeight.value) {
    queueHeight.value = h;
    saveJson("deck.queueHeight", h);
  }
}

function scrub(ev: MouseEvent): void {
  const r = (ev.currentTarget as HTMLElement).getBoundingClientRect();
  if (deck.length) deck.seek(((ev.clientX - r.left) / r.width) * deck.length);
}

// ── queue drag ──

function onDrop(before: string): void {
  if (dragKey.value && dragKey.value !== before) void deck.move(dragKey.value, before);
  dragKey.value = dropKey.value = "";
}

// ── keys, only while the Deck has focus ──

function onKey(ev: KeyboardEvent): void {
  const onButton = !!(ev.target as HTMLElement).closest("button, [role=slider]");
  const run = (fn: () => void): void => {
    ev.preventDefault();
    ev.stopPropagation();
    fn();
  };
  const entry = deck.entries[cursor.value];
  switch (ev.key) {
    case " ":
      return onButton ? undefined : run(() => deck.toggle());
    case "ArrowLeft":
      return run(() => (ev.shiftKey ? void deck.skip(-1) : deck.nudge(-10)));
    case "ArrowRight":
      return run(() => (ev.shiftKey ? void deck.skip(1) : deck.nudge(10)));
    case "ArrowUp":
      return run(() => (cursor.value = Math.max(0, cursor.value - 1)));
    case "ArrowDown":
      return run(() => (cursor.value = Math.min(deck.entries.length - 1, cursor.value + 1)));
    case "Enter":
      return onButton ? undefined : run(() => entry && void deck.jump(entry.key));
    case "Delete":
      return run(() => entry && void deck.remove([entry.key]));
    case "Escape":
      return run(() => setMode(mode.value === "console" ? "bar" : "chip"));
  }
}
</script>

<template>
  <template v-if="deck.visible && cur">
    <!-- narrow screens: a footer bar that pushes the page up -->
    <q-footer v-if="narrow && mode !== 'console'" class="deck-foot">
      <div class="deck deck--foot">
        <span class="deck__line" :style="{ width: `${progress}%` }" />
        <CoverArt :url="cur.cover_url" :seed="seed" :size="40" />
        <button type="button" class="deck__meta" @click="setMode('console')">
          <span class="deck__title ellipsis">{{ cur.title }}</span>
          <span class="deck__sub ellipsis">{{ deck.holderName ? `on ${deck.holderName}` : cur.artist }}</span>
        </button>
        <q-btn v-if="!deck.mine && deck.state?.holder" flat dense no-caps class="deck__here" label="Play here" @click="deck.playHere()" />
        <q-btn flat round :icon="deck.sounding ? 'pause' : 'play_arrow'" aria-label="Play or pause" @click="deck.toggle()" />
        <q-btn flat round icon="skip_next" aria-label="Next track" @click="deck.skip(1)" />
      </div>
    </q-footer>

    <button
      v-else-if="!narrow && mode === 'chip'"
      type="button"
      class="deck deck--chip"
      :class="[`deck--${corner}`, { 'deck--playing': deck.sounding }]"
      :aria-label="`Show the player: ${cur.title}`"
      @click="setMode('bar')"
    >
      <span class="deck__levels" aria-hidden="true"><i /><i /><i /></span>
      <span>♪ {{ trackTime(deck.time) }}</span>
    </button>

    <section
      v-else
      ref="root"
      class="deck"
      :class="[narrow ? 'deck--sheet' : `deck--${mode} deck--${corner}`, { 'deck--playing': deck.sounding, 'deck--drag': drag }]"
      :style="drag ? { left: `${drag.x}px`, top: `${drag.y}px`, right: 'auto', bottom: 'auto' } : undefined"
      tabindex="0"
      aria-label="Player"
      @keydown="onKey"
    >
      <header class="deck__head" @pointerdown="startDrag">
        <span class="deck__label">// DECK</span>
        <span v-if="deck.holderName" class="deck__holder ellipsis">
          {{ deck.state?.state === "playing" ? "▶" : "❚❚" }} ON {{ deck.holderName }}
        </span>
        <q-btn v-if="!deck.mine && deck.state?.holder" flat dense no-caps size="sm" class="deck__here" label="Play here" @click="deck.playHere()" />
        <span class="col" />
        <q-btn
          v-if="!narrow"
          flat
          dense
          round
          size="sm"
          :icon="mode === 'console' ? 'unfold_less' : 'queue_music'"
          :aria-label="mode === 'console' ? 'Hide the queue' : 'Show the queue'"
          @click="setMode(mode === 'console' ? 'bar' : 'console')"
        />
        <q-btn flat dense round size="sm" :icon="narrow ? 'expand_more' : 'minimize'" aria-label="Collapse" @click="setMode(narrow ? 'bar' : 'chip')" />
        <q-btn flat dense round size="sm" icon="close" aria-label="Stop and clear" @click="close" />
      </header>

      <button v-if="deck.needsTap" type="button" class="deck__tap" @click="deck.toggle()">
        <q-icon name="touch_app" size="18px" /> Press to play
      </button>
      <div v-if="deck.problem" class="deck__problem" role="alert">&gt; {{ deck.problem }}</div>

      <div class="deck__now">
        <CoverArt :key="cur.item_id" class="deck__cover" :url="cur.cover_url" :seed="seed" :size="mode === 'console' || narrow ? 96 : 48" />
        <div class="deck__meta">
          <span :key="cur.key" class="deck__title ellipsis" :title="cur.title">{{ cur.title }}</span>
          <span class="deck__sub ellipsis">{{ [cur.artist, cur.album].filter(Boolean).join(" · ") }}</span>
          <DeckSpectrum v-if="mode === 'console' || narrow" :audio="deck.audio" :playing="deck.sounding" :local="deck.mine" />
        </div>
      </div>

      <div class="deck__seek">
        <span class="deck__time">{{ trackTime(deck.time) }}</span>
        <div
          class="deck__bar"
          role="slider"
          tabindex="0"
          aria-label="Position"
          :aria-valuemin="0"
          :aria-valuemax="Math.round(deck.length)"
          :aria-valuenow="Math.round(deck.time)"
          @click="scrub"
        >
          <span class="deck__fill" :style="{ width: `${progress}%` }" />
          <span class="deck__head-dot" :style="{ left: `${progress}%` }" />
          <span v-for="t in ticks" :key="t.at" class="deck__tick" :style="{ left: `${t.left}%` }" :title="t.title" />
        </div>
        <span class="deck__time">{{ trackTime(deck.length) }}</span>
      </div>

      <div class="deck__keys">
        <q-btn flat dense round size="sm" icon="shuffle" :class="{ 'deck__on': shuffle }" :aria-pressed="shuffle" aria-label="Shuffle" @click="deck.setShuffle(!shuffle)" />
        <q-btn flat dense round icon="skip_previous" aria-label="Previous track" @click="deck.skip(-1)" />
        <q-btn flat round class="deck__play" :icon="deck.sounding ? 'pause' : 'play_arrow'" aria-label="Play or pause" @click="deck.toggle()" />
        <q-btn flat dense round icon="skip_next" aria-label="Next track" @click="deck.skip(1)" />
        <q-btn flat dense round size="sm" :icon="repeat === 'one' ? 'repeat_one' : 'repeat'" :class="{ 'deck__on': repeat !== 'off' }" :aria-label="`Repeat: ${repeat}`" @click="cycleRepeat" />
        <span class="col" />
        <q-slider
          v-if="!narrow"
          class="deck__volume"
          :min="0"
          :max="1"
          :step="0.05"
          :model-value="deck.prefs.volume"
          aria-label="Volume"
          @update:model-value="(v) => deck.setVolume(v ?? 1)"
        />
        <button type="button" class="deck__rate" aria-label="Playback speed" @click="cycleRate">{{ deck.prefs.rate }}×</button>
      </div>

      <template v-if="mode === 'console' || narrow">
        <div class="deck__qhead">
          <span class="deck__label">// QUEUE</span>
          <span class="deck__count">{{ summary }}</span>
          <span class="col" />
          <q-btn flat dense round size="sm" icon="playlist_add" aria-label="Save as playlist" @click="saveAsPlaylist"><q-tooltip>Save as playlist</q-tooltip></q-btn>
          <q-btn flat dense round size="sm" icon="playlist_remove" aria-label="Clear played" @click="deck.clearPlayed()"><q-tooltip>Clear played</q-tooltip></q-btn>
        </div>
        <ol class="deck__queue pawn-scroll" :style="narrow ? undefined : { height: `${queueHeight}px` }" @pointerup="rememberHeight">
          <li
            v-for="(e, i) in deck.entries"
            :key="e.key"
            class="deck__row"
            :class="{
              'deck__row--on': i === deck.state?.index,
              'deck__row--past': i < (deck.state?.index ?? 0),
              'deck__row--cursor': i === cursor,
              'deck__row--drop': dropKey === e.key,
            }"
            draggable="true"
            @click="cursor = i"
            @dblclick="deck.jump(e.key)"
            @dragstart="dragKey = e.key"
            @dragend="dragKey = dropKey = ''"
            @dragover.prevent="dragKey && (dropKey = e.key)"
            @drop.prevent="onDrop(e.key)"
          >
            <span class="deck__num">{{ i === deck.state?.index ? "▶" : String(i + 1).padStart(2, "0") }}</span>
            <span class="deck__rtitle ellipsis">{{ e.title }}<span v-if="!e.audio" class="deck__wait"> · narrating</span></span>
            <span class="deck__time">{{ trackTime(e.seconds) }}</span>
            <q-btn flat dense round size="xs" icon="close" class="deck__x" aria-label="Remove from queue" @click.stop="deck.remove([e.key])" />
          </li>
        </ol>
      </template>
    </section>
  </template>
</template>

<style scoped>
.deck {
  --deck-neon: var(--pawn-neon, var(--q-primary));
  --deck-hot: var(--pawn-hot, var(--q-secondary));
  --deck-bg: var(--pawn-bg);
  color: inherit;
  outline: none;
}
.deck--bar,
.deck--console,
.deck--chip {
  position: fixed;
  z-index: 2900;
  background: var(--deck-bg);
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.3);
}
.deck--bar,
.deck--console {
  width: min(400px, calc(100vw - 24px));
  max-height: calc(100vh - 70px);
  display: flex;
  flex-direction: column;
}
.deck--br {
  right: 16px;
  bottom: 16px;
}
.deck--bl {
  left: 16px;
  bottom: 16px;
}
.deck--tr {
  right: 16px;
  top: 58px;
}
.deck--tl {
  left: 16px;
  top: 58px;
}
.deck--sheet {
  position: fixed;
  inset: 0;
  z-index: 3200;
  background: var(--deck-bg);
  display: flex;
  flex-direction: column;
}
.deck--chip {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  font: 500 12px var(--pawn-mono);
  cursor: pointer;
}
.deck__levels {
  display: inline-flex;
  align-items: flex-end;
  gap: 2px;
  height: 12px;
}
.deck__levels i {
  width: 3px;
  height: 4px;
  background: var(--deck-neon);
}
.deck--playing .deck__levels i {
  animation: deck-level 0.7s ease-in-out infinite alternate;
}
.deck__levels i:nth-child(2) {
  animation-delay: 0.2s !important;
}
.deck__levels i:nth-child(3) {
  animation-delay: 0.4s !important;
}
@keyframes deck-level {
  to {
    height: 12px;
  }
}
.deck__head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 2px 8px;
  border-bottom: 1px solid var(--pawn-border);
  cursor: move;
  user-select: none;
  touch-action: none;
}
.deck--sheet .deck__head {
  cursor: default;
  padding: 8px;
}
.deck__label {
  font: 600 11px var(--pawn-mono);
  letter-spacing: 0.16em;
  color: var(--deck-neon);
}
.deck__holder {
  font: 500 11px var(--pawn-mono);
  text-transform: uppercase;
  color: var(--deck-hot);
  max-width: 150px;
}
.deck__here {
  color: var(--deck-hot);
  border: 1px solid currentColor;
}
.deck__tap {
  margin: 8px 10px 0;
  padding: 8px;
  border: 1px solid var(--deck-hot);
  background: transparent;
  color: var(--deck-hot);
  font: 600 12px var(--pawn-mono);
  text-transform: uppercase;
  cursor: pointer;
}
.deck__problem {
  padding: 4px 10px;
  font: 12px var(--pawn-mono);
  color: var(--pawn-danger);
}
.deck__now {
  display: flex;
  gap: 10px;
  padding: 10px 10px 4px;
  min-width: 0;
}
.deck__meta {
  display: flex;
  flex-direction: column;
  flex: 1;
  min-width: 0;
  text-align: left;
  background: none;
  border: 0;
  color: inherit;
  padding: 0;
}
.deck__title {
  font-weight: 600;
  font-size: 14px;
}
.deck__sub {
  font-size: 12px;
  color: var(--pawn-muted);
}
.deck__seek {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 4px 10px;
}
.deck__time {
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
  font-variant-numeric: tabular-nums;
}
.deck__bar {
  position: relative;
  flex: 1;
  height: 14px;
  cursor: pointer;
}
.deck__bar::before,
.deck__fill {
  content: "";
  position: absolute;
  left: 0;
  top: 5px;
  height: 4px;
}
.deck__bar::before {
  right: 0;
  background: var(--pawn-chip);
}
.deck__fill {
  background: var(--deck-neon);
}
.deck__head-dot {
  position: absolute;
  top: 2px;
  width: 3px;
  height: 10px;
  margin-left: -1px;
  background: var(--deck-hot);
}
.deck__tick {
  position: absolute;
  top: 3px;
  width: 1px;
  height: 8px;
  background: var(--pawn-muted);
}
.deck__keys {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 0 8px 6px;
}
.deck__play {
  color: var(--deck-neon);
  border: 1px solid var(--deck-neon);
}
.deck__on {
  color: var(--deck-hot);
}
.deck__volume {
  width: 80px;
  margin-right: 8px;
  color: var(--deck-neon);
}
.deck__rate {
  border: 1px solid var(--pawn-border);
  background: transparent;
  color: var(--pawn-muted);
  font: 500 11px var(--pawn-mono);
  min-width: 40px;
  padding: 3px 4px;
  cursor: pointer;
}
.deck__qhead {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 2px 10px;
  border-top: 1px solid var(--pawn-border);
}
.deck__count {
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
}
.deck__queue {
  list-style: none;
  margin: 0;
  padding: 0 0 6px;
  overflow: auto;
  resize: vertical;
  min-height: 80px;
}
.deck--sheet .deck__queue {
  flex: 1;
  resize: none;
}
.deck__row {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 3px 8px 3px 10px;
  cursor: pointer;
  border-top: 2px solid transparent;
}
.deck__row:hover {
  background: var(--pawn-hover);
}
.deck__row--on {
  background: var(--pawn-active);
  box-shadow: inset 2px 0 0 var(--deck-neon);
}
.deck__row--past {
  opacity: 0.5;
}
.deck--sheet .deck__row {
  padding-top: 8px;
  padding-bottom: 8px;
}
.deck:focus-within .deck__row--cursor {
  outline: 1px dashed var(--pawn-border);
  outline-offset: -1px;
}
.deck__row--drop {
  border-top-color: var(--deck-hot);
}
.deck__num {
  width: 2ch;
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
}
.deck__rtitle {
  flex: 1;
  min-width: 0;
  font-size: 13px;
}
.deck__wait {
  color: var(--deck-hot);
  font: 11px var(--pawn-mono);
}
.deck__x {
  opacity: 0.4;
}
.deck__row:hover .deck__x {
  opacity: 1;
}
.deck-foot {
  background: var(--pawn-bg);
  color: inherit;
  border-top: 1px solid var(--pawn-border);
}
.deck--foot {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
  position: relative;
}
.deck__line {
  position: absolute;
  top: -1px;
  left: 0;
  height: 2px;
  background: var(--deck-neon);
}

/* ── Cyberpunk: notched neon frame, scanned cover, glitch on track change ── */
body.pawn-skin-cyberpunk .deck--bar,
body.pawn-skin-cyberpunk .deck--console,
body.pawn-skin-cyberpunk .deck--chip {
  border-radius: 0;
  border-color: color-mix(in srgb, var(--pawn-neon) 55%, transparent);
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
  background:
    linear-gradient(160deg, color-mix(in srgb, var(--pawn-neon) 9%, transparent), transparent 40%),
    var(--pawn-bg);
}
/* A clip path cuts box-shadow away, so the glow is a filter. */
body.pawn-skin-cyberpunk.body--dark .deck--bar,
body.pawn-skin-cyberpunk.body--dark .deck--console,
body.pawn-skin-cyberpunk.body--dark .deck--chip {
  box-shadow: inset 0 0 24px color-mix(in srgb, var(--pawn-neon) 9%, transparent);
  filter: drop-shadow(0 0 10px color-mix(in srgb, var(--pawn-neon) 35%, transparent));
}
body.pawn-skin-cyberpunk .deck__head {
  background: color-mix(in srgb, var(--pawn-neon) 7%, transparent);
}
body.pawn-skin-cyberpunk.body--dark .deck__label {
  text-shadow: 0 0 8px var(--pawn-neon);
}
body.pawn-skin-cyberpunk .deck__title {
  font-family: var(--pawn-mono);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  animation: deck-glitch 0.2s steps(3) 1;
}
body.pawn-skin-cyberpunk .deck__cover {
  outline: 1px solid color-mix(in srgb, var(--pawn-neon) 60%, transparent);
  clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
}
body.pawn-skin-cyberpunk .deck__cover::after {
  content: "";
  position: absolute;
  inset: 0;
  background:
    linear-gradient(to bottom, transparent 40%, color-mix(in srgb, var(--pawn-neon) 55%, transparent) 50%, transparent 60%),
    repeating-linear-gradient(to bottom, transparent 0 2px, rgba(0, 0, 0, 0.22) 2px 3px);
  background-size: 100% 300%, auto;
  background-position: 0 100%, 0 0;
  background-repeat: no-repeat, repeat;
  animation: deck-scan 0.7s ease-out 1;
}
body.pawn-skin-cyberpunk .deck__bar::before {
  background: repeating-linear-gradient(90deg, var(--pawn-chip) 0 5px, transparent 5px 7px);
}
body.pawn-skin-cyberpunk .deck__fill {
  background: repeating-linear-gradient(90deg, var(--pawn-neon) 0 5px, transparent 5px 7px);
}
body.pawn-skin-cyberpunk.body--dark .deck__head-dot {
  box-shadow: 0 0 8px var(--pawn-hot), 0 0 2px var(--pawn-hot);
}
body.pawn-skin-cyberpunk .deck__play {
  border-radius: 0;
  clip-path: polygon(8px 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%, 0 8px);
  background: color-mix(in srgb, var(--pawn-neon) 14%, transparent);
}
body.pawn-skin-cyberpunk .deck__here,
body.pawn-skin-cyberpunk .deck__tap,
body.pawn-skin-cyberpunk .deck__rate {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .deck__row--on .deck__num {
  color: var(--pawn-neon);
  text-shadow: 0 0 8px var(--pawn-neon);
}
body.pawn-skin-cyberpunk .deck-foot {
  border-top-color: var(--pawn-neon);
}
@keyframes deck-glitch {
  0% {
    transform: translateX(-3px);
    text-shadow: 3px 0 var(--pawn-hot), -3px 0 var(--pawn-neon);
  }
  50% {
    transform: translateX(2px);
    text-shadow: -2px 0 var(--pawn-hot), 2px 0 var(--pawn-neon);
  }
  100% {
    transform: none;
    text-shadow: none;
  }
}
@keyframes deck-scan {
  from {
    background-position: 0 0, 0 0;
  }
  to {
    background-position: 0 100%, 0 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .deck--playing .deck__levels i {
    animation: none;
    height: 8px;
  }
  body.pawn-skin-cyberpunk .deck__title,
  body.pawn-skin-cyberpunk .deck__cover::after {
    animation: none;
  }
}
</style>
