<script setup lang="ts">
// The library's handle on one item's audio (docs/LIBRARY.md#listen). The sound
// itself plays in the floating Deck (stores/deck.ts), so it goes on when this
// row or tab goes away; here are play, play next and add to queue. While a
// narration is being made it shows a segmented progress bar
// (writing → speaking n/m).
import { computed } from "vue";
import { clock, narrationFailure } from "@/lib/library";
import { useDeckStore } from "@/stores/deck";
import ListenButton from "@/components/library/ListenButton.vue";

const props = defineProps<{
  itemId: string;
  hasAudio: boolean;
  status: string;
  /** The item's activity log; the last "[listen] failed: …" line says why. */
  log?: string[];
  seconds?: number | null;
  compact?: boolean;
}>();
const emit = defineEmits<{ (e: "narrate", lang: string, voice: string): void }>();

const deck = useDeckStore();
const isCurrent = computed(() => deck.current?.item_id === props.itemId);
const playing = computed(() => isCurrent.value && deck.sounding);
const total = computed(() => (isCurrent.value && deck.length ? deck.length : (props.seconds ?? 0)));
const at = computed(() => (isCurrent.value ? deck.time : 0));

const progress = computed(() => {
  const s = props.status || "none";
  if (s === "queued") return { label: "queued", done: 0, total: 1 };
  if (s === "writing") return { label: "writing script", done: 0, total: 1 };
  if (s === "loading voice") return { label: "loading voice", done: 0, total: 1 };
  const m = /^speaking (\d+)\/(\d+)$/.exec(s);
  if (m) return { label: `synth ${m[1]}/${m[2]}`, done: Number(m[1]), total: Number(m[2]) + 1 };
  return null;
});

const failure = computed(() => narrationFailure(props.log));

function toggle(): void {
  if (!props.hasAudio) return;
  if (isCurrent.value) deck.toggle();
  else void deck.play([props.itemId]);
}

function seek(ev: MouseEvent): void {
  if (!isCurrent.value || !total.value) return;
  const r = (ev.currentTarget as HTMLElement).getBoundingClientRect();
  deck.seek(((ev.clientX - r.left) / r.width) * total.value);
}

/** Jump to `seconds` and play (chapters). */
function seekTo(seconds: number): void {
  if (!props.hasAudio) return;
  if (!isCurrent.value) void deck.play([props.itemId], 0, seconds);
  else {
    deck.seek(seconds);
    if (!deck.sounding) deck.toggle();
  }
}

defineExpose({ toggle, seekTo });
</script>

<template>
  <div class="deck" :class="{ 'deck--compact': compact, 'deck--playing': playing }">
    <template v-if="hasAudio">
      <q-btn
        flat
        dense
        round
        size="sm"
        :icon="playing ? 'pause' : 'play_arrow'"
        class="deck__play"
        :aria-label="playing ? 'Pause' : 'Play'"
        @click="toggle"
      />
      <q-btn flat dense round size="sm" icon="playlist_play" aria-label="Play next" @click="deck.enqueue([itemId], 'next')">
        <q-tooltip>Play next</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="add_to_queue" aria-label="Add to queue" @click="deck.enqueue([itemId])">
        <q-tooltip>Add to queue</q-tooltip>
      </q-btn>
      <span class="deck__levels" aria-hidden="true">
        <span v-for="i in 7" :key="i" class="deck__lvl" :style="{ animationDelay: `${(i * 137) % 600}ms` }" />
      </span>
      <span class="deck__bar" role="progressbar" :aria-valuenow="Math.round(at)" @click="seek">
        <span class="deck__fill" :style="{ width: total ? `${(at / total) * 100}%` : '0%' }" />
      </span>
      <span class="deck__time">{{ clock(at) }}/{{ clock(total) }}</span>
    </template>

    <template v-else-if="progress">
      <q-icon name="graphic_eq" size="16px" class="deck__icon" />
      <span class="deck__segs">
        <span v-for="i in progress.total" :key="i" class="deck__seg" :class="{ 'deck__seg--on': i <= progress.done }" />
      </span>
      <span class="deck__time">{{ progress.label }}</span>
    </template>

    <template v-else>
      <ListenButton
        label="Listen"
        tooltip="Write a 2–6 min spoken retelling and narrate it (kept in the library); the arrow picks a language"
        @listen="(lang, voice) => emit('narrate', lang, voice)"
      />
      <span v-if="status === 'failed'" class="deck__err">{{ failure ? `failed: ${failure}` : "last try failed" }}</span>
    </template>
  </div>
</template>

<style scoped>
.deck {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  min-height: 30px;
  font-family: var(--pawn-mono);
  font-size: 11px;
}
.deck__levels {
  display: inline-flex;
  align-items: flex-end;
  gap: 2px;
  height: 14px;
  margin: 0 4px;
}
.deck__lvl {
  width: 3px;
  height: 3px;
  background: var(--pawn-neon, var(--q-primary));
  opacity: 0.5;
}
.deck--playing .deck__lvl {
  animation: deck-level 0.9s ease-in-out infinite alternate;
  opacity: 0.9;
}
.deck__bar {
  position: relative;
  flex: 1;
  min-width: 60px;
  height: 4px;
  background: var(--pawn-chip);
  cursor: pointer;
}
.deck__fill {
  position: absolute;
  inset: 0 auto 0 0;
  background: var(--pawn-neon, var(--q-primary));
}
.deck__time {
  color: var(--pawn-muted);
  white-space: nowrap;
}
.deck__segs {
  display: inline-flex;
  gap: 2px;
}
.deck__seg {
  width: 14px;
  height: 6px;
  border: 1px solid var(--pawn-border);
}
.deck__seg--on {
  background: var(--pawn-neon, var(--q-primary));
  border-color: transparent;
}
.deck__icon {
  color: var(--pawn-neon, var(--q-primary));
}
.deck__err {
  color: var(--pawn-danger);
}
@keyframes deck-level {
  from {
    height: 3px;
  }
  to {
    height: 14px;
  }
}
@media (prefers-reduced-motion: reduce) {
  .deck--playing .deck__lvl {
    animation: none;
    height: 8px;
  }
}
body.pawn-skin-cyberpunk.body--dark .deck__fill,
body.pawn-skin-cyberpunk.body--dark .deck__seg--on {
  box-shadow: 0 0 8px var(--pawn-neon);
}
</style>
