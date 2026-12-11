<script setup lang="ts">
// The "audio deck" for a library narration (docs/LIBRARY.md#listen): play,
// ±15 s, speed chips, a mono time readout and level bars. While a narration is
// being made it shows a segmented progress bar (writing → speaking n/m).
// The audio streams from a signed /v1/media link (Range), so long episodes
// start at once.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { api } from "@/api";
import { errorText } from "@/lib/errors";
import { clock } from "@/lib/library";
import ListenButton from "@/components/library/ListenButton.vue";

const props = defineProps<{
  itemId: string;
  hasAudio: boolean;
  status: string;
  seconds?: number | null;
  compact?: boolean;
}>();
const emit = defineEmits<{ (e: "narrate", lang: string, voice: string): void }>();

const SPEEDS = [0.9, 1, 1.15, 1.3, 1.5];
const audio = ref<HTMLAudioElement | null>(null);
const src = ref("");
const playing = ref(false);
const loading = ref(false);
const error = ref("");
const t = ref(0);
const dur = ref(props.seconds ?? 0);
const speed = ref(1);

const progress = computed(() => {
  const s = props.status || "none";
  if (s === "queued") return { label: "queued", done: 0, total: 1 };
  if (s === "writing") return { label: "writing script", done: 0, total: 1 };
  if (s === "loading voice") return { label: "loading voice", done: 0, total: 1 };
  const m = /^speaking (\d+)\/(\d+)$/.exec(s);
  if (m) return { label: `synth ${m[1]}/${m[2]}`, done: Number(m[1]), total: Number(m[2]) + 1 };
  return null;
});

watch(
  () => props.itemId,
  () => {
    stop();
    if (src.value.startsWith("blob:")) URL.revokeObjectURL(src.value);
    src.value = "";
    t.value = 0;
    dur.value = props.seconds ?? 0;
  },
);

watch(
  () => props.seconds,
  (s) => {
    if (!dur.value && s) dur.value = s;
  },
);

onBeforeUnmount(() => {
  stop();
  if (src.value.startsWith("blob:")) URL.revokeObjectURL(src.value);
});

function stop(): void {
  audio.value?.pause();
  playing.value = false;
}

async function toggle(): Promise<void> {
  if (!props.hasAudio) return;
  if (!src.value) {
    loading.value = true;
    error.value = "";
    try {
      src.value = await api().libraryAudioUrl(props.itemId);
    } catch (e) {
      error.value = errorText(e);
      loading.value = false;
      return;
    }
    loading.value = false;
    await new Promise((r) => setTimeout(r, 0));
  }
  const el = audio.value;
  if (!el) return;
  el.playbackRate = speed.value;
  if (el.paused) {
    await el.play().catch((e) => (error.value = errorText(e)));
  } else el.pause();
}

function skip(delta: number): void {
  const el = audio.value;
  if (!el) return;
  el.currentTime = Math.max(0, Math.min((el.duration || dur.value) - 0.1, el.currentTime + delta));
}

function setSpeed(s: number): void {
  speed.value = s;
  if (audio.value) audio.value.playbackRate = s;
}

function seek(ev: MouseEvent): void {
  const el = audio.value;
  const bar = ev.currentTarget as HTMLElement;
  if (!el || !dur.value) return;
  const r = bar.getBoundingClientRect();
  el.currentTime = ((ev.clientX - r.left) / r.width) * dur.value;
}

/** Jump to `seconds` and play (chapters), loading the audio first if needed. */
async function seekTo(seconds: number): Promise<void> {
  if (!props.hasAudio) return;
  if (!src.value || audio.value?.paused) await toggle();
  const el = audio.value;
  if (!el) return;
  const go = () => (el.currentTime = Math.max(0, seconds));
  if (el.readyState >= 1) go();
  else el.addEventListener("loadedmetadata", go, { once: true });
}

defineExpose({ toggle, skip, seekTo });
</script>

<template>
  <div class="deck" :class="{ 'deck--compact': compact, 'deck--playing': playing }">
    <template v-if="hasAudio">
      <q-btn
        flat
        dense
        round
        size="sm"
        :loading="loading"
        :icon="playing ? 'pause' : 'play_arrow'"
        class="deck__play"
        :aria-label="playing ? 'Pause narration' : 'Play narration'"
        @click="toggle"
      />
      <q-btn v-if="!compact" flat dense round size="sm" icon="replay_10" aria-label="Back 15 seconds" @click="skip(-15)" />
      <q-btn v-if="!compact" flat dense round size="sm" icon="forward_10" aria-label="Forward 15 seconds" @click="skip(15)" />
      <span class="deck__levels" aria-hidden="true">
        <span v-for="i in 7" :key="i" class="deck__lvl" :style="{ animationDelay: `${(i * 137) % 600}ms` }" />
      </span>
      <span class="deck__bar" role="progressbar" :aria-valuenow="Math.round(t)" @click="seek">
        <span class="deck__fill" :style="{ width: dur ? `${(t / dur) * 100}%` : '0%' }" />
      </span>
      <span class="deck__time">{{ clock(t) }}/{{ clock(dur) }}</span>
      <span v-if="!compact" class="deck__speeds">
        <button
          v-for="s in SPEEDS"
          :key="s"
          type="button"
          class="deck__speed"
          :class="{ 'deck__speed--on': speed === s }"
          @click="setSpeed(s)"
        >
          {{ s.toFixed(s % 1 ? 2 : 1).replace(/0$/, "") }}x
        </button>
      </span>
      <audio
        ref="audio"
        :src="src || undefined"
        preload="none"
        @play="playing = true"
        @pause="playing = false"
        @ended="playing = false"
        @timeupdate="t = audio?.currentTime ?? 0"
        @loadedmetadata="dur = audio?.duration || dur"
      />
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
      <span v-if="status === 'failed'" class="deck__err">last try failed</span>
    </template>
    <span v-if="error" class="deck__err">{{ error }}</span>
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
.deck__speeds {
  display: inline-flex;
  gap: 2px;
}
.deck__speed {
  border: 1px solid var(--pawn-border);
  background: transparent;
  color: var(--pawn-muted);
  font: inherit;
  font-size: 10px;
  padding: 0 4px;
  cursor: pointer;
}
.deck__speed--on {
  color: var(--pawn-neon, var(--q-primary));
  border-color: currentColor;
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
