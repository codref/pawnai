<script setup lang="ts">
// Segmented spectrum bars, neon body and hot peaks. Draws only while sound
// comes out of this tab; elsewhere (or with no analyser, or reduced motion) a
// row of still or gently moving bars stands in.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { analyserFor } from "@/lib/spectrum";

const props = defineProps<{ audio: HTMLAudioElement; playing: boolean; local: boolean }>();
const canvas = ref<HTMLCanvasElement | null>(null);
const live = ref(false);
let frame = 0;
const BARS = 32;
const CELLS = 9;
let peaks: number[] = new Array(BARS).fill(0);

const reduced = typeof matchMedia !== "undefined" && matchMedia("(prefers-reduced-motion: reduce)").matches;
const animated = computed(() => props.playing && !reduced);

function stop(): void {
  cancelAnimationFrame(frame);
  live.value = false;
}

function draw(analyser: AnalyserNode, data: Uint8Array<ArrayBuffer>): void {
  const el = canvas.value;
  const ctx = el?.getContext("2d");
  if (!el || !ctx) return;
  analyser.getByteFrequencyData(data);
  const style = getComputedStyle(el);
  const neon = style.getPropertyValue("--deck-neon") || "#5ce1ff";
  const hot = style.getPropertyValue("--deck-hot") || "#ff4d9a";
  const { width, height } = el;
  const bw = width / BARS;
  const ch = height / CELLS;
  ctx.clearRect(0, 0, width, height);
  for (let i = 0; i < BARS; i++) {
    const level = Math.round((data[Math.floor((i / BARS) * data.length * 0.8)] / 255) * CELLS);
    peaks[i] = Math.max(level, peaks[i] - 0.15);
    ctx.fillStyle = neon;
    for (let c = 0; c < level; c++) ctx.fillRect(i * bw + 1, height - (c + 1) * ch + 1, bw - 2, ch - 2);
    if (peaks[i] >= 1) {
      ctx.fillStyle = hot;
      ctx.fillRect(i * bw + 1, height - Math.ceil(peaks[i]) * ch + 1, bw - 2, 2);
    }
  }
  frame = requestAnimationFrame(() => draw(analyser, data));
}

watch(
  [animated, () => props.local, canvas],
  () => {
    stop();
    if (!animated.value || !props.local || !canvas.value) return;
    const analyser = analyserFor(props.audio);
    if (!analyser) return;
    live.value = true;
    draw(analyser, new Uint8Array(analyser.frequencyBinCount));
  },
  { immediate: true, flush: "post" },
);
onBeforeUnmount(stop);
</script>

<template>
  <div class="spectrum" aria-hidden="true">
    <canvas v-show="live" ref="canvas" width="384" height="45" class="spectrum__canvas" />
    <div v-if="!live" class="spectrum__bars" :class="{ 'spectrum__bars--on': animated }">
      <span v-for="i in 32" :key="i" :style="{ animationDelay: `${(i * 173) % 900}ms`, height: `${3 + ((i * 7) % 11)}px` }" />
    </div>
  </div>
</template>

<style scoped>
.spectrum {
  height: 45px;
  display: flex;
  align-items: flex-end;
}
.spectrum__canvas {
  width: 100%;
  height: 45px;
}
.spectrum__bars {
  display: flex;
  align-items: flex-end;
  gap: 2px;
  width: 100%;
  height: 100%;
}
.spectrum__bars span {
  flex: 1;
  background: var(--deck-neon);
  opacity: 0.35;
}
.spectrum__bars--on span {
  opacity: 0.8;
  animation: spectrum-idle 0.9s ease-in-out infinite alternate;
}
@keyframes spectrum-idle {
  to {
    height: 34px;
  }
}
</style>
