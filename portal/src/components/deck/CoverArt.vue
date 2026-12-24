<script setup lang="ts">
// A track's artwork, or a generated scene for one without (lib/coverArt.ts):
// grid, horizon, sun and the initial, so nothing is a grey note icon.
import { computed, ref, watch } from "vue";
import { api } from "@/api";
import { coverArt } from "@/lib/coverArt";

const props = defineProps<{ url?: string; seed: string; size?: number; round?: boolean }>();
const failed = ref(false);
const src = computed(() => (props.url ? api().mediaHref(props.url) : ""));
const art = computed(() => coverArt(props.seed || "♪"));
watch(src, () => (failed.value = false));
</script>

<template>
  <div class="cover" :style="size ? { width: `${size}px`, height: `${size}px` } : undefined">
    <img v-if="src && !failed" :src="src" alt="" loading="lazy" @error="failed = true" />
    <svg v-else viewBox="0 0 100 100" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <rect width="100" height="100" class="cover__sky" />
      <circle cx="50" :cy="art.sunY" :r="art.sunR" :style="{ fill: art.b }" opacity="0.9" />
      <rect v-for="y in [0, 5, 10]" :key="y" x="20" :y="art.sunY + y" width="60" :height="1 + y / 5" class="cover__sky" />
      <rect v-for="(h, i) in art.bars" :key="i" :x="i * 11.2 + 1" :y="66 - h" width="9" :height="h" :style="{ fill: art.a }" opacity="0.35" />
      <path d="M0 66H100" :style="{ stroke: art.a }" stroke-width="1" />
      <path
        v-for="x in [-60, -20, 10, 35, 50, 65, 90, 120, 160]"
        :key="x"
        :d="`M50 66L${x} 100`"
        :style="{ stroke: art.a }"
        stroke-width="0.5"
        fill="none"
        opacity="0.7"
      />
      <path d="M0 72H100M0 81H100M0 94H100" :style="{ stroke: art.a }" stroke-width="0.5" opacity="0.6" />
      <text x="7" y="20" class="cover__glyph" :style="{ fill: art.a }">{{ art.glyph }}</text>
    </svg>
  </div>
</template>

<style scoped>
.cover {
  position: relative;
  overflow: hidden;
  flex: none;
  aspect-ratio: 1;
}
.cover img,
.cover svg {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
}
.cover__sky {
  fill: #0a0f1a;
}
.cover__glyph {
  font: 700 18px var(--pawn-mono);
}
</style>
