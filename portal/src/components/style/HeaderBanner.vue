<script setup lang="ts">
// A header banner: solid swatch or gradient, the entry's icon and title in
// a readable ink, and a faint scanline under the cyberpunk skin.
import { computed } from "vue";
import type { HeaderStyle } from "@/api";
import { headerBackground, headerInk } from "@/lib/palette";

const props = defineProps<{
  header: HeaderStyle;
  icon?: string | null;
  title?: string | null;
  iconTint?: string | null;
}>();

const bg = computed(() => headerBackground(props.header) ?? "transparent");
const ink = computed(() => headerInk(props.header));
</script>

<template>
  <div class="pawn-header-banner" :style="{ background: bg, color: ink }">
    <q-icon v-if="icon" :name="icon" size="18px" class="q-mr-sm banner-icon" />
    <span v-if="title" class="ellipsis-1 banner-title">{{ title }}</span>
    <slot />
  </div>
</template>

<style scoped>
.pawn-header-banner {
  position: relative;
  display: flex;
  align-items: center;
  flex: none;
  min-height: 32px;
  padding: 0 14px;
  overflow: hidden;
}
.pawn-header-banner::after {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  opacity: 0;
}
body.pawn-skin-cyberpunk .pawn-header-banner::after {
  opacity: 1;
  background: repeating-linear-gradient(0deg, rgba(0, 0, 0, 0.09) 0 1px, transparent 1px 3px);
}
.banner-title {
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
body.pawn-skin-cyberpunk .banner-title {
  font-family: var(--pawn-mono);
}
</style>
