<script setup lang="ts">
// Tiny overlapping dots for a row's coloured tags; the tooltip lists every
// tag. Draws nothing when no tag has a colour (docs/PORTAL.md#appearance).
import { computed } from "vue";
import { swatchVar } from "@/lib/palette";
import { useStylesStore } from "@/stores/styles";

const props = defineProps<{ tags: readonly string[] | null | undefined; max?: number }>();
const styles = useStylesStore();
const dots = computed(() => styles.dotsFor(props.tags));
</script>

<template>
  <span v-if="dots.colors.length" class="tag-dots" aria-hidden="true">
    <span v-for="c in dots.colors" :key="c" class="tag-dot" :style="{ background: swatchVar(c) ?? undefined, color: swatchVar(c) ?? undefined }" />
    <span v-if="dots.extra" class="tag-dots-extra">+{{ dots.extra }}</span>
    <q-tooltip :delay="400" class="tag-dots-tip">
      <div v-for="t in dots.all" :key="t.tag" class="row items-center no-wrap">
        <span class="tag-dot q-mr-xs" :class="{ none: !t.color }" :style="{ background: swatchVar(t.color) ?? undefined }" />
        #{{ t.tag }}
      </div>
    </q-tooltip>
  </span>
</template>

<style scoped>
.tag-dots {
  display: inline-flex;
  align-items: center;
  flex: none;
  margin-left: 6px;
  /* Overlap: each dot tucks 2px under the one before. */
  padding-left: 2px;
}
.tag-dot {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  margin-left: -2px;
  box-shadow: 0 0 0 1px var(--pawn-bg);
}
.tag-dot.none {
  background: transparent;
  box-shadow: inset 0 0 0 1px currentColor;
  opacity: 0.5;
}
.tag-dots-tip .tag-dot {
  margin-left: 0;
  box-shadow: none;
}
.tag-dots-extra {
  font-size: 0.62rem;
  line-height: 1;
  margin-left: 2px;
  color: var(--pawn-muted);
  opacity: 0.8;
}
</style>
