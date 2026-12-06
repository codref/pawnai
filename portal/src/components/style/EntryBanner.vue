<script setup lang="ts">
// The header banner of an open chat, board or file tab; renders nothing
// when the entry has no header (docs/PORTAL.md#appearance).
import { computed } from "vue";
import type { StyleKind } from "@/api";
import { useStylesStore } from "@/stores/styles";
import HeaderBanner from "./HeaderBanner.vue";

const props = defineProps<{ kind: StyleKind; refId: string; title?: string | null; defaultIcon?: string }>();
const styles = useStylesStore();
const style = computed(() => styles.entry(props.kind, props.refId));

function edit(): void {
  styles.openEditor({
    kind: props.kind,
    ref: props.refId,
    title: props.title || props.refId,
    defaultIcon: props.defaultIcon ?? "",
  });
}
</script>

<template>
  <HeaderBanner
    v-if="style?.header"
    :header="style.header"
    :icon="style.icon || defaultIcon"
    :title="title"
    class="entry-banner"
    @dblclick="edit"
  >
    <q-space />
    <q-btn flat round dense size="xs" icon="palette" class="banner-edit" @click.stop="edit">
      <q-tooltip>Appearance…</q-tooltip>
    </q-btn>
  </HeaderBanner>
</template>

<style scoped>
.banner-edit {
  opacity: 0;
  transition: opacity 0.15s;
}
.entry-banner:hover .banner-edit {
  opacity: 0.8;
}
</style>
