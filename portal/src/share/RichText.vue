<script setup lang="ts">
import { computed } from "vue";
import { splitBlocks } from "@/lib/markdown";
import { renderShared } from "./render";
import BlockPanel from "./BlockPanel.vue";

const props = defineProps<{ text: string }>();
const parts = computed(() =>
  splitBlocks(props.text).map((s) => (s.kind === "md" ? { ...s, html: renderShared(s.text) } : s)),
);
</script>

<template>
  <div class="dd-md">
    <template v-for="(p, i) in parts" :key="i">
      <!-- eslint-disable-next-line vue/no-v-html -->
      <div v-if="p.kind === 'md'" v-html="p.html" />
      <BlockPanel v-else :spec="p.spec" />
    </template>
  </div>
</template>
