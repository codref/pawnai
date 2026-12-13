<script setup lang="ts">
// The web page an item came from (browser companion Task): opens it as a
// web tab (reader first); the quote shows on hover.
import { computed } from "vue";
import type { InboxItem } from "@/api";
import { webSourceOf } from "@/lib/inbox";
import { openWeb } from "@/router";

const props = defineProps<{ item: Pick<InboxItem, "payload"> }>();
const src = computed(() => webSourceOf(props.item));
</script>

<template>
  <button v-if="src" type="button" class="web-source" :title="src.url" @click.stop="openWeb(src.url, { pin: true })">
    <q-icon name="public" size="12px" />
    <span class="ellipsis">{{ src.title || src.host }}</span>
    <q-tooltip v-if="src.quote" max-width="360px">“{{ src.quote }}” — {{ src.host }}</q-tooltip>
  </button>
</template>

<style scoped>
.web-source {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  max-width: 100%;
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  padding: 0;
  cursor: pointer;
  text-decoration: underline dotted;
}
.web-source:hover {
  color: var(--q-primary);
}
</style>
