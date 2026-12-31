<script setup lang="ts">
// READ tab of a book: one chapter's text at a time, with the marks made on
// the e-reader painted on it.
import { computed, ref, watch } from "vue";
import { api, type BookOutline, type BookPartText, type LibraryItem } from "@/api";
import { firstPart } from "@/lib/books";
import { errorText } from "@/lib/errors";
import { useLibraryStore } from "@/stores/library";
import ReaderView from "@/components/ReaderView.vue";

const props = defineProps<{ item: LibraryItem; outline: BookOutline }>();
const lib = useLibraryStore();
const text = ref<BookPartText | null>(null);
const error = ref("");
let ticket = 0;

const part = computed(() => firstPart(props.outline, lib.bookPart));
const options = computed(() =>
  props.outline.parts.map((p) => ({
    value: p.part,
    label: [p.title, p.pages, p.marks && `${p.marks} marked`].filter(Boolean).join(" · "),
    disable: !p.here,
  })),
);

async function load(): Promise<void> {
  const mine = ++ticket;
  text.value = null;
  error.value = "";
  try {
    const got = await api().bookPart(props.item.id, part.value);
    if (mine === ticket) text.value = got;
  } catch (e) {
    if (mine === ticket) error.value = errorText(e);
  }
}
watch([() => props.item.id, part], () => void load(), { immediate: true });

/** The next part that has text, in either direction. */
function near(step: number): number | null {
  const at = props.outline.parts.findIndex((p) => p.part === part.value);
  for (let i = at + step; i >= 0 && i < props.outline.parts.length; i += step) if (props.outline.parts[i].here) return props.outline.parts[i].part;
  return null;
}
</script>

<template>
  <div class="br">
    <div class="br__bar">
      <q-btn flat dense round size="sm" icon="chevron_left" aria-label="Previous chapter" :disable="near(-1) === null" @click="lib.bookPart = near(-1)" />
      <q-select
        :model-value="part"
        dense
        borderless
        options-dense
        emit-value
        map-options
        class="br__pick"
        aria-label="Chapter"
        :options="options"
        @update:model-value="(p: number) => (lib.bookPart = p)"
      />
      <q-btn flat dense round size="sm" icon="chevron_right" aria-label="Next chapter" :disable="near(1) === null" @click="lib.bookPart = near(1)" />
    </div>
    <ReaderView
      :key="part"
      class="br__text"
      :url="item.url"
      :title="item.title"
      site="E-reader"
      :byline="item.author"
      :markdown="text?.markdown"
      :web-refs="[item.url]"
      :part="part"
      :loading="!text && !error"
      :error="error"
      @retry="load"
    />
  </div>
</template>

<style scoped>
.br {
  flex: 1;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
.br__bar {
  display: flex;
  align-items: center;
  padding: 0 8px;
  border-bottom: 1px solid var(--pawn-border);
}
.br__pick {
  flex: 1;
  min-width: 0;
  font-size: 12px;
}
.br__pick :deep(.q-field__native span) {
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
.br__text {
  flex: 1;
  min-height: 0;
}
</style>
