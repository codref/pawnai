<script setup lang="ts">
// INFO tab of a book (docs/LIBRARY.md#books): what the user marked, by
// chapter, and the contents. The file is on the e-reader; Pawn has its text.
import { computed } from "vue";
import type { BookMark, BookOutline } from "@/api";
import { arriving, marksByPart } from "@/lib/books";
import { colorOf } from "@/lib/highlights";
import { openChat } from "@/router";
import MarkdownView from "@/components/MarkdownView.vue";

const props = defineProps<{ outline: BookOutline }>();
const emit = defineEmits<{ (e: "read", part: number, mark?: string): void; (e: "ask", part: number): void }>();

const groups = computed(() => marksByPart(props.outline));
const missing = computed(() => arriving(props.outline.parts));
const parts = computed(() => new Map(props.outline.parts.map((p) => [p.part, p])));
/** One line per heading; the count stands on the first line of its part. */
const contents = computed(() => {
  const seen = new Set<number>();
  return props.outline.toc.map((t) => {
    const first = !seen.has(t.part);
    seen.add(t.part);
    const p = parts.value.get(t.part);
    return { ...t, marks: first ? (p?.marks ?? 0) : 0, here: !!p?.here, summary: first ? (p?.summary ?? "") : "" };
  });
});

function where(m: BookMark): string {
  return m.pdf_page !== null ? `p. ${m.pdf_page}` : m.label;
}
</script>

<template>
  <div>
    <div class="sub-label bk__label">What you marked · {{ outline.marks.length }}</div>
    <div v-if="!groups.length" class="bk__none">&gt; nothing marked<span class="caret">_</span></div>
    <section v-for="g in groups" :key="`${g.part}:${g.marks[0].id}`" class="bk__group">
      <button type="button" class="bk__chapter" @click="emit('read', g.part)">{{ g.title }}</button>
      <div v-for="m in g.marks" :key="m.id" class="bk__mark" :class="`bk-q-${colorOf(m.color)}`">
        <button v-if="m.quote" type="button" class="bk__quote" title="Show it in the text" @click="emit('read', g.part, m.id)">{{ m.quote }}</button>
        <MarkdownView v-if="m.body_md" class="bk__body" :source="m.body_md" />
        <div v-else-if="m.unread_ink" class="bk__dim">handwriting, not read yet</div>
        <div v-if="m.answer" class="bk__answer"><span class="bk__who">PAWN</span><MarkdownView :source="m.answer" /></div>
        <div v-if="where(m) || m.side_chat_id" class="bk__foot">
          <span class="bk__dim">{{ where(m) }}</span>
          <q-btn v-if="m.side_chat_id" flat dense no-caps size="xs" icon="forum" label="Chat" @click="openChat(m.side_chat_id, { pin: true })" />
        </div>
      </div>
    </section>

    <div class="sub-label bk__label">Contents</div>
    <div v-if="missing" class="bk__dim">{{ missing }}</div>
    <ol class="bk__toc">
      <li v-for="(t, i) in contents" :key="i" :style="{ paddingLeft: `${(Math.min(t.level, 4) - 1) * 12}px` }">
        <button type="button" class="bk__line" :class="{ 'bk__line--off': !t.here }" :disabled="!t.here" @click="emit('read', t.part)">
          <span class="ellipsis">{{ t.title }}</span>
          <span v-if="t.marks" class="bk__n">{{ t.marks }}</span>
          <q-tooltip v-if="t.summary" max-width="320px" :delay="500">{{ t.summary }}</q-tooltip>
        </button>
        <q-btn v-if="t.here" flat dense round size="xs" icon="forum" class="bk__ask" :aria-label="`Ask about ${t.title}`" @click="emit('ask', t.part)">
          <q-tooltip>Ask Pawn about this chapter</q-tooltip>
        </q-btn>
      </li>
    </ol>
  </div>
</template>

<style scoped>
.bk__label {
  margin: 14px 0 4px;
  font-size: 11px;
  text-transform: uppercase;
}
.bk__none,
.bk__dim {
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-muted);
}
.bk__group {
  margin-bottom: 10px;
}
.bk__chapter,
.bk__quote,
.bk__line {
  border: 0;
  background: none;
  color: inherit;
  font: inherit;
  text-align: left;
  padding: 0;
  cursor: pointer;
}
.bk__chapter {
  font-family: var(--pawn-mono);
  font-size: 11px;
  letter-spacing: 0.06em;
  color: var(--pawn-neon, var(--q-primary));
}
.bk__mark {
  margin: 4px 0 8px;
  padding: 2px 0 2px 8px;
  border-left: 3px solid var(--pawn-border);
}
.bk-q-yellow { border-left-color: var(--pawn-ann-yellow); }
.bk-q-green { border-left-color: var(--pawn-ann-green); }
.bk-q-blue { border-left-color: var(--pawn-ann-blue); }
.bk-q-pink { border-left-color: var(--pawn-ann-pink); }
.bk-q-purple { border-left-color: var(--pawn-ann-purple); }
.bk__quote {
  display: block;
  line-height: 1.45;
  opacity: 0.85;
}
.bk__quote:hover,
.bk__line:hover:not(:disabled) {
  color: var(--pawn-neon, var(--q-primary));
}
.bk__body {
  margin-top: 2px;
  font-weight: 500;
}
.bk__body :deep(p:last-child),
.bk__answer :deep(p:last-child) {
  margin-bottom: 0;
}
.bk__answer {
  display: flex;
  gap: 8px;
  margin-top: 4px;
  padding: 4px 8px;
  background: var(--pawn-chip);
  font-size: 12px;
}
.bk__who {
  font-family: var(--pawn-mono);
  font-size: 10px;
  letter-spacing: 0.1em;
  line-height: 1.8;
  color: var(--pawn-hot, var(--q-secondary));
}
.bk__foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.bk__toc {
  margin: 0;
  padding: 0;
  list-style: none;
}
.bk__toc li {
  display: flex;
  align-items: center;
  min-height: 24px;
}
.bk__line {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 8px;
}
.bk__line--off {
  opacity: 0.45;
  cursor: default;
}
.bk__n {
  flex: none;
  padding: 0 5px;
  border: 1px solid currentColor;
  font-family: var(--pawn-mono);
  font-size: 10px;
  color: var(--pawn-neon, var(--q-primary));
}
.bk__ask {
  opacity: 0;
}
.bk__toc li:hover .bk__ask,
.bk__ask:focus-visible {
  opacity: 1;
}
.caret {
  animation: bk-blink 1s steps(1) infinite;
}
@keyframes bk-blink {
  50% {
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .caret {
    animation: none;
  }
}
</style>
