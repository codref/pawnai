<script setup lang="ts">
// The reader "data slate" (docs/LIBRARY.md#reader): a clean article read by
// Pawn's server browser (or a saved library note), in a calm reading layout
// inside the cyberpunk frame. Body text stays plain and high-contrast; the
// neon lives only in the frame, the meta strip and the controls.
// Shared by the link preview popup, web tabs and the Library.
import { computed, ref } from "vue";
import MarkdownView from "./MarkdownView.vue";
import AnnotationLayer from "./AnnotationLayer.vue";
import { hostOf } from "@/lib/linkPreview";
import { readerPrefs } from "@/lib/reader";

const props = defineProps<{
  url: string;
  title?: string;
  markdown?: string;
  byline?: string;
  published?: string;
  site?: string;
  image?: string;
  readingMinutes?: number;
  via?: string;
  challenge?: boolean;
  truncated?: boolean;
  links?: [string, string][];
  loading?: boolean;
  loadingText?: string;
  error?: string;
  /** Vault key when showing a saved note (wikilinks resolve from it). */
  fromKey?: string;
  /** Page refs (canonical URL first) whose browser companion notes are painted on the text. */
  webRefs?: string[];
  /** The part of a book this text is; only its marks are painted. */
  part?: number;
}>();

const bodyWrap = ref<HTMLElement | null>(null);
const webRefs = computed(() => [...new Set((props.webRefs ?? []).filter(Boolean))]);

function bodyRoot(): HTMLElement | null {
  return bodyWrap.value?.querySelector<HTMLElement>("[data-pawn-anchor-root]") ?? null;
}
const emit = defineEmits<{ (e: "navigate", url: string): void; (e: "retry"): void; (e: "page"): void }>();

const meta = computed(() => {
  const parts: [string, string][] = [["SRC", props.site || hostOf(props.url)]];
  if (props.byline) parts.push(["AUTH", props.byline]);
  if (props.published) parts.push(["DATE", props.published.slice(0, 10)]);
  if (props.readingMinutes) parts.push(["READ", `${props.readingMinutes} MIN`]);
  return parts;
});

const style = computed(() => ({
  "--reader-size": `${readerPrefs.value.size}px`,
  "--reader-font": readerPrefs.value.serif ? "var(--reader-serif)" : "inherit",
}));

function onLinkClick(ev: MouseEvent, url: string): void {
  if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return;
  ev.preventDefault();
  emit("navigate", url);
}
</script>

<template>
  <div class="reader" :style="style">
    <article class="reader__slate">
      <header class="reader__head">
        <div class="reader__meta">
          <span v-for="[k, v] in meta" :key="k" class="reader__meta-item">
            <span class="reader__meta-key">{{ k }}</span> {{ v }}
          </span>
          <span v-if="via === 'fetch'" class="reader__meta-item reader__meta-item--dim">
            <span class="reader__meta-key">VIA</span> FETCH
            <q-tooltip>Pawn's browser was away: the page was fetched without running its scripts</q-tooltip>
          </span>
        </div>
        <h1 class="reader__title">{{ title || hostOf(url) }}</h1>
        <slot name="badges" />
        <div v-if="challenge" class="reader__warn">
          <q-icon name="warning" size="16px" /> The site showed a bot check; the text may be incomplete.
        </div>
      </header>

      <div v-if="loading" class="reader__loading">
        <div class="reader__scan" />
        <div class="reader__term">&gt; {{ loadingText || "rendering page on pawn's browser" }}<span class="reader__caret">_</span></div>
        <q-skeleton v-for="i in 6" :key="i" type="text" :width="`${92 - ((i * 13) % 30)}%`" />
      </div>

      <div v-else-if="error" class="reader__error">
        <div class="reader__term reader__term--err">&gt; read failed: {{ error }}</div>
        <div class="q-mt-sm row q-gutter-sm">
          <q-btn flat dense no-caps icon="refresh" label="Try again" @click="emit('retry')" />
          <q-btn flat dense no-caps icon="web" label="Show the original page" @click="emit('page')" />
        </div>
      </div>

      <template v-else>
        <div v-if="markdown" ref="bodyWrap" class="reader__annot">
          <MarkdownView class="reader__body" :source="markdown" :from-key="fromKey" />
          <AnnotationLayer v-if="webRefs.length" kind="web" :refs="webRefs" :root-for="bodyRoot" :part="part" mode="inline" />
        </div>
        <div v-else class="reader__term">&gt; no article text found<span class="reader__caret">_</span></div>
        <div v-if="truncated" class="reader__note">[… cut; open the page for the rest]</div>
        <q-expansion-item
          v-if="links && links.length"
          dense
          class="reader__links"
          icon="link"
          :label="`Links on the page (${links.length})`"
        >
          <ul>
            <li v-for="[text, href] in links" :key="href">
              <a :href="href" target="_blank" rel="noopener noreferrer" @click="onLinkClick($event, href)">{{ text }}</a>
              <span class="reader__note"> · {{ hostOf(href) }}</span>
            </li>
          </ul>
        </q-expansion-item>
      </template>
    </article>
  </div>
</template>

<style scoped>
.reader__annot {
  position: relative;
}
.reader {
  --reader-serif: "Iowan Old Style", "Palatino Linotype", Palatino, Charter, "Source Serif Pro", Georgia, serif;
  height: 100%;
  overflow: auto;
  padding: 18px 16px 40px;
  background: var(--pawn-bg);
}
.reader__slate {
  position: relative;
  max-width: 76ch;
  margin: 0 auto;
  padding: 20px 28px 28px;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  background: var(--pawn-card);
}
.reader__head {
  margin-bottom: 18px;
  padding-bottom: 12px;
  border-bottom: 1px dashed var(--pawn-border);
}
.reader__meta {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  font-family: var(--pawn-mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--pawn-muted);
}
.reader__meta-key {
  color: var(--pawn-hot, var(--q-primary));
  opacity: 0.9;
}
.reader__meta-item--dim {
  opacity: 0.7;
}
.reader__title {
  margin: 8px 0 4px;
  font-size: 1.7em;
  line-height: 1.2;
  font-weight: 600;
  font-family: var(--reader-font);
}
.reader__body {
  font-family: var(--reader-font);
  font-size: var(--reader-size);
  line-height: 1.65;
}
.reader__body :deep(p) {
  margin: 0 0 1em;
}
.reader__body :deep(img) {
  max-width: 100%;
  height: auto;
  border-radius: 4px;
}
/* A picture that stayed on the e-reader: its caption. */
.reader__body :deep(img:not([src])) {
  display: inline-block;
  padding: 2px 10px;
  border: 1px dashed var(--pawn-border);
  font-family: var(--pawn-mono);
  font-size: 12px;
  color: var(--pawn-muted);
}
.reader__body :deep(blockquote) {
  margin: 0 0 1em;
  padding: 2px 0 2px 16px;
  border-left: 3px solid var(--pawn-guide);
  color: inherit;
  opacity: 0.92;
}
.reader__warn {
  margin: 6px 0 0;
  color: var(--q-warning);
}
.reader__loading {
  position: relative;
  overflow: hidden;
  padding: 8px 0;
}
.reader__term {
  font-family: var(--pawn-mono);
  font-size: 12px;
  color: var(--pawn-neon, var(--q-primary));
  margin-bottom: 10px;
}
.reader__term--err {
  color: var(--pawn-danger);
}
.reader__caret {
  animation: reader-blink 1s steps(1) infinite;
}
.reader__scan {
  position: absolute;
  inset: 0;
  pointer-events: none;
  background: linear-gradient(180deg, transparent 0%, var(--pawn-active) 50%, transparent 100%);
  background-size: 100% 40%;
  background-repeat: no-repeat;
  animation: reader-scan 1.8s linear infinite;
}
.reader__note {
  font-size: 12px;
  color: var(--pawn-muted);
}
.reader__links {
  margin-top: 18px;
  font-size: 13px;
}
.reader__links ul {
  padding-left: 20px;
  margin: 4px 0;
}
.reader__links a {
  color: var(--md-link, var(--pawn-neon, inherit));
  text-decoration: none;
  border-bottom: 1px dotted currentColor;
}
.reader__links a:hover {
  color: var(--pawn-active, var(--md-link));
}
.reader__links li::marker {
  color: var(--pawn-neon, currentColor);
}
@keyframes reader-blink {
  50% {
    opacity: 0;
  }
}
@keyframes reader-scan {
  from {
    background-position: 0 -60%;
  }
  to {
    background-position: 0 160%;
  }
}
@media (prefers-reduced-motion: reduce) {
  .reader__caret,
  .reader__scan {
    animation: none;
  }
}
/* Cyberpunk: the slate gets a neon frame with corner brackets; body text stays calm. */
body.pawn-skin-cyberpunk .reader__slate {
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--pawn-neon) 10%, transparent);
}
body.pawn-skin-cyberpunk .reader__slate::before,
body.pawn-skin-cyberpunk .reader__slate::after {
  content: "";
  position: absolute;
  width: 14px;
  height: 14px;
  border: 2px solid var(--pawn-neon);
  pointer-events: none;
}
body.pawn-skin-cyberpunk .reader__slate::before {
  top: -1px;
  left: -1px;
  border-right: 0;
  border-bottom: 0;
}
body.pawn-skin-cyberpunk .reader__slate::after {
  bottom: -1px;
  right: -1px;
  border-left: 0;
  border-top: 0;
}
body.pawn-skin-cyberpunk.body--dark .reader__title {
  text-shadow: 0 0 14px color-mix(in srgb, var(--pawn-neon) 25%, transparent);
}
/* Article headings read as prose headings: the skin's mono/neon markdown
   headings are for Pawn's own notes, too loud inside an article. */
body.pawn-skin-cyberpunk .reader__body :deep(h1),
body.pawn-skin-cyberpunk .reader__body :deep(h2),
body.pawn-skin-cyberpunk .reader__body :deep(h3),
body.pawn-skin-cyberpunk .reader__body :deep(h4) {
  font-family: var(--reader-font);
  text-transform: none;
  letter-spacing: normal;
  color: inherit;
  text-shadow: none;
  box-shadow: none;
  border-bottom: 0;
}
body.pawn-skin-cyberpunk .reader__body :deep(h1) {
  font-size: 1.35em;
}
body.pawn-skin-cyberpunk .reader__body :deep(h2) {
  font-size: 1.2em;
  padding-left: 0.6rem;
  border-left: 2px solid var(--pawn-hot);
}
body.pawn-skin-cyberpunk .reader__body :deep(h3) {
  font-size: 1.05em;
}
body.pawn-skin-cyberpunk .reader__body :deep(h2)::before,
body.pawn-skin-cyberpunk .reader__body :deep(h3)::before {
  content: none;
}
body.pawn-skin-cyberpunk.body--dark .reader__body {
  color: #e6edf1;
}
</style>
