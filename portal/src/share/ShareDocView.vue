<script setup lang="ts">
// The shared document. The public page and the owner's preview both use it, so
// the preview shows exactly what a recipient gets. Every style is under `.dd`.
import { computed } from "vue";
import RichText from "./RichText.vue";
import { byteSize, clock } from "./render";
import type { ShareAsset, ShareDoc } from "./types";
import "./share-doc.css";

const props = defineProps<{ doc: ShareDoc }>();

const byId = computed(() => new Map(props.doc.assets.map((a) => [a.id, a])));
/** Files that are not already shown inside a chat message. */
const loose = computed(() => {
  const used = new Set(props.doc.messages.flatMap((m) => m.assets));
  return props.doc.assets.filter((a) => !used.has(a.id));
});
const imagesOf = (ids: string[]): ShareAsset[] =>
  ids.map((id) => byId.value.get(id)).filter((a): a is ShareAsset => !!a);
</script>

<template>
  <article class="dd-doc">
    <p v-if="doc.meta.url || doc.meta.author || doc.meta.published" class="dd-meta">
      <a v-if="doc.meta.url" :href="doc.meta.url" target="_blank" rel="noopener noreferrer nofollow">
        {{ doc.meta.site || "source" }}
      </a>
      <span v-if="doc.meta.author">{{ doc.meta.author }}</span>
      <span v-if="doc.meta.published">{{ doc.meta.published }}</span>
    </p>

    <template v-for="a in loose" :key="a.id">
      <figure v-if="a.url && a.mime.startsWith('image/')" class="dd-figure">
        <img :src="a.url" :alt="a.name" />
      </figure>
      <div v-else-if="a.url && a.mime.startsWith('audio/')" class="dd-panel dd-audio">
        <span class="dd-label">AUDIO · {{ byteSize(a.size) }}</span>
        <audio :src="a.url" controls preload="metadata" />
      </div>
      <a v-else-if="a.url" class="dd-panel dd-file" :href="a.url" target="_blank" rel="noopener noreferrer">
        <span class="dd-label">FILE</span> {{ a.name }} · {{ byteSize(a.size) }} — open ↗
      </a>
      <div v-else class="dd-panel dd-file">
        <span class="dd-label">FILE</span> {{ a.name }} · {{ byteSize(a.size) }}
      </div>
    </template>

    <section v-for="(s, i) in doc.sections" :key="i" class="dd-section">
      <h2 v-if="s.heading" class="dd-heading">{{ s.heading }}</h2>
      <RichText :text="s.markdown" />
    </section>

    <ol v-if="doc.messages.length" class="dd-log">
      <li v-for="(m, i) in doc.messages" :key="i" :class="['dd-msg', `dd-${m.role}`]">
        <span class="dd-label">{{ m.role === "user" ? "OPERATOR" : "PAWN" }}</span>
        <template v-for="a in imagesOf(m.assets)" :key="a.id">
          <img v-if="a.url && a.mime.startsWith('image/')" class="dd-attach" :src="a.url" :alt="a.name" />
          <a v-else-if="a.url" class="dd-attach" :href="a.url" target="_blank" rel="noopener noreferrer">{{ a.name }} ↗</a>
          <span v-else class="dd-muted">[{{ a.name }}]</span>
        </template>
        <RichText :text="m.text" />
      </li>
    </ol>

    <ol v-if="doc.turns.length" class="dd-tape">
      <li v-for="(t, i) in doc.turns" :key="i">
        <time>{{ clock(t.start) }}</time>
        <div>
          <span class="dd-label">{{ t.speaker }}</span>
          <p>{{ t.text }}</p>
        </div>
      </li>
    </ol>
  </article>
</template>
