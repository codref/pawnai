<script setup lang="ts">
// Duplicate resolver (docs/LIBRARY.md#console): groups of entries that look
// like the same article (same text, same title or same page). Pick the one to
// keep; merging folds the others' tags and notes into it, deletes them, and
// remembers their URLs so saving them again finds the kept one.
import { onMounted, ref } from "vue";
import { Notify } from "quasar";
import { api, type LibraryItem } from "@/api";
import { errorText } from "@/lib/errors";
import { ageLabel } from "@/lib/library";
import { useLibraryStore } from "@/stores/library";

const lib = useLibraryStore();
const groups = ref<LibraryItem[][]>([]);
const keep = ref<Record<number, string>>({});
const loading = ref(false);

async function load(): Promise<void> {
  loading.value = true;
  try {
    groups.value = await api().libraryDuplicates();
    keep.value = Object.fromEntries(
      groups.value.map((g, i) => [i, [...g].sort((a, b) => b.tags.length - a.tags.length || b.word_count - a.word_count)[0].id]),
    );
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    loading.value = false;
  }
}

async function merge(i: number): Promise<void> {
  const g = groups.value[i];
  try {
    await api().libraryMerge(keep.value[i], g.map((x) => x.id));
    Notify.create({ message: `Merged ${g.length - 1} duplicate${g.length > 2 ? "s" : ""}`, position: "bottom-right" });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
  await load();
  await lib.refresh();
}

function notDuplicates(i: number): void {
  groups.value = groups.value.filter((_, n) => n !== i);
}

onMounted(load);
</script>

<template>
  <div class="dup">
    <div class="dup__head">
      <span class="section-label">Duplicates · {{ groups.length }}</span>
      <div class="col" />
      <q-btn flat dense round size="sm" icon="refresh" :loading="loading" @click="load" />
      <q-btn flat dense no-caps size="sm" icon="table_rows" label="Back to table" @click="lib.mode = 'table'" />
    </div>
    <div v-if="!groups.length && !loading" class="dup__empty">&gt; no duplicates<span class="caret">_</span></div>
    <div v-for="(g, i) in groups" :key="g[0].id" class="dup__group">
      <div class="dup__cards">
        <label
          v-for="it in g"
          :key="it.id"
          class="dup__card"
          :class="{ 'dup__card--keep': keep[i] === it.id }"
        >
          <input v-model="keep[i]" type="radio" :value="it.id" class="dup__radio" />
          <div class="dup__stamp">{{ keep[i] === it.id ? "KEEP" : "MERGE IN" }}</div>
          <div class="dup__title">{{ it.title }}</div>
          <div class="age dup__meta">{{ it.site }} · {{ it.word_count }} words · saved {{ ageLabel(it.saved_at) }} ago</div>
          <div class="age dup__url ellipsis">{{ it.url }}</div>
          <div class="dup__tags">
            <span v-for="t in it.tags" :key="t" class="tag-chip">{{ t }}</span>
          </div>
          <div class="age">{{ it.status }}{{ it.collection ? ` · ${it.collection}` : "" }}{{ it.audio_path ? " · audio" : "" }}</div>
        </label>
      </div>
      <div class="dup__actions">
        <q-btn unelevated dense no-caps color="primary" icon="merge" label="Merge into the kept one" @click="merge(i)" />
        <q-btn flat dense no-caps label="Not duplicates" @click="notDuplicates(i)" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.dup {
  height: 100%;
  overflow: auto;
  padding: 0 0 24px;
}
.dup__head {
  position: sticky;
  top: 0;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 6px 12px;
  background: var(--pawn-tabbar);
  border-bottom: 1px solid var(--pawn-border);
}
.dup__empty {
  padding: 40px;
  text-align: center;
  font-family: var(--pawn-mono);
  color: var(--pawn-muted);
}
.dup__group {
  margin: 12px;
  padding: 10px;
  border: 1px dashed var(--pawn-border);
}
.dup__cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px;
}
.dup__card {
  position: relative;
  display: block;
  padding: 10px 12px;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-card);
  cursor: pointer;
  font-size: 13px;
}
.dup__card--keep {
  border-color: var(--pawn-neon, var(--q-primary));
}
.dup__radio {
  position: absolute;
  opacity: 0;
}
.dup__stamp {
  font-family: var(--pawn-mono);
  font-size: 10px;
  letter-spacing: 0.14em;
  color: var(--pawn-muted);
}
.dup__card--keep .dup__stamp {
  color: var(--pawn-neon, var(--q-primary));
}
.dup__title {
  font-weight: 600;
  margin: 2px 0;
}
.dup__meta,
.dup__url {
  font-size: 11px;
  color: var(--pawn-muted);
}
.dup__tags {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin: 4px 0;
}
.dup__actions {
  display: flex;
  gap: 8px;
  margin-top: 10px;
}
.caret {
  animation: dup-blink 1s steps(1) infinite;
}
@keyframes dup-blink {
  50% {
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .caret {
    animation: none;
  }
}
body.pawn-skin-cyberpunk.body--dark .dup__card--keep {
  box-shadow: 0 0 0 1px var(--pawn-neon), 0 0 16px -6px var(--pawn-neon);
}
</style>
