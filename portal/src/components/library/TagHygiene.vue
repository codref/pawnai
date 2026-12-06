<script setup lang="ts">
// Tag hygiene (docs/LIBRARY.md#console): every library tag with its count.
// Rename (merges when the new name exists) or delete a tag across all notes,
// and review merges Pawn suggests (synonyms, abbreviations, plurals). Every
// change can be undone from its toast.
import { computed, onMounted, ref } from "vue";
import { Dialog, Notify } from "quasar";
import { api, type LibraryTagMerge } from "@/api";
import { errorText } from "@/lib/errors";
import { withToken } from "@/lib/library";
import { useLibraryStore } from "@/stores/library";

const lib = useLibraryStore();
const tags = ref<{ tag: string; count: number }[]>([]);
const rejected = ref<string[]>([]);
const merges = ref<LibraryTagMerge[]>([]);
const filter = ref("");
const loading = ref(false);
const suggesting = ref(false);

const shown = computed(() => {
  const f = filter.value.trim().toLowerCase();
  return f ? tags.value.filter((t) => t.tag.includes(f)) : tags.value;
});

async function load(suggest = false): Promise<void> {
  if (suggest) suggesting.value = true;
  else loading.value = true;
  try {
    const got = await api().libraryTags(suggest);
    tags.value = got.tags;
    rejected.value = got.rejected;
    if (suggest) merges.value = got.merges ?? [];
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    loading.value = false;
    suggesting.value = false;
  }
}

async function rename(from: string, to: string): Promise<void> {
  try {
    const out = await api().libraryRenameTag(from, to);
    Notify.create({
      message: to ? `#${from} → #${to} · ${out.updated ?? 0}` : `Deleted #${from} · ${out.updated ?? 0}`,
      position: "bottom-right",
      timeout: 5000,
      actions: out.undo ? [{ label: "Undo", color: "primary", handler: () => void lib.undo(out.undo as string).then(() => load()) }] : undefined,
    });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
  merges.value = merges.value.filter((m) => m.from !== from);
  await load();
  await lib.refresh();
}

function promptRename(tag: string): void {
  Dialog.create({
    title: `Rename #${tag}`,
    message: "An existing tag name merges the two.",
    prompt: { model: tag, type: "text" },
    cancel: true,
  }).onOk((to: string) => {
    if (to.trim() && to.trim() !== tag) void rename(tag, to.trim());
  });
}

function confirmDelete(tag: string, count: number): void {
  Dialog.create({
    title: `Delete #${tag}`,
    message: `Removes it from ${count} article${count === 1 ? "" : "s"}.`,
    cancel: true,
  }).onOk(() => void rename(tag, ""));
}

function show(tag: string): void {
  lib.mode = "table";
  lib.setView({ shelf: "all", collection: "", q: withToken("", "tag", tag) });
}

onMounted(() => load());
</script>

<template>
  <div class="th">
    <div class="th__head">
      <span class="section-label">Tag hygiene · {{ tags.length }}</span>
      <q-input v-model="filter" dense borderless placeholder="filter" class="th__filter" />
      <div class="col" />
      <q-btn flat dense no-caps size="sm" icon="auto_fix_high" label="Suggest merges" :loading="suggesting" @click="load(true)" />
      <q-btn flat dense no-caps size="sm" icon="table_rows" label="Back to table" @click="lib.mode = 'table'" />
    </div>

    <div v-if="merges.length" class="th__merges">
      <div class="sub-label">Suggested merges</div>
      <div v-for="m in merges" :key="`${m.from}>${m.to}`" class="th__merge">
        <span class="tag-chip">{{ m.from }}</span>
        <q-icon name="arrow_forward" size="14px" />
        <span class="tag-chip">{{ m.to }}</span>
        <span class="age th__reason">{{ m.reason }}</span>
        <div class="col" />
        <q-btn flat dense no-caps size="sm" label="Merge" color="primary" @click="rename(m.from, m.to)" />
        <q-btn flat dense no-caps size="sm" label="Skip" @click="merges = merges.filter((x) => x !== m)" />
      </div>
    </div>

    <div class="th__grid">
      <div v-for="t in shown" :key="t.tag" class="th__row">
        <button type="button" class="tag-chip th__tag" @click="show(t.tag)">{{ t.tag }}</button>
        <span class="count th__count">{{ t.count }}</span>
        <span class="th__bar"><span :style="{ width: `${Math.min(100, (t.count / (tags[0]?.count || 1)) * 100)}%` }" /></span>
        <q-btn flat dense round size="xs" icon="edit" @click="promptRename(t.tag)"><q-tooltip>Rename / merge</q-tooltip></q-btn>
        <q-btn flat dense round size="xs" icon="delete_outline" @click="confirmDelete(t.tag, t.count)"><q-tooltip>Delete</q-tooltip></q-btn>
      </div>
    </div>

    <div v-if="rejected.length" class="th__rejected">
      <div class="sub-label">Rejected by you (Pawn avoids them)</div>
      <span v-for="t in rejected" :key="t" class="tag-chip th__rej">{{ t }}</span>
    </div>
  </div>
</template>

<style scoped>
.th {
  height: 100%;
  overflow: auto;
  padding-bottom: 24px;
}
.th__head {
  position: sticky;
  top: 0;
  z-index: 1;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  background: var(--pawn-tabbar);
  border-bottom: 1px solid var(--pawn-border);
}
.th__filter {
  width: 160px;
  font-size: 12px;
}
.th__merges {
  margin: 12px;
  padding: 8px 10px;
  border: 1px dashed var(--pawn-hot, var(--q-secondary));
}
.th__merge {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 2px 0;
}
.th__reason {
  font-size: 11px;
  color: var(--pawn-muted);
}
.th__grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 2px 16px;
  padding: 8px 12px;
}
.th__row {
  display: grid;
  grid-template-columns: minmax(80px, 1fr) 32px 80px 24px 24px;
  align-items: center;
  gap: 6px;
  font-size: 12px;
}
.th__tag {
  border: 0;
  background: transparent;
  color: inherit;
  text-align: left;
  cursor: pointer;
  padding: 0;
}
.th__count {
  font-size: 11px;
  color: var(--pawn-muted);
  text-align: right;
}
.th__bar {
  height: 4px;
  background: var(--pawn-chip);
}
.th__bar span {
  display: block;
  height: 100%;
  background: var(--pawn-neon, var(--q-primary));
}
.th__rejected {
  margin: 12px;
}
.th__rej {
  margin-right: 6px;
  text-decoration: line-through;
  opacity: 0.7;
}
</style>
