<script setup lang="ts">
// Web notes: everything noted with the browser companion (Pawn Companion
// extension), grouped by page. Notes are portal annotations with
// `target_kind: web`, served by /v1/web/notes (docs/BROWSER_COMPANION.md).
import { computed, onMounted, ref, watch } from "vue";
import { api, type WebNote } from "@/api";
import MarkdownView from "@/components/MarkdownView.vue";
import { confirmAction, promptTags } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { ANNOTATION_COLORS, colorOf } from "@/lib/highlights";
import { isBook, openBook } from "@/lib/books";
import { openPreview } from "@/lib/linkPreview";
import { fullTime, relativeTime } from "@/lib/time";
import { groupByPage, hasTag, tagCounts } from "@/lib/webNotes";
import { openWeb } from "@/router";
import { useAnnotationsStore } from "@/stores/annotations";
import { useTabsStore } from "@/stores/tabs";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();
const annotations = useAnnotationsStore();

const LIMIT = 500;
const notes = ref<WebNote[]>([]);
const loading = ref(false);
const query = ref("");
const tag = ref("");
const editing = ref("");
const draft = ref("");
const collapsed = ref(new Set<string>());

const shown = computed(() => (tag.value ? notes.value.filter((n) => hasTag(n.tags, tag.value)) : notes.value));
const pages = computed(() => groupByPage(shown.value));
const tags = computed(() => tagCounts(notes.value).slice(0, 24));
const truncated = computed(() => notes.value.length >= LIMIT);

async function load(quiet = false): Promise<void> {
  if (!quiet) loading.value = true;
  try {
    notes.value = await api().listWebNotes({ q: query.value.trim(), limit: LIMIT });
  } catch (e) {
    if (!quiet) notifyError(e, "Web notes");
  } finally {
    loading.value = false;
  }
}

let timer: ReturnType<typeof setTimeout> | undefined;
watch(query, () => {
  clearTimeout(timer);
  timer = setTimeout(() => void load(), 250);
});

function toggleTag(t: string): void {
  tag.value = tag.value === t ? "" : t;
}

function toggle(url: string): void {
  const next = new Set(collapsed.value);
  if (next.has(url)) next.delete(url);
  else next.add(url);
  collapsed.value = next;
}

/** Open the page in the reader and scroll to the note's highlight. */
function jump(n: WebNote): void {
  if (isBook(n.url)) return void openBook(n.url, { part: n.anchor?.part ?? null, mark: n.id });
  openPreview(n.page_url || n.url);
  if (n.quote) annotations.requestFocus(n.id);
}

function replace(updated: WebNote): void {
  notes.value = notes.value.map((n) => (n.id === updated.id ? updated : n));
  annotations.applyLocal(updated.id, {
    body_md: updated.body_md,
    tags: updated.tags,
    color: updated.color,
    updated_at: updated.updated_at,
  });
}

// Notes edited or deleted in the reader's popover: refresh the list.
const webSignature = computed(() =>
  Object.values(annotations.byId)
    .filter((a) => a.target_kind === "web")
    .map((a) => `${a.id}:${a.updated_at}:${a.color}:${a.tags.join(",")}:${a.body_md.length}`)
    .sort()
    .join("|"),
);
let syncTimer: ReturnType<typeof setTimeout> | undefined;
watch(webSignature, () => {
  clearTimeout(syncTimer);
  syncTimer = setTimeout(() => void load(true), 400);
});

function startEdit(n: WebNote): void {
  editing.value = n.id;
  draft.value = n.body_md;
}

async function saveEdit(n: WebNote): Promise<void> {
  if (draft.value === n.body_md) {
    editing.value = "";
    return;
  }
  try {
    replace(await api().patchWebNote(n.id, { body_md: draft.value }));
    editing.value = "";
  } catch (e) {
    notifyError(e, "Save note");
  }
}

function onEditKey(ev: KeyboardEvent, n: WebNote): void {
  if (ev.key === "Escape") editing.value = "";
  else if (ev.key === "Enter" && (ev.metaKey || ev.ctrlKey)) void saveEdit(n);
}

async function setColor(n: WebNote, color: string): Promise<void> {
  try {
    replace(await api().patchWebNote(n.id, { color }));
  } catch (e) {
    notifyError(e, "Note colour");
  }
}

async function editTags(n: WebNote): Promise<void> {
  const next = await promptTags(n.tags);
  if (next === null) return;
  try {
    replace(await api().patchWebNote(n.id, { tags: next }));
  } catch (e) {
    notifyError(e, "Note tags");
  }
}

async function remove(n: WebNote): Promise<void> {
  const what = n.quote ? `“${n.quote.slice(0, 80)}”` : "this note";
  if (!(await confirmAction("Delete web note", `Delete ${what}? The highlight goes away on the page too.`))) return;
  try {
    await api().deleteWebNote(n.id);
    notes.value = notes.value.filter((x) => x.id !== n.id);
    annotations.applyLocal(n.id, null);
  } catch (e) {
    notifyError(e, "Delete note");
  }
}

onMounted(() => {
  tabs.setStatus(props.tabId, { title: "Web notes" });
  void load();
});
</script>

<template>
  <div class="webnotes column no-wrap full-height">
    <header class="wn-head row items-center no-wrap q-px-md q-py-sm">
      <span class="wn-title">WEB NOTES</span>
      <span class="wn-sub q-ml-sm">
        {{ shown.length }} {{ shown.length === 1 ? "note" : "notes" }} on {{ pages.length }}
        {{ pages.length === 1 ? "page" : "pages" }}
      </span>
      <q-space />
      <q-input
        v-model="query"
        dense
        outlined
        clearable
        class="wn-search"
        placeholder="Search notes, quotes, pages"
        @clear="query = ''"
      >
        <template #prepend><q-icon name="search" size="xs" /></template>
      </q-input>
      <q-btn flat dense round icon="refresh" aria-label="Refresh" :loading="loading" class="q-ml-xs" @click="load()" />
    </header>

    <div v-if="tags.length" class="wn-tags row items-center q-px-md q-py-xs">
      <q-chip
        v-for="t in tags"
        :key="t.tag"
        dense
        clickable
        size="sm"
        :outline="tag !== t.tag"
        :color="tag === t.tag ? 'primary' : undefined"
        :text-color="tag === t.tag ? 'white' : undefined"
        @click="toggleTag(t.tag)"
      >
        #{{ t.tag }} <span class="wn-count q-ml-xs">{{ t.count }}</span>
      </q-chip>
    </div>

    <div class="wn-scroll col">
      <div v-if="!pages.length && !loading" class="wn-empty text-center text-muted q-mt-xl">
        <q-icon name="sticky_note_2" size="lg" />
        <div class="q-mt-sm" v-if="query || tag">No web notes match.</div>
        <div class="q-mt-sm" v-else>
          No web notes yet. Select text on any page with the Pawn Companion extension and press <kbd>N</kbd>.
        </div>
      </div>

      <section v-for="p in pages" :key="p.url" class="wn-page">
        <div class="wn-page-head row items-center no-wrap">
          <q-btn
            flat
            dense
            round
            size="sm"
            :icon="collapsed.has(p.url) ? 'chevron_right' : 'expand_more'"
            :aria-label="collapsed.has(p.url) ? 'Expand' : 'Collapse'"
            @click="toggle(p.url)"
          />
          <div class="col ellipsis cursor-pointer" @click="openPreview(p.openUrl)">
            <span class="wn-page-title">{{ p.title }}</span>
            <span class="wn-host q-ml-sm">{{ p.host }}</span>
          </div>
          <span class="wn-n q-mr-xs">{{ p.notes.length }}</span>
          <q-btn flat dense round size="sm" icon="visibility" :aria-label="isBook(p.url) ? 'Open in the Library' : 'Preview page'" @click="openPreview(p.openUrl)">
            <q-tooltip>{{ isBook(p.url) ? "Open in the Library" : "Preview (reader)" }}</q-tooltip>
          </q-btn>
          <q-btn v-if="!isBook(p.url)" flat dense round size="sm" icon="tab" aria-label="Open in a tab" @click="openWeb(p.openUrl, { pin: true })">
            <q-tooltip>Open in a tab</q-tooltip>
          </q-btn>
          <q-btn v-if="!isBook(p.url)" flat dense round size="sm" icon="open_in_new" aria-label="Open in browser" :href="p.openUrl" target="_blank" rel="noopener">
            <q-tooltip>Open in your browser (notes are painted there)</q-tooltip>
          </q-btn>
        </div>

        <ul v-show="!collapsed.has(p.url)" class="wn-notes">
          <li v-for="n in p.notes" :key="n.id" class="wn-note">
            <div class="row no-wrap items-start">
              <span class="ann-swatch wn-swatch q-mr-sm" :class="`ann-c-${colorOf(n.color)}`" />
              <div class="col">
                <blockquote
                  v-if="n.quote"
                  class="wn-quote cursor-pointer"
                  :class="`wn-q-${colorOf(n.color)}`"
                  title="Show it in the reader"
                  @click="jump(n)"
                >{{ n.quote }}</blockquote>
                <q-input
                  v-if="editing === n.id"
                  v-model="draft"
                  type="textarea"
                  autogrow
                  autofocus
                  dense
                  outlined
                  placeholder="Note (Ctrl+Enter to save, Esc to cancel)"
                  @keydown="onEditKey($event, n)"
                  @blur="saveEdit(n)"
                />
                <MarkdownView v-else-if="n.body_md" class="wn-body" :source="n.body_md" @dblclick="startEdit(n)" />
                <div class="wn-meta row items-center no-wrap q-mt-xs">
                  <span v-for="t in n.tags" :key="t" class="wn-tag cursor-pointer q-mr-xs" @click="toggleTag(t)">#{{ t }}</span>
                  <span class="text-muted">
                    {{ relativeTime(n.created_at) }}
                    <q-tooltip>{{ fullTime(n.created_at) }}</q-tooltip>
                  </span>
                  <q-space />
                  <span class="wn-actions row no-wrap items-center">
                    <button
                      v-for="c in ANNOTATION_COLORS"
                      :key="c"
                      type="button"
                      class="ann-swatch wn-color"
                      :class="[`ann-c-${c}`, { selected: colorOf(n.color) === c }]"
                      :aria-label="`Colour ${c}`"
                      @click="setColor(n, c)"
                    />
                    <q-btn flat dense round size="xs" icon="edit" aria-label="Edit note" @click="startEdit(n)" />
                    <q-btn flat dense round size="xs" icon="sell" aria-label="Edit tags" @click="editTags(n)" />
                    <q-btn flat dense round size="xs" icon="delete" aria-label="Delete note" @click="remove(n)" />
                  </span>
                </div>
              </div>
            </div>
          </li>
        </ul>
      </section>

      <div v-if="truncated" class="text-caption text-muted text-center q-pa-md">
        Showing the newest {{ LIMIT }}. Search to narrow it down.
      </div>
    </div>
  </div>
</template>

<style scoped>
.webnotes {
  min-height: 0;
}
.wn-head {
  border-bottom: 1px solid var(--pawn-border);
  font-family: var(--pawn-mono, ui-monospace, monospace);
  gap: 4px;
}
.wn-title {
  color: var(--pawn-neon);
  letter-spacing: 0.18em;
  font-size: 13px;
}
.wn-sub,
.wn-host,
.wn-n,
.wn-count {
  color: var(--pawn-muted);
  font-size: 12px;
}
.wn-search {
  width: 280px;
}
.wn-tags {
  border-bottom: 1px solid var(--pawn-border);
  gap: 2px;
}
.wn-scroll {
  overflow: auto;
  min-height: 0;
  padding: 8px 16px 24px;
}
.wn-page {
  margin-bottom: 14px;
}
.wn-page-head {
  border-bottom: 1px solid var(--pawn-border);
  padding: 2px 0;
  gap: 2px;
}
.wn-page-title {
  font-weight: 600;
}
.wn-page-head .cursor-pointer:hover .wn-page-title {
  color: var(--pawn-neon);
}
.wn-notes {
  list-style: none;
  margin: 0;
  padding: 0 0 0 28px;
}
.wn-note {
  padding: 8px 0;
  border-bottom: 1px dashed var(--pawn-border);
}
.wn-note:last-child {
  border-bottom: none;
}
.wn-swatch {
  margin-top: 4px;
  flex: none;
}
.wn-quote {
  margin: 0 0 4px;
  padding: 2px 8px;
  border-left: 3px solid var(--pawn-border);
  white-space: pre-wrap;
}
.wn-q-yellow { background: var(--pawn-ann-yellow); }
.wn-q-green { background: var(--pawn-ann-green); }
.wn-q-blue { background: var(--pawn-ann-blue); }
.wn-q-pink { background: var(--pawn-ann-pink); }
.wn-q-purple { background: var(--pawn-ann-purple); }
.wn-body :deep(p:last-child) {
  margin-bottom: 0;
}
.wn-meta {
  font-size: 12px;
}
.wn-tag {
  color: var(--pawn-neon);
}
.wn-actions {
  opacity: 0;
  transition: opacity 0.12s;
  gap: 2px;
}
.wn-note:hover .wn-actions,
.wn-actions:focus-within {
  opacity: 1;
}
.wn-color {
  border: 1px solid var(--pawn-border);
  cursor: pointer;
  padding: 0;
}
.wn-color.selected {
  outline: 2px solid var(--pawn-neon);
}
</style>
