<script setup lang="ts">
// Right pane of the Library console: the focused article. INFO edits the
// title, tags (enrich's picks show dashed; ✕ rejects one so enrich learns),
// collection and status, and shows summary, key points, the narration deck
// and enrich's terminal log. READ shows the saved article in the reader slate.
import { computed, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type LibraryNote } from "@/api";
import { errorText } from "@/lib/errors";
import { ageLabel } from "@/lib/library";
import { openPreview } from "@/lib/linkPreview";
import { askAboutPage } from "@/lib/pageChat";
import { openFile } from "@/router";
import { useLibraryStore } from "@/stores/library";
import ReaderView from "@/components/ReaderView.vue";
import AudioDeck from "./AudioDeck.vue";
import ListenButton from "@/components/library/ListenButton.vue";

const lib = useLibraryStore();
const note = ref<LibraryNote | null>(null);
const loadingNote = ref(false);
const title = ref("");
const busy = ref("");
let ticket = 0;

const item = computed(() => lib.focused);
const tab = computed({
  get: () => lib.inspectorTab,
  set: (v: "info" | "read") => (lib.inspectorTab = v),
});
const vocab = computed(() => (lib.counts?.tags ?? []).map((t) => t.tag));
const collections = computed(() => (lib.counts?.collections ?? []).map((c) => c.name));
const tagOptions = ref<string[]>([]);

watch(
  () => item.value?.id,
  async (id) => {
    title.value = item.value?.title ?? "";
    note.value = null;
    if (!id) return;
    const mine = ++ticket;
    loadingNote.value = true;
    try {
      const got = await api().libraryGet(id);
      if (mine === ticket) note.value = got;
    } catch {
      /* the INFO pane still works from the row */
    } finally {
      if (mine === ticket) loadingNote.value = false;
    }
  },
  { immediate: true },
);

watch(
  () => item.value?.title,
  (t) => (title.value = t ?? ""),
);

function saveTitle(): void {
  const it = item.value;
  if (it && title.value.trim() && title.value.trim() !== it.title) void lib.patch(it.id, { title: title.value.trim() });
}

function setTags(tags: string[]): void {
  const it = item.value;
  if (it) void lib.patch(it.id, { tags: tags.map((t) => t.trim().toLowerCase()).filter(Boolean) });
}

function rejectTag(tag: string): void {
  const it = item.value;
  if (it) setTags(it.tags.filter((t) => t !== tag));
}

function filterTags(val: string, update: (fn: () => void) => void): void {
  update(() => {
    const v = val.toLowerCase();
    tagOptions.value = vocab.value.filter((t) => t.includes(v)).slice(0, 30);
  });
}

function setCollection(name: string | null): void {
  const it = item.value;
  if (it) void lib.bulk("collection", { collection: name ?? "" }, [it.id]);
}

async function run(what: "reread" | "enrich" | "narrate", lang = "", voice = ""): Promise<void> {
  const it = item.value;
  if (!it) return;
  busy.value = what;
  try {
    if (what === "reread") lib.replace(await api().libraryReread(it.id));
    else if (what === "enrich") {
      await api().libraryEnrich(it.id);
      lib.replace({ ...it, enrich_status: "running" });
    } else {
      await api().libraryNarrate(it.id, lang, voice);
      lib.replace({ ...it, narration_status: "queued" });
    }
    await lib.refresh();
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    busy.value = "";
  }
}

function ask(): void {
  const it = item.value;
  if (it) void askAboutPage({ url: it.url, title: it.title, libraryId: it.id });
}
</script>

<template>
  <aside class="insp">
    <div v-if="!item" class="insp__empty">&gt; select an entry<span class="caret">_</span></div>
    <template v-else>
      <div class="insp__tabs">
        <button type="button" class="seg-btn insp__tab" :class="{ 'insp__tab--on': tab === 'info' }" @click="tab = 'info'">Info</button>
        <button type="button" class="seg-btn insp__tab" :class="{ 'insp__tab--on': tab === 'read' }" @click="tab = 'read'">Read</button>
        <div class="col" />
        <q-btn flat dense round size="sm" icon="forum" @click="ask"><q-tooltip>Ask Pawn about it</q-tooltip></q-btn>
        <q-btn flat dense round size="sm" icon="chrome_reader_mode" @click="openPreview(item.url)">
          <q-tooltip>Open the live page in the reader</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="description" @click="openFile(item.note_path)">
          <q-tooltip>Open the vault note</q-tooltip>
        </q-btn>
      </div>

      <div v-if="tab === 'info'" class="insp__body">
        <q-input v-model="title" dense borderless autogrow class="insp__title" @blur="saveTitle" @keydown.enter.prevent="saveTitle" />
        <div class="insp__meta age">
          <span>{{ item.site }}</span>
          <span v-if="item.author"> · {{ item.author }}</span>
          <span v-if="item.published"> · {{ item.published.slice(0, 10) }}</span>
          <span> · {{ item.reading_minutes }} min</span>
          <span> · saved {{ ageLabel(item.saved_at) }} ago</span>
        </div>
        <a :href="item.url" target="_blank" rel="noopener noreferrer" class="insp__url ellipsis">{{ item.url }}</a>

        <div class="insp__row">
          <q-btn-toggle
            :model-value="item.status"
            dense
            unelevated
            no-caps
            size="sm"
            toggle-color="primary"
            :options="[
              { label: 'Unread', value: 'unread' },
              { label: 'Read', value: 'read' },
              { label: 'Archived', value: 'archived' },
            ]"
            @update:model-value="(s) => lib.patch(item!.id, { status: s })"
          />
        </div>

        <div class="sub-label insp__label">Tags</div>
        <q-select
          :model-value="item.tags"
          dense
          multiple
          use-input
          use-chips
          hide-dropdown-icon
          new-value-mode="add-unique"
          input-debounce="0"
          :options="tagOptions"
          placeholder="add tag"
          class="insp__tags"
          @filter="filterTags"
          @update:model-value="setTags"
        >
          <template #selected-item="scope">
            <q-chip
              dense
              removable
              square
              class="insp__chip"
              :class="{ 'insp__chip--auto': item.auto_tags.includes(scope.opt) }"
              @remove="rejectTag(scope.opt)"
            >
              {{ scope.opt }}
              <q-tooltip v-if="item.auto_tags.includes(scope.opt)">Picked by Pawn · ✕ rejects it for next time</q-tooltip>
            </q-chip>
          </template>
        </q-select>
        <q-btn
          v-if="item.auto_tags.length"
          flat
          dense
          no-caps
          size="sm"
          icon="done_all"
          label="Accept Pawn's tags"
          @click="lib.patch(item.id, { accept_tags: true })"
        />

        <div class="sub-label insp__label">Collection</div>
        <q-select
          :model-value="item.collection || null"
          dense
          clearable
          use-input
          new-value-mode="add-unique"
          :options="collections"
          placeholder="no collection"
          @update:model-value="setCollection"
        />

        <div class="sub-label insp__label">Listen</div>
        <AudioDeck
          :item-id="item.id"
          :has-audio="!!item.audio_path"
          :status="item.narration_status"
          :seconds="item.audio_seconds"
          @narrate="(lang, voice) => run('narrate', lang, voice)"
        />

        <template v-if="item.summary">
          <div class="sub-label insp__label">Summary</div>
          <p class="insp__summary">{{ item.summary }}</p>
          <p v-if="item.why" class="insp__why"><q-icon name="my_location" size="14px" /> {{ item.why }}</p>
          <ul v-if="item.key_points.length" class="insp__points">
            <li v-for="p in item.key_points" :key="p">{{ p }}</li>
          </ul>
        </template>

        <template v-if="note?.notes">
          <div class="sub-label insp__label">Your notes</div>
          <div class="insp__notes">{{ note.notes }}</div>
        </template>

        <div class="insp__actions">
          <q-btn flat dense no-caps size="sm" icon="refresh" label="Re-read" :loading="busy === 'reread'" @click="run('reread')">
            <q-tooltip>Read the page again and refresh the article (tags and notes stay)</q-tooltip>
          </q-btn>
          <q-btn flat dense no-caps size="sm" icon="sell" label="Re-tag" :loading="busy === 'enrich'" @click="run('enrich')" />
          <ListenButton
            icon="graphic_eq"
            :label="item.audio_path ? 'Re-narrate' : 'Narrate'"
            :loading="busy === 'narrate'"
            tooltip="The arrow picks the narration language"
            @listen="(lang, voice) => run('narrate', lang, voice)"
          />
        </div>

        <div class="sub-label insp__label">Log</div>
        <div class="insp__log">
          <div v-for="(line, i) in item.enrich_log" :key="i">{{ line }}</div>
          <div v-if="item.check_status" :class="{ 'insp__log--hot': item.check_status !== 'ok' }">
            [check] {{ item.check_status }} {{ item.checked_at ? `· ${ageLabel(item.checked_at)} ago` : "" }}
          </div>
          <div v-if="!item.enrich_log.length">&gt; nothing yet<span class="caret">_</span></div>
        </div>
      </div>

      <ReaderView
        v-else
        class="insp__reader"
        :url="item.url"
        :title="item.title"
        :markdown="note?.markdown"
        :byline="item.author"
        :published="item.published"
        :site="item.site"
        :reading-minutes="item.reading_minutes"
        :loading="loadingNote"
        :from-key="item.note_path"
        @navigate="openPreview"
      />
    </template>
  </aside>
</template>

<style scoped>
.insp {
  height: 100%;
  display: flex;
  flex-direction: column;
  min-height: 0;
  border-left: 1px solid var(--pawn-border);
}
.insp__empty {
  margin: auto;
  font-family: var(--pawn-mono);
  font-size: 12px;
  color: var(--pawn-muted);
}
.insp__tabs {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 4px 8px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
}
.insp__tab {
  border: 0;
  background: transparent;
  color: var(--pawn-muted);
  padding: 2px 10px;
  font-size: 11px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  cursor: pointer;
}
.insp__tab--on {
  color: var(--pawn-neon, var(--q-primary));
  box-shadow: inset 0 -2px 0 currentColor;
}
.insp__body {
  flex: 1;
  overflow: auto;
  padding: 10px 14px 24px;
  font-size: 13px;
}
.insp__reader {
  flex: 1;
  min-height: 0;
}
.insp__title {
  font-size: 16px;
  font-weight: 600;
}
.insp__meta {
  font-size: 11px;
  color: var(--pawn-muted);
}
.insp__url {
  display: block;
  font-size: 11px;
  color: var(--pawn-muted);
  margin: 2px 0 8px;
}
.insp__row {
  margin: 6px 0;
}
.insp__label {
  margin: 14px 0 4px;
  font-size: 11px;
  text-transform: uppercase;
}
.insp__chip {
  font-size: 11px;
  margin: 2px;
}
.insp__chip--auto {
  outline: 1px dashed var(--pawn-neon, var(--q-primary));
  outline-offset: -1px;
}
.insp__summary {
  margin: 0 0 6px;
  line-height: 1.5;
}
.insp__why {
  margin: 0 0 6px;
  color: var(--pawn-hot, var(--q-secondary));
  font-size: 12px;
}
.insp__points {
  margin: 0;
  padding-left: 18px;
}
.insp__notes {
  white-space: pre-wrap;
  font-size: 12px;
  border-left: 2px solid var(--pawn-guide);
  padding-left: 8px;
}
.insp__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 14px;
}
.insp__log {
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-neon, var(--q-primary));
  background: var(--pawn-code-bg);
  padding: 6px 8px;
  max-height: 160px;
  overflow: auto;
}
.insp__log--hot {
  color: var(--pawn-danger);
}
.caret {
  animation: insp-blink 1s steps(1) infinite;
}
@keyframes insp-blink {
  50% {
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .caret {
    animation: none;
  }
}
body.pawn-skin-cyberpunk .insp__chip {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .insp__log {
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon) 35%, transparent);
}
</style>
