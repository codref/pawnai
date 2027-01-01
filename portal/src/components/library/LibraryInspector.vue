<script setup lang="ts">
import { openShare } from "@/lib/share";
import { useSharesStore } from "@/stores/shares";
// Right pane of the Library console: the focused article. INFO edits the
// title, tags (enrich's picks show dashed; ✕ rejects one so enrich learns),
// collection and status, and shows summary, key points, the narration deck
// and enrich's terminal log. READ shows the saved article in the reader slate.
import { computed, nextTick, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type BookOutline, type LibraryNote, type LibraryPatch } from "@/api";
import { errorText } from "@/lib/errors";
import { ageLabel } from "@/lib/library";
import { stamp } from "@/lib/sources";
import { hostOf, openPreview } from "@/lib/linkPreview";
import { askAboutPage } from "@/lib/pageChat";
import { isOnion } from "@/lib/onion";
import { openBrowser, openFile } from "@/router";
import { useLibraryStore } from "@/stores/library";
import ReaderView from "@/components/ReaderView.vue";
import { useAnnotationsStore } from "@/stores/annotations";
import BookInfo from "./BookInfo.vue";
import BookRead from "./BookRead.vue";
import AudioDeck from "./AudioDeck.vue";
import ListenButton from "@/components/library/ListenButton.vue";
import SegmentedControl from "@/components/SegmentedControl.vue";
import type { SegmentOption } from "@/lib/segment";

const shares = useSharesStore();
const lib = useLibraryStore();
const note = ref<LibraryNote | null>(null);
const outline = ref<BookOutline | null>(null);
const loadingNote = ref(false);
const title = ref("");
const artist = ref("");
const album = ref("");
const fileStem = ref("");
const busy = ref("");
const editing = ref(false);
const saving = ref(false);
const titleInput = ref<{ focus: () => void; select: () => void } | null>(null);
let ticket = 0;

const statusOptions: SegmentOption<"unread" | "read" | "archived">[] = [
  { value: "unread", label: "Unread", icon: "radio_button_unchecked", tooltip: "Not read yet: stays on the Inbox shelf" },
  { value: "read", label: "Read", icon: "done", tooltip: "Read: leaves the Inbox shelf" },
  { value: "archived", label: "Archived", icon: "inventory_2", tooltip: "Archived: hidden from shelves and from assistants" },
];

const item = computed(() => lib.focused);
const tab = computed({
  get: () => lib.inspectorTab,
  set: (v: "info" | "read") => (lib.inspectorTab = v),
});
const vocab = computed(() => (lib.counts?.tags ?? []).map((t) => t.tag));
const collections = computed(() => (lib.counts?.collections ?? []).map((c) => c.name));
const tagOptions = ref<string[]>([]);

const isBook = computed(() => item.value?.kind === "book");
/** Read over Tor: its page opens there again, not from here. */
const overTor = computed(() => item.value?.origin?.via === "tor" || isOnion(item.value?.url ?? ""));
const bookFile = computed(() => item.value?.book?.file ?? "");
/** Pawn has no text of a book that only came as a file. */
const noText = computed(() => isBook.value && !item.value?.book?.parts);

async function loadOutline(id: string, mine = ticket): Promise<void> {
  try {
    const got = await api().bookOutline(id);
    if (mine === ticket) outline.value = got;
  } catch (e) {
    if (mine === ticket) Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
}

// More chapters or a summary arrived while the book is open.
watch(
  () => [item.value?.updated_at, item.value?.book?.held],
  () => {
    if (isBook.value && outline.value && item.value?.id === outline.value.id) void loadOutline(item.value.id);
  },
);

function readPart(part: number, mark?: string): void {
  lib.bookPart = part;
  tab.value = "read";
  if (mark) useAnnotationsStore().requestFocus(mark);
}

watch(
  () => item.value?.id,
  async (id) => {
    title.value = item.value?.title ?? "";
    editing.value = false;
    note.value = null;
    outline.value = null;
    const mine = ++ticket;
    if (!id) return;
    if (isBook.value) void loadOutline(id, mine);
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
  (t) => {
    if (!editing.value) title.value = t ?? "";
  },
);

const isTrack = computed(() => item.value?.kind === "audio");
const podcast = computed(() => item.value?.podcast ?? null);
const deck = ref<InstanceType<typeof AudioDeck> | null>(null);
const fileExt = computed(() => {
  const path = item.value?.audio_path ?? "";
  return path.includes(".") ? path.slice(path.lastIndexOf(".") + 1) : "";
});

function stemOf(path: string): string {
  const base = path.slice(path.lastIndexOf("/") + 1);
  return base.includes(".") ? base.slice(0, base.lastIndexOf(".")) : base;
}


const fileName = computed(() => {
  const path = item.value?.audio_path ?? "";
  return path.slice(path.lastIndexOf("/") + 1);
});

function duration(seconds: number | null | undefined): string {
  if (!seconds) return "";
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function resetForm(): void {
  const it = item.value;
  title.value = it?.title ?? "";
  artist.value = it?.artist ?? "";
  album.value = it?.album ?? "";
  fileStem.value = stemOf(it?.audio_path ?? "");
}

// Renaming is rare: the pencil (or F2) opens the panel; Save sends only what
// changed. A new title also renames the vault note and, for an uploaded
// track, its file to "Artist - Title" unless File says otherwise.
async function startEdit(): Promise<void> {
  resetForm();
  editing.value = true;
  await nextTick();
  titleInput.value?.focus();
  titleInput.value?.select();
}

function cancelEdit(): void {
  if (saving.value) return;
  resetForm();
  editing.value = false;
}

async function saveEdit(): Promise<void> {
  const it = item.value;
  if (!it) return;
  const body: LibraryPatch = {};
  if (title.value.trim() && title.value.trim() !== it.title) body.title = title.value.trim();
  if (isTrack.value) {
    if (artist.value.trim() !== (it.artist ?? "")) body.artist = artist.value.trim();
    if (album.value.trim() !== (it.album ?? "")) body.album = album.value.trim();
    if (fileStem.value.trim() && fileStem.value.trim() !== stemOf(it.audio_path)) body.filename = fileStem.value.trim();
  }
  if (!Object.keys(body).length) {
    editing.value = false;
    return;
  }
  // Moving the note and the file takes a moment: keep the panel up, locked,
  // until the server answers; on an error the edits stay for another try.
  saving.value = true;
  try {
    if ((await lib.patch(it.id, body)) && item.value?.id === it.id) editing.value = false;
  } finally {
    saving.value = false;
  }
}

defineExpose({ startEdit });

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

function ask(part?: number): void {
  const it = item.value;
  if (it) void askAboutPage({ url: it.url, title: it.title, libraryId: it.id, part });
}
</script>

<template>
  <aside class="insp">
    <div v-if="!item" class="insp__empty">&gt; select an entry<span class="caret">_</span></div>
    <template v-else>
      <div class="insp__tabs">
        <button type="button" class="seg-btn insp__tab" :class="{ 'insp__tab--on': tab === 'info' }" @click="tab = 'info'">Info</button>
        <button v-if="!noText" type="button" class="seg-btn insp__tab" :class="{ 'insp__tab--on': tab === 'read' }" @click="tab = 'read'">Read</button>
        <div class="col" />
        <q-btn flat dense round size="sm" icon="forum" @click="ask(isBook && tab === 'read' ? (lib.bookPart ?? undefined) : undefined)"><q-tooltip>Ask Pawn about it</q-tooltip></q-btn>
        <q-btn v-if="!isBook" flat dense round size="sm" icon="chrome_reader_mode" @click="overTor ? openBrowser(item.url, { profile: 'tor' }) : openPreview(item.url)">
          <q-tooltip>{{ overTor ? "Open the live page in the Tor browser" : "Open the live page in the reader" }}</q-tooltip>
        </q-btn>
        <q-btn v-if="shares.enabled" flat dense round size="sm" :class="{ 'insp__shared': shares.activeFor('library', item.id).length }" icon="vpn_key" aria-label="Share" @click="openShare('library', item.id, item.title)">
          <q-tooltip>{{ shares.activeFor("library", item.id).length ? "Shared: a public link is live" : "Share with a public link" }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="description" @click="openFile(item.note_path)">
          <q-tooltip>Open the vault note</q-tooltip>
        </q-btn>
      </div>

      <div v-if="tab === 'info' || noText" class="insp__body">
        <div class="insp__head">
          <h2 class="insp__title">{{ item.title }}</h2>
          <q-spinner-dots v-if="saving" size="18px" class="insp__edit insp__edit--on" />
          <q-btn v-else flat dense round size="sm" icon="edit" class="insp__edit" :class="{ 'insp__edit--on': editing }" @click="editing ? cancelEdit() : startEdit()">
            <q-tooltip>Rename (F2)</q-tooltip>
          </q-btn>
        </div>
        <div v-if="podcast" class="insp__meta age">
          <span>{{ podcast.show }}</span>
          <span v-if="item.published"> · {{ item.published.slice(0, 10) }}</span>
          <span v-if="item.audio_seconds"> · {{ duration(item.audio_seconds) }}</span>
          <span> · saved {{ ageLabel(item.saved_at) }} ago</span>
          <a v-if="podcast.page" :href="podcast.page" target="_blank" rel="noopener noreferrer" class="insp__url ellipsis">{{ podcast.page }}</a>
        </div>
        <div v-else-if="isTrack" class="insp__meta age">
          <span v-if="item.artist">{{ item.artist }}</span>
          <span v-if="item.album"> · {{ item.album }}</span>
          <span v-if="item.audio_seconds"> · {{ duration(item.audio_seconds) }}</span>
          <span> · added {{ ageLabel(item.saved_at) }} ago</span>
          <div class="insp__file ellipsis">{{ fileName }}</div>
        </div>
        <div v-else-if="isBook" class="insp__meta age">
          <span v-if="item.author">{{ item.author }} · </span>
          <span>{{ (item.book?.format ?? "book").toUpperCase() }}</span>
          <span v-if="item.book?.pages"> · {{ item.book.pages }} pages</span>
          <span> · linked {{ ageLabel(item.saved_at) }} ago</span>
          <div v-if="!noText" class="insp__file">The book is on the e-reader. Pawn has its text.</div>
          <div v-else class="insp__file">Pawn keeps the file, but has not read the text: that comes from the e-reader.</div>
          <q-btn
            v-if="bookFile"
            flat
            dense
            no-caps
            size="sm"
            :icon="item.book?.format === 'pdf' ? 'menu_book' : 'download'"
            :label="item.book?.format === 'pdf' ? 'Open the PDF' : 'Open the file'"
            @click="openFile(bookFile)"
          />
        </div>
        <template v-else>
          <div class="insp__meta age">
            <span>{{ item.site }}</span>
            <span v-if="item.author"> · {{ item.author }}</span>
            <span v-if="item.published"> · {{ item.published.slice(0, 10) }}</span>
            <span> · {{ item.reading_minutes }} min</span>
            <span> · saved {{ ageLabel(item.saved_at) }} ago</span>
          </div>
          <a v-if="overTor" href="#" class="insp__url ellipsis" @click.prevent="openBrowser(item.url, { profile: 'tor' })">{{ item.url }}</a>
          <a v-else :href="item.url" target="_blank" rel="noopener noreferrer" class="insp__url ellipsis">{{ item.url }}</a>
        </template>

        <form v-if="editing" class="insp__rename" :class="{ 'insp__rename--busy': saving }" :aria-busy="saving" @submit.prevent="saveEdit" @keydown.esc.stop.prevent="cancelEdit">
          <div class="sub-label insp__label insp__label--tight">Rename</div>
          <label class="insp__field">
            <span class="age">title</span>
            <input ref="titleInput" v-model="title" class="insp__in" :disabled="saving" spellcheck="false" />
          </label>
          <template v-if="isTrack">
            <label class="insp__field">
              <span class="age">artist</span>
              <input v-model="artist" class="insp__in" :disabled="saving" spellcheck="false" />
            </label>
            <label class="insp__field">
              <span class="age">album</span>
              <input v-model="album" class="insp__in" :disabled="saving" spellcheck="false" />
            </label>
            <label class="insp__field">
              <span class="age">file</span>
              <input v-model="fileStem" class="insp__in" :disabled="saving" spellcheck="false" />
              <span class="age">.{{ fileExt }}</span>
            </label>
          </template>
          <div class="insp__hint age">
            The note{{ isTrack ? " and the file follow" : " follows" }} the title{{ isTrack ? ' ("Artist - Title"), unless you set file' : "" }}.
          </div>
          <div class="insp__rename-actions">
            <span v-if="saving" class="insp__saving">&gt; renaming<span class="caret">_</span></span>
            <q-btn flat dense no-caps size="sm" label="Cancel" :disable="saving" @click="cancelEdit" />
            <q-btn unelevated dense no-caps size="sm" color="primary" label="Save" type="submit" :loading="saving" />
          </div>
        </form>

        <div class="sub-label insp__label">Status</div>
        <SegmentedControl
          :model-value="item.status"
          :options="statusOptions"
          size="sm"
          stretch
          aria-label="Reading status"
          @update:model-value="(s) => lib.patch(item!.id, { status: s })"
        />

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

        <BookInfo v-if="isBook && outline" :outline="outline" @read="readPart" @ask="ask" />

        <div v-if="!isBook" class="sub-label insp__label">Listen</div>
        <AudioDeck
          v-if="!isBook"
          ref="deck"
          :item-id="item.id"
          :has-audio="!!item.audio_path"
          :status="item.narration_status"
          :log="item.enrich_log"
          :seconds="item.audio_seconds"
          @narrate="(lang, voice) => run('narrate', lang, voice)"
        />

        <template v-if="podcast">
          <template v-if="podcast.chapters?.length">
            <div class="sub-label insp__label">Chapters</div>
            <ol class="insp__chapters">
              <li v-for="c in podcast.chapters" :key="c.start_s">
                <button type="button" class="insp__chapter" @click="deck?.seekTo(c.start_s)">
                  <span class="insp__stamp">{{ stamp(c.start_s) }}</span> {{ c.title }}
                </button>
              </li>
            </ol>
          </template>
          <div class="sub-label insp__label">Transcript</div>
          <div class="insp__meta age">
            <template v-if="podcast.transcript?.status === 'found'">
              In the note, from
              <a :href="podcast.transcript.source" target="_blank" rel="noopener noreferrer">{{ hostOf(podcast.transcript.source ?? "") }}</a>
            </template>
            <template v-else>None published for this episode.</template>
          </div>
          <div v-if="podcast.alternatives?.length" class="insp__meta age">
            Also on:
            <a v-for="a in podcast.alternatives" :key="a" :href="a" target="_blank" rel="noopener noreferrer" class="insp__alt">{{ hostOf(a) }}</a>
          </div>
        </template>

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
          <q-btn v-if="!podcast && !isBook" flat dense no-caps size="sm" icon="refresh" label="Re-read" :loading="busy === 'reread'" @click="run('reread')">
            <q-tooltip>Read the page again and refresh the article (tags and notes stay)</q-tooltip>
          </q-btn>
          <q-btn v-if="!noText" flat dense no-caps size="sm" icon="sell" label="Re-tag" :loading="busy === 'enrich'" @click="run('enrich')" />
          <ListenButton
            v-if="!podcast && !isBook"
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

      <BookRead v-else-if="isBook && outline" :item="item" :outline="outline" />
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
.insp__shared {
  color: var(--pawn-hot, var(--q-primary));
}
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
  flex: 1;
  min-width: 0;
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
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
.insp__head {
  display: flex;
  align-items: flex-start;
  gap: 4px;
}
.insp__edit {
  flex: none;
  margin-top: 2px;
  color: var(--pawn-muted);
  opacity: 0.35;
  transition: opacity 0.15s;
}
.insp__head:hover .insp__edit,
.insp__edit:focus-visible,
.insp__edit--on {
  opacity: 1;
}
.insp__edit--on {
  color: var(--pawn-neon, var(--q-primary));
}
.insp__file {
  font-family: var(--pawn-mono);
  font-size: 11px;
  opacity: 0.8;
}
.insp__rename {
  margin: 10px 0 4px;
  padding: 8px 10px;
  border: 1px solid var(--pawn-border);
  border-left: 2px solid var(--pawn-neon, var(--q-primary));
  background: var(--pawn-chip);
}
.insp__label--tight {
  margin-top: 0;
}
.insp__field {
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 3px 0;
  font-family: var(--pawn-mono);
  font-size: 12px;
}
.insp__field > .age:first-child {
  width: 46px;
  flex: none;
  text-align: right;
}
.insp__in {
  flex: 1;
  min-width: 0;
  border: 0;
  border-bottom: 1px solid var(--pawn-border);
  background: transparent;
  color: inherit;
  font: inherit;
  padding: 2px 0;
  outline: none;
}
.insp__in:focus {
  border-bottom-color: var(--pawn-neon, var(--q-primary));
}
/* .age is a one-line right-aligned stamp elsewhere; here it wraps. */
.insp__meta,
.insp__hint {
  white-space: normal;
  text-align: left;
  margin-left: 0;
  overflow-wrap: anywhere;
}
.insp__hint {
  margin: 6px 0 0 54px;
  font-size: 11px;
}
.insp__rename--busy .insp__in {
  opacity: 0.55;
}
.insp__saving {
  margin-right: auto;
  align-self: center;
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-neon, var(--q-primary));
}
.insp__rename-actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 6px;
  margin-top: 6px;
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
.insp__chapters {
  margin: 0;
  padding: 0;
  list-style: none;
  max-height: 220px;
  overflow-y: auto;
}
.insp__chapter {
  display: block;
  width: 100%;
  padding: 2px 4px;
  border: 0;
  background: none;
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
  border-radius: 4px;
}
.insp__stamp {
  display: inline-block;
  min-width: 4.2em;
  font-size: 0.72rem;
  color: var(--pawn-muted);
  font-variant-numeric: tabular-nums;
}
.insp__chapter:hover {
  background: var(--pawn-hover, rgba(127, 127, 127, 0.12));
}
.insp__alt + .insp__alt::before {
  content: " · ";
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
