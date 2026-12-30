<script setup lang="ts">
import { computed, defineAsyncComponent, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from "vue";
import { api, HttpError, type Chat } from "@/api";
import { useFilesStore } from "@/stores/files";
import { useTabsStore } from "@/stores/tabs";
import { isSideChat, useChatsStore } from "@/stores/chats";
import { useAnnotationsStore } from "@/stores/annotations";
import { closeTab, openChat, openClip, openDay, openFile, openSession } from "@/router";
import { vTarget, type Target } from "@/lib/targets";
import { fileIcon } from "@/lib/icons";
import EntryBanner from "@/components/style/EntryBanner.vue";
import { toWorkspace } from "@/lib/workspace";
import { errorText, notifyError } from "@/lib/errors";
import { promptTags } from "@/lib/dialogs";
import { splitFrontmatter } from "@/lib/markdown";
import { frontFromYaml, frontYaml, isEncryptedKey } from "@/lib/noteText";
import { decryptNote, encryptNote, renameNote } from "@/lib/newNote";
import { useDraftsStore } from "@/stores/drafts";
import { useNoteKeyStore } from "@/stores/noteKey";
import { fullTime, relativeTime } from "@/lib/time";
import { sourceLink } from "@/lib/pdfLinks";
import { sourceLang } from "@/lib/sourceView";
import { loadString, saveString } from "@/lib/storage";
import type { SegmentOption } from "@/lib/segment";
import MarkdownView from "@/components/MarkdownView.vue";
import CodeEditor from "@/components/CodeEditor.vue";
import SourceView from "@/components/SourceView.vue";
const PdfView = defineAsyncComponent(() => import("@/components/PdfView.vue"));
import SegmentedControl from "@/components/SegmentedControl.vue";
import AnnotationLayer from "@/components/AnnotationLayer.vue";

const props = defineProps<{ fileKey: string; tabId: string; edit?: boolean }>();
const files = useFilesStore();
const tabs = useTabsStore();
const chats = useChatsStore();
const drafts = useDraftsStore();
const noteKey = useNoteKeyStore();

const IMAGE_RE = /\.(png|jpe?g|gif|webp|svg|bmp|avif)$/i;
const TEXT_RE = /\.(md|txt|json|ya?ml|csv|base|canvas)$/i;

const loading = ref(true);
const error = ref("");
const content = ref("");
const etag = ref("");
const writable = ref(false);
const lastModified = ref<string | null>(null);
const blobUrl = ref("");
const pdf = shallowRef<Blob | null>(null);
const editing = ref(false);
/** Encrypted note without its key: the envelope waiting to be opened. */
const locked = ref("");
const tags = ref<string[]>([]);
const tagsSource = ref<"frontmatter" | "db" | "">("");
const savingTags = ref(false);

const encrypted = computed(() => isEncryptedKey(props.fileKey));
const isPdf = computed(() => /\.pdf$/i.test(props.fileKey));
const isImage = computed(() => IMAGE_RE.test(props.fileKey));
const isText = computed(() => encrypted.value || TEXT_RE.test(props.fileKey) || !/\.[a-z0-9]+$/i.test(props.fileKey));
const isMarkdown = computed(() => encrypted.value || /\.md$/i.test(props.fileKey));
/** The autosave session while editing (stores/drafts.ts owns the text). */
const session = computed(() => (editing.value ? drafts.sessions[props.fileKey] : undefined));
const body = computed({
  get: () => session.value?.body ?? "",
  set: (v: string) => drafts.edit(props.fileKey, { body: v }),
});
const dirty = computed(() => {
  const s = drafts.sessions[props.fileKey];
  return Boolean(s && drafts.isDirty(s));
});
const parts = computed(() => splitFrontmatter(content.value));

// Markdown is shown rendered or as source; the last choice is the default for
// the next note. Other text files only have the source view.
type NoteView = "preview" | "source";
const VIEWS: SegmentOption<NoteView>[] = [
  { value: "preview", label: "Preview", icon: "article", tooltip: "Rendered note" },
  { value: "source", label: "Source", icon: "code", tooltip: "Plain text with line numbers" },
];
const noteView = ref<NoteView>(loadString("noteView") === "source" ? "source" : "preview");
function setView(v: NoteView): void {
  noteView.value = v;
  saveString("noteView", v);
}
const showSource = computed(() => isMarkdown.value && noteView.value === "source");

const crumbs = computed(() => props.fileKey.split("/"));

function front(name: string): string {
  const hit = parts.value.frontmatter?.fields.find(([key]) => key === name);
  return (hit?.[1] ?? "").trim().replace(/^["']|["']$/g, "");
}

const transcriptSession = computed(() => (front("pawn") === "transcript" ? front("session_id") : ""));
const eventId = computed(() => (front("pawn") === "event" ? front("id") : ""));
const eventDay = computed(() => front("start").slice(0, 10));

async function load(): Promise<void> {
  loading.value = true;
  error.value = "";
  try {
    if (isText.value) {
      const f = await api().readFile(props.fileKey);
      locked.value = "";
      if (f.encrypted) {
        if (await noteKey.canOpen(f.content)) content.value = await noteKey.decrypt(f.content);
        else {
          content.value = "";
          locked.value = f.content;
        }
      } else content.value = f.content;
      etag.value = f.etag;
      writable.value = f.writable;
      lastModified.value = f.last_modified;
      tags.value = f.tags ?? [];
    } else {
      const blob = await api().readFileBlob(props.fileKey);
      if (blobUrl.value) URL.revokeObjectURL(blobUrl.value);
      blobUrl.value = URL.createObjectURL(blob);
      pdf.value = isPdf.value ? blob : null;
      writable.value = false;
      void loadTags();
    }
    files.markSeen(props.fileKey);
  } catch (e) {
    const gone = e instanceof HttpError && e.status === 404;
    if (gone && props.edit && isText.value && (await unlockForNew())) {
      // A new note, reloaded before anything was typed.
      drafts.create(props.fileKey, encrypted.value);
      resumeEdit();
      return;
    }
    error.value = gone ? "This file no longer exists." : errorText(e);
  } finally {
    loading.value = false;
  }
}

/** A region of a PDF page: stored in the scratchpad and opened as a clip. */
async function saveSnapshot(png: Blob, page: number): Promise<void> {
  const stem = fileName.value.replace(/\.pdf$/i, "").slice(0, 60);
  const stamp = new Date().toISOString().replace(/\D/g, "").slice(0, 14);
  try {
    const image = new File([png], `${stem} p${page} ${stamp}.png`, { type: "image/png" });
    const stat = await api().uploadFile(image, `${files.scratchDir}/Snapshots`);
    const clip = await api().createClip({
      title: `${stem} — p. ${page}`,
      content_md: `![[${stat.key}]]\n\n${sourceLink(props.fileKey, page)}`,
    });
    void chats.refreshClips();
    void files.refreshFor([stat.key]);
    openClip(clip.id, { where: "split", pin: true });
  } catch (e) {
    notifyError(e, "Could not save the snapshot");
  }
}

const unzipping = ref(false);
async function unzip(): Promise<void> {
  unzipping.value = true;
  try {
    await files.unzip(props.fileKey);
  } finally {
    unzipping.value = false;
  }
}

async function unlockForNew(): Promise<boolean> {
  return !encrypted.value || noteKey.ensure().catch(() => false);
}

async function unlock(): Promise<void> {
  try {
    if (await noteKey.ensure(locked.value)) await load();
  } catch (e) {
    notifyError(e, "Could not unlock");
  }
}

async function loadTags(): Promise<void> {
  try {
    const t = await api().getFileTags(props.fileKey);
    tags.value = t.tags;
    tagsSource.value = t.source;
  } catch {
    /* missing file: load() reports it */
  }
}

async function editTags(): Promise<void> {
  const next = await promptTags(tags.value);
  if (next === null) return;
  savingTags.value = true;
  try {
    if (!(await drafts.settle(props.fileKey))) throw new Error("this note has text that is not on the server yet");
    const t = await api().setFileTags(props.fileKey, next);
    tags.value = t.tags;
    tagsSource.value = t.source;
    tabs.pin(props.tabId);
    void files.refreshFor([props.fileKey]);
    // Frontmatter edits change the file body (and its etag).
    if (t.source === "frontmatter") {
      if (editing.value) await drafts.remoteChanged(props.fileKey);
      else await load();
    }
  } catch (e) {
    notifyError(e, "Could not save tags");
  } finally {
    savingTags.value = false;
  }
}

// ── editing: autosaved, see docs/PORTAL.md#notes ─────────────────────────
function startEdit(): void {
  if (editing.value) return;
  drafts.open(props.fileKey, content.value, etag.value, encrypted.value);
  editing.value = true;
  tabs.pin(props.tabId);
  tabs.clearEdit(props.tabId);
}

/** Continue a session that already runs: a new note, a rename, a recovered draft. */
function resumeEdit(): boolean {
  const s = drafts.resume(props.fileKey);
  if (!s) return false;
  writable.value = true;
  editing.value = true;
  loading.value = false;
  tabs.pin(props.tabId);
  return true;
}

// A new note exists from its first save on: a reload must not start it over.
watch(
  () => session.value?.etag,
  (tag) => {
    if (tag) tabs.clearEdit(props.tabId);
  },
);

function saveNow(): void {
  void drafts.flush(props.fileKey);
}

/** Show the preview at once; saving goes on in the background. */
async function done(): Promise<void> {
  const s = session.value;
  if (!s) return;
  const key = props.fileKey;
  if (!s.etag && !drafts.isDirty(s)) {
    editing.value = false;
    await drafts.close(key);
    closeTab(props.tabId);
    return;
  }
  content.value = s.front + s.body;
  editing.value = false;
  await drafts.close(key);
  if (editing.value || props.fileKey !== key) return;
  content.value = s.front + s.body;
  etag.value = s.etag;
  if (!drafts.isDirty(s)) lastModified.value = new Date().toISOString();
}

const statusChip = computed(() => {
  const s = session.value;
  if (!s) return null;
  if (s.status === "conflict") return { label: "conflict", cls: "danger", hint: "The server has a different version" };
  if (s.status === "local")
    return s.journalFailed
      ? { label: "not saved", cls: "danger", hint: `Neither the server nor this browser could store it: ${s.error}` }
      : { label: "local only", cls: "warn", hint: `Kept in this browser, retrying. ${s.error}` };
  if (drafts.isDirty(s)) return { label: "syncing", cls: "info busy", hint: "Saving… click to save now (Ctrl+S)" };
  if (!s.etag) return { label: "new", cls: "", hint: "The file is created when you start typing" };
  return { label: "synced", cls: "ok", hint: "Everything is saved" };
});

const canRevert = computed(() => Boolean(session.value && session.value.body !== session.value.startBody));

async function saveCopy(): Promise<void> {
  try {
    const gone = !session.value?.remote;
    const copy = await drafts.saveCopy(props.fileKey);
    openFile(copy, { pin: true });
    if (gone) closeTab(props.tabId);
  } catch (e) {
    notifyError(e, "Could not save the copy");
  }
}

async function dropMine(): Promise<void> {
  editing.value = false;
  await drafts.discard(props.fileKey);
  closeTab(props.tabId);
}

// ── live preview beside the text, when the tab is wide enough ────────────
const LIVE_MIN = 860;
const editBox = ref<HTMLElement | null>(null);
const editWidth = ref(0);
const liveOn = ref(loadString("editor.live") === "on");
const wide = computed(() => editWidth.value >= LIVE_MIN);
const showLive = computed(() => isMarkdown.value && liveOn.value && wide.value);
const liveEl = ref<HTMLElement | null>(null);
const liveText = ref("");
let liveTimer: ReturnType<typeof setTimeout> | undefined;
let scrolled = 0;
function toggleLive(): void {
  liveOn.value = !liveOn.value;
  saveString("editor.live", liveOn.value ? "on" : null);
}
const resizes = new ResizeObserver((entries) => (editWidth.value = entries[entries.length - 1].contentRect.width));
watch(editBox, (el) => {
  resizes.disconnect();
  if (el) resizes.observe(el);
});
function syncScroll(ratio = scrolled): void {
  scrolled = ratio;
  const el = liveEl.value;
  if (el) el.scrollTop = ratio * (el.scrollHeight - el.clientHeight);
}
watch(showLive, (on) => {
  if (!on) return;
  liveText.value = body.value;
  void nextTick(() => syncScroll());
});
watch(body, (text) => {
  clearTimeout(liveTimer);
  if (showLive.value) liveTimer = setTimeout(() => (liveText.value = text), 200);
});
// New text changes the height: stay level with the editor.
watch(liveText, () => syncScroll(), { flush: "post" });
/** Lines of the frontmatter, so the editor counts like the source view. */
const firstLine = computed(() => (session.value?.front.match(/\n/g)?.length ?? 0) + 1);

const showProps = ref(false);
const yaml = computed(() => frontYaml(session.value?.front ?? ""));
function setYaml(ev: Event): void {
  const next = (ev.target as HTMLTextAreaElement).value;
  if (next.trim() !== yaml.value.trim()) drafts.edit(props.fileKey, { front: frontFromYaml(next) });
}

// Locked (here or in another tab): the text leaves the screen.
watch(
  () => noteKey.lockCount,
  () => {
    if (!encrypted.value) return;
    editing.value = false;
    content.value = "";
    void load();
  },
);

// ── right-click layer: the body is a file target; side chats about it ────
const fileName = computed(() => crumbs.value[crumbs.value.length - 1] ?? props.fileKey);
// Encrypted notes get no target: every verb would copy text into the database.
const bodyTarget = computed<Target | null>(() => (encrypted.value ? null : {
  kind: "file",
  ref: props.fileKey,
  label: fileName.value,
  text: isText.value ? parts.value.body : undefined,
  raw: showSource.value,
}));

// Annotations on the file body (text files only).
const annotations = useAnnotationsStore();
const bodyEl = ref<HTMLElement | null>(null);
const fileRefs = computed(() => [props.fileKey]);
const fileNotes = computed(() => (encrypted.value ? [] : annotations.forTargets("file", fileRefs.value)));
// Annotations are placed on the rendered note. In source view nothing else
// loads them, and a request to show one goes back to the preview.
watch(
  () => [showSource.value, props.fileKey] as const,
  ([source, key]) => {
    if (source && !encrypted.value) void annotations.load("file", [key]);
  },
  { immediate: true },
);
let focusSeen = 0;
watch(
  () => [annotations.focusRequest, fileNotes.value] as const,
  ([req, notes]) => {
    if (!req || req.at === focusSeen || !notes.some((a) => a.id === req.id)) return;
    focusSeen = req.at;
    if (showSource.value && Date.now() - req.at < 15_000) noteView.value = "preview";
  },
  { immediate: true },
);
function noteLabel(body: string, quote?: string): string {
  const one = (body || (quote ? `“${quote}”` : "")).replace(/\s+/g, " ").trim();
  return one.length > 60 ? one.slice(0, 59) + "…" : one || "Highlight";
}

const sideChats = ref<Chat[]>([]);
async function loadSideChats(): Promise<void> {
  try {
    sideChats.value = (await api().listChats({ origin_ref: props.fileKey })).filter(isSideChat);
  } catch {
    sideChats.value = [];
  }
}
watch(() => [props.fileKey, chats.revision], () => void loadSideChats(), { immediate: true });

function openSide(c: Chat, ev?: Event): void {
  const me = ev instanceof MouseEvent ? ev : null;
  openChat(c.id, { where: "float", at: me ? toWorkspace(me.clientX + 12, me.clientY + 8) : undefined });
}

// Live updates from /v1/vault/events.
watch(
  () => files.changed[props.fileKey],
  (n, old) => {
    if (!n || n === old) return;
    const tag = files.etagOf(props.fileKey);
    if (drafts.sessions[props.fileKey]) void drafts.remoteChanged(props.fileKey, tag);
    else if (!tag || tag !== etag.value) void load();
  },
);

// A background save finished (recovered text, or the tab was in preview): the
// preview and the next edit must start from the new version.
watch(
  () => Boolean(drafts.sessions[props.fileKey]),
  (running) => {
    if (running) return;
    setTimeout(() => {
      const tag = files.etagOf(props.fileKey);
      if (!editing.value && !loading.value && tag && tag !== etag.value) void load();
    }, 50);
  },
);

watch(dirty, (d) => tabs.setStatus(props.tabId, { dirty: d }), { immediate: true });

onMounted(async () => {
  if (resumeEdit()) return;
  await load();
  if (props.edit && writable.value && !editing.value && !locked.value) startEdit();
});
onBeforeUnmount(() => {
  resizes.disconnect();
  clearTimeout(liveTimer);
  if (editing.value) void drafts.close(props.fileKey);
  if (blobUrl.value) URL.revokeObjectURL(blobUrl.value);
});
</script>

<template>
  <div class="column no-wrap full-height">
    <EntryBanner
      kind="file"
      :ref-id="fileKey"
      :title="fileKey.split('/').pop()"
      :default-icon="fileIcon(fileKey)"
    />
    <div class="row items-center no-wrap q-px-md q-py-sm border-b">
      <q-icon :name="encrypted ? 'lock' : isImage ? 'image' : 'description'" size="20px" class="q-mr-sm text-muted" />
      <div class="col ellipsis-1">
        <span v-for="(c, i) in crumbs" :key="i">
          <span v-if="i < crumbs.length - 1" class="text-muted">{{ c }}</span>
          <span v-else-if="writable && isText" class="text-weight-medium cursor-pointer" @click="renameNote(fileKey)">
            {{ c }}<q-tooltip>Rename</q-tooltip>
          </span>
          <span v-else class="text-weight-medium">{{ c }}</span>
          <span v-if="i < crumbs.length - 1" class="text-muted q-mx-xs">/</span>
        </span>
      </div>
      <span v-if="lastModified && !editing" class="text-caption text-muted q-mr-sm">
        {{ relativeTime(lastModified) }}
        <q-tooltip>Modified {{ fullTime(lastModified) }}</q-tooltip>
      </span>
      <q-badge v-if="!loading && isText && !writable" outline color="grey" label="read-only" class="q-mr-sm">
        <q-tooltip>Outside Pawn/ and not marked “pawn: editable”</q-tooltip>
      </q-badge>
      <template v-if="editing">
        <button v-if="statusChip" type="button" class="pawn-status save-chip q-mr-sm" :class="statusChip.cls" @click="saveNow">
          {{ statusChip.label }}
          <q-tooltip>{{ statusChip.hint }}</q-tooltip>
        </button>
        <q-btn flat dense no-caps icon="undo" label="Revert" class="q-mr-xs" :disable="!canRevert" @click="drafts.revert(fileKey)">
          <q-tooltip>Back to the text from when you started editing (Ctrl+Z undoes it)</q-tooltip>
        </q-btn>
        <q-btn unelevated dense no-caps color="primary" icon="visibility" label="Done" @click="done">
          <q-tooltip>Show the note; it saves by itself</q-tooltip>
        </q-btn>
      </template>
      <SegmentedControl
        v-if="isMarkdown && !editing && !loading && !error && !locked"
        :model-value="noteView"
        :options="VIEWS"
        size="sm"
        icon-only
        aria-label="Note view"
        class="q-mr-xs"
        @update:model-value="setView"
      />
      <q-btn
        v-if="isText && writable && !editing && !loading && !error && !locked"
        flat
        dense
        no-caps
        icon="edit"
        label="Edit"
        @click="startEdit"
      />
      <q-btn v-if="sideChats.length && !encrypted" flat dense no-caps size="sm" icon="question_answer" :label="String(sideChats.length)" class="q-ml-xs">
        <q-tooltip>Side chats about this file</q-tooltip>
        <q-menu auto-close>
          <q-list dense style="min-width: 220px">
            <q-item v-for="c in sideChats" :key="c.id" clickable @click="openSide(c, $event)">
              <q-item-section>
                <q-item-label class="ellipsis-1">{{ c.title || "Side chat" }}</q-item-label>
                <q-item-label v-if="c.origin?.quote" caption class="ellipsis-1">“{{ c.origin.quote }}”</q-item-label>
              </q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
      <q-btn
        v-if="fileNotes.length && !editing"
        flat
        dense
        no-caps
        size="sm"
        icon="sticky_note_2"
        :label="String(fileNotes.length)"
        class="q-ml-xs"
      >
        <q-tooltip>Annotations on this file</q-tooltip>
        <q-menu auto-close>
          <q-list dense style="min-width: 240px; max-width: 340px">
            <q-item v-for="a in fileNotes" :key="a.id" clickable @click="annotations.requestFocus(a.id)">
              <q-item-section>
                <q-item-label class="ellipsis-1">{{ noteLabel(a.body_md, a.anchor?.exact) }}</q-item-label>
                <q-item-label v-if="a.body_md && a.anchor" caption class="ellipsis-1">“{{ a.anchor.exact }}”</q-item-label>
              </q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
      <q-btn v-if="!isText && blobUrl" flat dense round icon="download" class="q-ml-xs" aria-label="Download" :href="blobUrl" :download="fileName" />
      <q-btn flat dense round icon="refresh" class="q-ml-xs" aria-label="Reload" :disable="editing" @click="load" />
      <q-btn v-if="isMarkdown && writable && !loading && !error" flat dense round icon="more_vert" aria-label="Note actions">
        <q-menu auto-close anchor="bottom right" self="top right">
          <q-list dense style="min-width: 190px">
            <q-item clickable @click="renameNote(fileKey)">
              <q-item-section avatar><q-icon name="edit" /></q-item-section>
              <q-item-section>Rename…</q-item-section>
            </q-item>
            <q-item v-if="!encrypted" clickable :disable="editing" @click="encryptNote(fileKey)">
              <q-item-section avatar><q-icon name="lock" /></q-item-section>
              <q-item-section>Encrypt…</q-item-section>
            </q-item>
            <template v-else>
              <q-item v-if="!locked" clickable @click="drafts.lockNotes()">
                <q-item-section avatar><q-icon name="lock_reset" /></q-item-section>
                <q-item-section>Lock encrypted notes</q-item-section>
              </q-item>
              <q-item v-if="!locked" clickable :disable="editing" @click="decryptNote(fileKey)">
                <q-item-section avatar><q-icon name="lock_open" /></q-item-section>
                <q-item-section>Decrypt to plain note…</q-item-section>
              </q-item>
            </template>
          </q-list>
        </q-menu>
      </q-btn>
    </div>

    <div v-if="!loading && !error && !encrypted" class="row items-center q-px-md q-py-xs border-b tag-row">
      <q-icon name="sell" size="14px" class="text-muted q-mr-xs" />
      <span v-for="t in tags" :key="t" class="tag-chip cursor-pointer" @click="editTags">#{{ t }}</span>
      <q-btn
        flat
        dense
        no-caps
        size="sm"
        :label="tags.length ? 'Edit' : 'Add tags'"
        :loading="savingTags"
        :disable="Boolean(session && !session.etag)"
        class="text-muted"
        @click="editTags"
      >
        <q-tooltip>
          {{
            tagsSource !== "frontmatter" && !fileKey.startsWith(`${files.agentRoot}/`)
              ? "Stored by Pawn, not in the file"
              : "Saved in the note's frontmatter"
          }}
        </q-tooltip>
      </q-btn>
    </div>

    <q-banner v-if="transcriptSession" dense class="pawn-banner">
      This note is the transcript for {{ transcriptSession }}.
      <template #action>
        <q-btn flat dense no-caps label="Open as session" @click="openSession(transcriptSession)" />
      </template>
    </q-banner>
    <q-banner v-else-if="eventId" dense class="pawn-banner">
      This note is a day event.
      <template #action>
        <q-btn
          flat
          dense
          no-caps
          label="Open in Day"
          @click="openDay({ date: eventDay || undefined, eventId })"
        />
      </template>
    </q-banner>

    <q-banner v-if="session?.status === 'conflict'" dense class="pawn-banner danger" role="alert">
      {{
        session.remote
          ? "This note was also changed elsewhere. Autosave is paused; your text is safe in this browser."
          : "This file was deleted elsewhere. Your text is safe in this browser."
      }}
      <template #action>
        <q-btn flat dense no-caps label="Keep mine" @click="drafts.keepMine(fileKey)" />
        <q-btn v-if="session.remote" flat dense no-caps label="Take theirs" @click="drafts.takeTheirs(fileKey)" />
        <q-btn v-else flat dense no-caps label="Discard mine" @click="dropMine" />
        <q-btn flat dense no-caps label="Save mine as a copy" @click="saveCopy" />
      </template>
    </q-banner>
    <q-banner v-if="session?.discarded" dense class="pawn-banner warn">
      Another version of your text is kept in this browser.
      <template #action>
        <q-btn flat dense no-caps label="Restore it" @click="drafts.restoreDiscarded(fileKey)" />
        <q-btn flat dense no-caps label="Dismiss" @click="drafts.dismissDiscarded(fileKey)" />
      </template>
    </q-banner>

    <div v-if="loading" class="col flex flex-center"><q-spinner size="32px" /></div>
    <div v-else-if="error" class="col flex flex-center column text-muted">
      <q-icon name="error_outline" size="40px" />
      <div class="q-mt-sm">{{ error }}</div>
    </div>
    <div v-else-if="locked" class="col flex flex-center column text-muted">
      <q-icon name="lock" size="40px" />
      <div class="q-my-md">This note is encrypted.</div>
      <q-btn unelevated no-caps color="primary" icon="lock_open" label="Unlock" @click="unlock" />
    </div>
    <div v-else-if="editing" class="col column no-wrap editor-wrap" :class="{ 'q-pa-md': !isMarkdown }">
      <div v-if="session && isMarkdown && !encrypted" class="props">
        <button type="button" class="props-head" :aria-expanded="showProps" @click="showProps = !showProps">
          <q-icon :name="showProps ? 'expand_more' : 'chevron_right'" /> Properties
        </button>
        <textarea
          v-if="showProps"
          class="props-yaml"
          :value="yaml"
          :rows="yaml.split('\n').length"
          aria-label="Note properties (YAML)"
          spellcheck="false"
          @change="setYaml"
        />
      </div>
      <div ref="editBox" class="col row no-wrap editor-wrap">
        <div class="col editor-wrap full-height">
          <CodeEditor
            v-model="body"
            :prose="isMarkdown"
            :first-line="firstLine"
            @save="saveNow"
            @blur="saveNow"
            @scrolled="syncScroll"
          >
            <template #tools>
              <button
                v-if="wide"
                type="button"
                class="ed-btn"
                :class="{ on: liveOn }"
                :aria-pressed="liveOn"
                aria-label="Live preview"
                @click="toggleLive"
              >
                <q-icon name="vertical_split" />
                <q-tooltip :delay="400">Live preview beside the text</q-tooltip>
              </button>
            </template>
          </CodeEditor>
        </div>
        <div v-if="showLive" ref="liveEl" class="col live pawn-scroll full-height" aria-label="Live preview">
          <MarkdownView class="note-body" :source="liveText" :from-key="fileKey" />
        </div>
      </div>
    </div>
    <div v-else class="col pawn-scroll file-scroll">
      <div class="row no-wrap q-pa-lg file-row" :class="{ 'pdf-row': pdf }">
      <div ref="bodyEl" v-target="bodyTarget" class="col file-body">
        <PdfView v-if="pdf" :key="blobUrl" :blob="pdf" :file-key="fileKey" @snapshot="saveSnapshot" />
        <img v-else-if="isImage" :src="blobUrl" :alt="fileKey" class="file-image" />
        <div v-else-if="!isText" class="text-muted">
          No preview for this file type.
          <a :href="blobUrl" :download="crumbs[crumbs.length - 1]">Download</a>
          <div v-if="/\.zip$/i.test(fileKey)" class="q-mt-md">
            <q-btn
              outline
              no-caps
              color="primary"
              icon="folder_zip"
              label="Extract to folder…"
              :loading="unzipping"
              @click="unzip"
            />
          </div>
        </div>
        <SourceView v-else-if="showSource || !isMarkdown" :source="content" :lang="sourceLang(fileKey)" />
        <template v-else>
          <div v-if="parts.frontmatter && parts.frontmatter.fields.length" class="frontmatter q-mb-md">
            <div v-for="[k, v] in parts.frontmatter.fields" :key="k" class="row no-wrap">
              <span class="fm-key text-muted">{{ k }}</span>
              <span class="col fm-value">{{ v }}</span>
            </div>
          </div>
          <MarkdownView class="note-body" :source="parts.body" :from-key="fileKey" />
        </template>
      </div>
      <AnnotationLayer v-if="pdf || (isText && !encrypted && !showSource)" kind="file" :refs="fileRefs" :root-for="() => bodyEl" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.file-row {
  max-width: 1100px;
  margin: 0 auto;
  justify-content: center;
}
.file-body {
  max-width: 860px;
  min-width: 0;
}
.pdf-row {
  max-width: 1400px;
}
.pdf-row .file-body {
  max-width: none;
}
/* In a narrow split the page needs the room: click a highlight for its note. */
.file-scroll {
  container-type: inline-size;
}
@container (max-width: 760px) {
  .pdf-row {
    padding: 8px;
  }
  .pdf-row :deep(.ann-gutter) {
    display: none;
  }
}
.tag-row {
  min-height: 30px;
}
.editor-wrap {
  min-height: 0;
}
.live {
  min-width: 0;
  padding: 20px 24px 40vh;
  border-left: 1px solid var(--pawn-border);
}
.save-chip {
  border: 0;
  cursor: pointer;
  font-family: inherit;
}
.props {
  flex: none;
  width: 100%;
  padding: 8px 16px 0;
  font: 15px var(--pawn-mono);
}
.props-head {
  border: 0;
  padding: 0;
  background: none;
  color: var(--pawn-muted);
  font-family: inherit;
  font-size: 0.78rem;
  cursor: pointer;
}
.props-yaml {
  display: block;
  width: 100%;
  margin-top: 6px;
  padding: 6px 10px;
  resize: vertical;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-code-bg);
  color: inherit;
  font-family: var(--pawn-mono);
  font-size: 0.8rem;
}
.file-image {
  max-width: 100%;
  border-radius: 4px;
}
.frontmatter {
  font-size: 0.85rem;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  padding: 6px 10px;
}
.fm-key {
  width: 120px;
  flex: none;
}
.fm-value {
  min-width: 0;
  overflow-wrap: anywhere;
}
.note-body {
  font-size: 1rem;
  line-height: 1.7;
}
</style>
