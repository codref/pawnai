<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import {
  api,
  HttpError,
  type AnswerFlag,
  type Chat,
  type ChatDetail,
  type ChatImage,
  type ChatResource,
  type MessageContext,
  type PulseEventRef,
  type SkillProposalRef,
  type LearnedFact,
  type WorkflowActionRef,
} from "@/api";
import { useAnnotationsStore } from "@/stores/annotations";
import { isSideChat, useChatsStore } from "@/stores/chats";
import { useComposerStore } from "@/stores/composer";
import { useFilesStore } from "@/stores/files";
import { useTabsStore } from "@/stores/tabs";
import { closeTab, openChat, openClip, openFile } from "@/router";
import { promptTags, promptText } from "@/lib/dialogs";
import { toChatImage } from "@/lib/attachments";
import { ICONS } from "@/lib/icons";
import EntryBanner from "@/components/style/EntryBanner.vue";
import { errorText, isAbort, notifyError } from "@/lib/errors";
import { vTarget, type Target } from "@/lib/targets";
import { toWorkspace } from "@/lib/workspace";
import { useBrainmapStore } from "@/stores/brainmap";
import { useBoardsStore } from "@/stores/boards";
import { openBrainmap } from "@/router";
import { TASK_PROMPT } from "@/lib/actions";
import { webQuoteDraft } from "@/lib/quoteDraft";
import { isBook, openBook } from "@/lib/books";
import { openPreview } from "@/lib/linkPreview";
import { parseArchiveCommand } from "@/lib/archive";
import { parseFlagCommand, systemIssueId } from "@/lib/flag";
import FaultCard from "@/components/FaultCard.vue";
import FlagButton from "@/components/FlagButton.vue";
import { useQualityStore } from "@/stores/quality";
import { agoLabel, clockTime, dayKey, dayLabel, fullTime, relativeTime } from "@/lib/time";
import { Notify } from "quasar";
import MarkdownView from "@/components/MarkdownView.vue";
import AnnotationLayer from "@/components/AnnotationLayer.vue";
import ChatComposer from "@/components/ChatComposer.vue";
import PulseCard from "@/components/PulseCard.vue";
import SkillProposalCard from "@/components/SkillProposalCard.vue";
import LearnedChip from "@/components/LearnedChip.vue";
import WorkflowActionCard from "@/components/WorkflowActionCard.vue";
import ChatScrollRail from "@/components/ChatScrollRail.vue";
import { useChatReading } from "@/lib/chatScroll";
import PulseDock from "@/components/PulseDock.vue";
import ResourceDock from "@/components/ResourceDock.vue";
import { usePulsesStore } from "@/stores/pulses";

// Embedded beside a board (`board` set, no tab of its own): every turn sends the
// board's selected cards; the ghosts a turn proposes reload the board.
const props = defineProps<{ id: string; tabId?: string; board?: string; initialPrompt?: string }>();
const chats = useChatsStore();
const files = useFilesStore();
const tabs = useTabsStore();
const composer = useComposerStore();
const boards = useBoardsStore();
const boardStore = props.board ? useBrainmapStore(props.board) : null;
const pulses = usePulsesStore();
const quality = useQualityStore();
/** Set in a System chat: the quality issue it is about. */
const issueId = computed(() => systemIssueId(props.id));

/** Tab status and pinning only apply when the chat has a tab of its own. */
function setTab(status: Parameters<typeof tabs.setStatus>[1]): void {
  if (props.tabId) tabs.setStatus(props.tabId, status);
}
function pinTab(): void {
  if (props.tabId) tabs.pin(props.tabId);
}

interface UiMessage {
  key: string;
  id: string | null;
  seq?: number;
  role: string;
  content: string;
  context: MessageContext;
  pending?: boolean;
  progress?: string[];
  error?: string;
  note?: string;
  archived?: boolean;
  created_at?: string | null;
  /** Catalog id that answered (assistant messages). */
  model?: string | null;
  flag?: AnswerFlag | null;
}

let localSeq = 0;
const chat = ref<ChatDetail | null>(null);
const messages = ref<UiMessage[]>([]);
const loading = ref(true);
const loadError = ref("");
const draft = ref("");
/** Context notes live in the composer store so other panels can add to them. */
const contextNotes = computed<string[]>({
  get: () => composer.notesFor(props.id),
  set: (v) => {
    composer.clearNotes(props.id);
    v.forEach((p) => composer.addNote(props.id, p));
  },
});
const streaming = ref(false);
const scroller = ref<HTMLElement | null>(null);
const input = ref<{ focus: () => void } | null>(null);
/** Object URLs of images in this session's own messages, by local message key. */
const localThumbs = ref<Record<string, string[]>>({});
/** Object URLs for images persisted in the vault (reloads, forks), by vault key. */
const imageUrls = ref<Record<string, string>>({});
const requested = new Set<string>();

function loadPersistedImages(): void {
  for (const m of messages.value) {
    for (const im of m.context.images ?? []) {
      const key = im.path;
      if (!key || requested.has(key) || localThumbs.value[m.key]) continue;
      requested.add(key);
      api()
        .readFileBlob(key)
        .then((blob) => {
          imageUrls.value = { ...imageUrls.value, [key]: URL.createObjectURL(blob) };
        })
        .catch(() => requested.delete(key));
    }
  }
}
watch(messages, loadPersistedImages, { deep: false });
let abort: AbortController | null = null;
/** Reading position, unread tracking and the scroll rail's navigation. */
const reading = useChatReading(props.id, scroller, messages);

function toUi(m: ChatDetail["messages"][number]): UiMessage {
  return {
    key: m.id,
    id: m.id,
    seq: m.seq,
    role: m.role,
    content: m.content,
    context: m.context ?? {},
    archived: !!m.archived,
    created_at: m.created_at,
    model: m.model,
    flag: m.flag ?? null,
  };
}

/** "ollama@gemma4:26b" → "gemma4:26b"; the full id is in the tooltip. */
function modelLabel(id: string): string {
  const at = id.indexOf("@");
  return at >= 0 ? id.slice(at + 1) : id;
}

// ── time stamps ──────────────────────────────────────────────────────────
// Each message shows its wall clock (and "2h ago" within a day); a divider
// marks where the chat crosses into another day.

/** Ticks every minute so "5m ago" and Today/Yesterday stay current. */
const now = ref(Date.now());
const nowTimer = setInterval(() => (now.value = Date.now()), 60_000);

/** Day label to draw above a message, keyed by message key (first visible message of each day). */
const dayBreaks = computed(() => {
  const out: Record<string, string> = {};
  let last = "";
  for (const m of messages.value) {
    if (folds.value.hidden.has(m.key) || !m.created_at) continue;
    const k = dayKey(m.created_at);
    if (k && k !== last) out[m.key] = dayLabel(m.created_at, now.value);
    last = k || last;
  }
  return out;
});

function stampOf(m: UiMessage): string {
  if (!m.created_at) return "";
  const ago = agoLabel(m.created_at, now.value);
  return ago ? `${clockTime(m.created_at)} · ${ago}` : clockTime(m.created_at);
}

// ── pulse cards ──────────────────────────────────────────────────────────
// A pulse posts cards here (alerts, repairs, a requested run) between turns;
// the agent's own changes come with its answer (`pulse_events`).

/** The card a pulse posted (`context.pulse`), as an event ref. */
function postedPulse(m: UiMessage): PulseEventRef | null {
  const p = m.context.pulse as Record<string, unknown> | undefined;
  if (!p || typeof p.id !== "string") return null;
  return {
    id: String(p.event_id ?? ""),
    pulse_id: p.id,
    kind: String(p.kind ?? ""),
    name: typeof p.name === "string" ? p.name : undefined,
    item_id: typeof p.item_id === "string" ? p.item_id : null,
  };
}

/** Consecutive cards from one pulse fold into the last one (unless unfolded). */
const unfolded = ref<Set<string>>(new Set());
const folds = computed(() => {
  const hidden = new Set<string>();
  const counts: Record<string, number> = {};
  let run: UiMessage[] = [];
  const flush = (): void => {
    if (run.length > 1) {
      const last = run[run.length - 1];
      if (!unfolded.value.has(last.key)) {
        for (const m of run.slice(0, -1)) hidden.add(m.key);
        counts[last.key] = run.length - 1;
      }
    }
    run = [];
  };
  for (const m of messages.value) {
    const ref = postedPulse(m);
    if (ref && run.length && postedPulse(run[0])?.pulse_id === ref.pulse_id) run.push(m);
    else {
      flush();
      if (ref) run = [m];
    }
  }
  flush();
  return { hidden, counts };
});

function unfold(key: string): void {
  unfolded.value = new Set([...unfolded.value, key]);
}

function turnWorkflows(m: UiMessage): WorkflowActionRef[] {
  const list = m.context.workflow_actions;
  return Array.isArray(list) ? (list as WorkflowActionRef[]) : [];
}

function turnSkills(m: UiMessage): SkillProposalRef[] {
  const list = m.context.skill_proposals;
  return Array.isArray(list) ? (list as SkillProposalRef[]) : [];
}

function turnLearned(m: UiMessage): LearnedFact[] {
  const list = m.context.learned;
  return Array.isArray(list) ? (list as LearnedFact[]) : [];
}

function turnPulses(m: UiMessage): PulseEventRef[] {
  const list = m.context.pulse_events;
  return Array.isArray(list) ? (list as PulseEventRef[]) : [];
}

function lastSeq(): number {
  return messages.value.reduce((max, m) => (m.seq !== undefined && m.seq > max ? m.seq : max), -1);
}

const POLL_MS = 30_000;
let pollTimer: ReturnType<typeof setInterval> | null = null;

/** Pick up cards that pulses posted since the last look (only for chats with pulses). */
async function pollPulseCards(): Promise<void> {
  if (streaming.value || document.visibilityState !== "visible" || !chat.value?.pulse_count) return;
  try {
    const fresh = await api().chatMessagesSince(props.id, lastSeq());
    const known = new Set(messages.value.map((m) => m.id).filter(Boolean));
    const added = fresh.filter((m) => !known.has(m.id)).map(toUi);
    if (!added.length || streaming.value) return;
    const stick = nearBottom();
    messages.value.push(...added);
    for (const m of added) {
      const ref = postedPulse(m);
      if (ref) void pulses.refresh(ref.pulse_id);
    }
    chats.touched();
    if (stick) void scrollToBottom();
  } catch {
    /* offline or deleted: the next poll tries again */
  }
}

// After a workflow send is approved on its card, the server runs one more turn
// in this chat and posts the answer; poll briefly until it lands.
const FOLLOW_MS = 3_000;
const FOLLOW_FOR_MS = 180_000;
let followTimer: ReturnType<typeof setInterval> | null = null;

function stopFollowUp(): void {
  if (followTimer) clearInterval(followTimer);
  followTimer = null;
}

function awaitFollowUp(runId: string): void {
  stopFollowUp();
  const until = Date.now() + FOLLOW_FOR_MS;
  followTimer = setInterval(async () => {
    if (Date.now() > until) return stopFollowUp();
    if (streaming.value) return;
    try {
      const fresh = await api().chatMessagesSince(props.id, lastSeq());
      const known = new Set(messages.value.map((m) => m.id).filter(Boolean));
      const added = fresh.filter((m) => !known.has(m.id)).map(toUi);
      if (!added.length || streaming.value) return;
      const stick = nearBottom();
      messages.value.push(...added);
      chats.touched();
      if (stick) void scrollToBottom();
      const done = added.some(
        (m) => (m.context as { workflow_follow_up?: { run_id?: string } }).workflow_follow_up?.run_id === runId,
      );
      if (done) stopFollowUp();
    } catch {
      /* offline: the next tick tries again */
    }
  }, FOLLOW_MS);
}

// A turn keeps running when its tab is closed. Opened again meanwhile, the chat
// shows it as pending and looks for the stored answer.
const ANSWER_MS = 3_000;
let answerTimer: ReturnType<typeof setTimeout> | null = null;
let unmounted = false;

function awaitAnswer(): void {
  if (answerTimer) clearTimeout(answerTimer);
  answerTimer = null;
  if (unmounted) return;
  if (!messages.value.some((m) => m.pending)) {
    messages.value.push({
      key: `local-${localSeq++}`,
      id: null,
      role: "assistant",
      content: "",
      context: {},
      pending: true,
      progress: ["Still working on the answer…"],
    });
  }
  answerTimer = setTimeout(async () => {
    answerTimer = null;
    if (streaming.value) return;
    try {
      const fresh = await api().getChat(props.id, { includeArchived: showArchived.value });
      if (unmounted || streaming.value) return;
      if (fresh.answering) return awaitAnswer();
      const stick = nearBottom();
      chat.value = fresh;
      messages.value = fresh.messages.map(toUi);
      chats.touched();
      void loadResources();
      if (stick) void scrollToBottom();
    } catch {
      awaitAnswer(); // offline: the next look tries again
    }
  }, ANSWER_MS);
}

function startPulsePoll(): void {
  if (pollTimer || !chat.value?.pulse_count) return;
  pollTimer = setInterval(() => void pollPulseCards(), POLL_MS);
}

// Vault files this chat wrote (the Resources dock; also resolves bare names in answers).
const resources = ref<ChatResource[]>([]);
const resourceKeys = computed(() => resources.value.filter((r) => !r.deleted).map((r) => r.key));
async function loadResources(): Promise<void> {
  const id = props.id;
  try {
    const rows = await api().chatResources(id);
    if (id === props.id) resources.value = rows;
  } catch {
    // The dock is a convenience; the "Wrote" chips stay.
  }
}

async function load(): Promise<void> {
  loading.value = true;
  loadError.value = "";
  try {
    chat.value = await api().getChat(props.id, { includeArchived: showArchived.value });
    messages.value = chat.value.messages.map(toUi);
    setTab({ title: chat.value.title || "New chat" });
    resources.value = [];
    if (chat.value.resource_count || chat.value.messages.some((m) => m.context?.written_files?.length)) {
      void loadResources();
    }
    if (chat.value.answering) awaitAnswer();
    // The scroller mounts once loading ends; its first resize restores the
    // reading position (first unread, saved anchor, or the bottom).
  } catch (e) {
    loadError.value = e instanceof HttpError && e.status === 404 ? "This chat no longer exists." : errorText(e);
  } finally {
    loading.value = false;
  }
}

/** Header fields only: never clobber messages mid-stream. */
async function refreshMeta(): Promise<void> {
  try {
    const fresh = await api().getChat(props.id);
    if (chat.value) Object.assign(chat.value, { ...fresh, messages: chat.value.messages });
    setTab({ title: fresh.title || "New chat" });
  } catch {
    /* deleted or offline: the sidebar reports it */
  }
}

async function scrollToBottom(): Promise<void> {
  reading.release();
  await nextTick();
  const el = scroller.value;
  if (el) el.scrollTop = el.scrollHeight;
}

function nearBottom(): boolean {
  const el = scroller.value;
  return !el || el.scrollHeight - el.scrollTop - el.clientHeight < 120;
}

// ── archived messages ("/archive <date>"; hidden here, still searchable) ──
const showArchived = ref(false);
const archivedCount = computed(() => chat.value?.archived_messages ?? 0);

async function setShowArchived(on: boolean): Promise<void> {
  showArchived.value = on;
  await load();
  if (!on) void scrollToBottom();
}

/** Runs "/flag [note]" here (no model turn): flags the last answer. */
async function runFlagCommand(text: string): Promise<boolean> {
  const note = parseFlagCommand(text);
  if (note === null) return false;
  const toast = (message: string, type?: string) =>
    Notify.create({ message, type, timeout: 3000, position: "bottom-right" });
  const last = [...messages.value].reverse().find((m) => m.role === "assistant" && m.id && !postedPulse(m));
  if (!last?.id) {
    toast("There is no answer to flag yet.", "warning");
    return true;
  }
  draft.value = "";
  try {
    last.flag = await api().flagAnswer(last.id, {
      note: note || last.flag?.note,
      reason: last.flag?.reason,
      surface: "slash",
    });
    toast("Flagged the last answer. It is listed under System.");
    void quality.refresh();
  } catch (e) {
    draft.value = text;
    notifyError(e, "Could not flag the answer");
  }
  return true;
}

/** Runs "/archive …" / "/unarchive" here (no model turn); false when *text* is neither. */
async function runArchiveCommand(text: string): Promise<boolean> {
  const cmd = parseArchiveCommand(text);
  if (!cmd) return false;
  const toast = (message: string, type?: string) =>
    Notify.create({ message, type, timeout: 3000, position: "bottom-right" });
  if (cmd.kind === "usage") {
    toast(cmd.text, "warning");
    return true;
  }
  draft.value = "";
  try {
    if (cmd.kind === "archive") {
      const out = await api().archiveChatMessages(props.id, cmd.before);
      toast(
        out.archived
          ? `Archived ${out.archived} message${out.archived === 1 ? "" : "s"} ${cmd.label}. Search still finds them.`
          : `No messages ${cmd.label} to archive.`,
      );
      showArchived.value = false;
    } else {
      const out = await api().unarchiveChatMessages(props.id);
      toast(out.restored ? `Restored ${out.restored} archived message${out.restored === 1 ? "" : "s"}.` : "Nothing is archived.");
    }
    await load();
    void scrollToBottom();
  } catch (e) {
    draft.value = text;
    notifyError(e, "Could not change archived messages");
  }
  return true;
}

async function send(attached: File[] = []): Promise<void> {
  const text = draft.value.trim();
  if ((!text && !attached.length) || streaming.value) return;
  if (!attached.length && ((await runArchiveCommand(text)) || (await runFlagCommand(text)))) return;
  let images: ChatImage[] = [];
  try {
    images = await Promise.all(attached.map(toChatImage));
  } catch (e) {
    notifyError(e, "Could not read the image");
    return;
  }
  const notes = [...contextNotes.value];
  draft.value = "";
  contextNotes.value = [];
  const user: UiMessage = {
    key: `local-${localSeq++}`,
    id: null,
    role: "user",
    created_at: new Date().toISOString(),
    content: text,
    context: {
      ...(notes.length ? { notes } : {}),
      ...(images.length
        ? { images: images.map(({ filename, media_type }) => ({ filename, media_type, role: "question" })) }
        : {}),
    },
  };
  if (images.length) {
    localThumbs.value = {
      ...localThumbs.value,
      [user.key]: images.map((i) => `data:${i.media_type};base64,${i.data_base64}`),
    };
  }
  // A new turn takes over from a pending bubble left by an earlier one.
  messages.value = messages.value.filter((m) => !m.pending);
  const reply: UiMessage = {
    key: `local-${localSeq++}`,
    id: null,
    role: "assistant",
    content: "",
    context: {},
    pending: true,
    progress: [],
  };
  messages.value.push(user, reply);
  // Reactive proxies of the pushed rows, so handler writes re-render.
  const u = messages.value[messages.value.length - 2];
  const r = messages.value[messages.value.length - 1];
  await scrollToBottom();

  pinTab();
  streaming.value = true;
  setTab({ busy: true });
  const ctl = new AbortController();
  abort = ctl;
  // The composer unlocks once the answer is stored; the stream may stay open
  // a little longer while the chat gets its automatic title and tags.
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    r.pending = false;
    if (abort === ctl) {
      streaming.value = false;
      abort = null;
    }
    setTab({ busy: false });
    if (!r.content && !r.error && !r.note) r.note = "No answer.";
    chats.touched();
    void scrollToBottom();
    input.value?.focus();
  };
  try {
    await api().sendMessage(
      props.id,
      {
        message: text,
        context: notes.map((path) => ({ path, inline: false })),
        model: chats.model || null,
        ...(images.length ? { images } : {}),
        ...(chats.reasoning ? { reasoning: chats.reasoning } : {}),
        ...(chats.route ? { route: chats.route } : {}),
        ...(boardStore ? { board_selection: [...boardStore.selection] } : {}),
      },
      {
        onMessage: (m) => {
          if (m.role === "user") {
            u.id = m.id;
            u.seq = m.seq;
            reading.markSeen(m.seq);
          } else {
            r.id = m.id;
            r.seq = m.seq;
            r.created_at = new Date().toISOString();
            r.model = m.model ?? null;
            release();
          }
        },
        onChat: (c) => {
          if (chat.value) {
            chat.value.title = c.title;
            chat.value.tags = c.tags;
          }
          setTab({ title: c.title || "New chat" });
          chats.touched();
          void chats.refreshTags();
        },
        onProgress: (t) => {
          if (!t) return;
          const stick = nearBottom();
          r.progress = [...(r.progress ?? []), t];
          if (stick) void scrollToBottom();
        },
        onAnswer: (content) => {
          const stick = nearBottom();
          r.content = content;
          if (stick) void scrollToBottom();
        },
        onFiles: (paths) => {
          r.context = { ...r.context, written_files: paths };
          files.noteWritten(paths);
          void loadResources();
        },
        onBoard: (b) => {
          r.context = { ...r.context, board_proposals: b.proposals.map((p) => p.id) };
          if (boardStore) void boardStore.load();
        },
        onSkills: (proposals) => {
          r.context = { ...r.context, skill_proposals: proposals };
        },
        onLearned: (facts) => {
          const stick = nearBottom();
          r.context = { ...r.context, learned: facts };
          if (stick) void scrollToBottom();
        },
        onWorkflows: (actions) => {
          r.context = { ...r.context, workflow_actions: actions };
        },
        onPulses: (events) => {
          r.context = { ...r.context, pulse_events: events };
          for (const pid of new Set(events.map((e) => e.pulse_id))) void pulses.refresh(pid);
        },
        onJob: () => {
          r.note = "Queued as a background job; the answer will land in the jobs list.";
        },
        onError: (message) => {
          r.error = message;
        },
      },
      ctl.signal,
    );
  } catch (e) {
    if (!released) {
      if (isAbort(e)) r.note = "Stopped waiting. If Pawn finishes the answer, it is saved in this chat.";
      else r.error = errorText(e);
    }
  } finally {
    release();
    await refreshMeta();
    await refreshMarks(r);
    startPulsePoll();
  }
}

/** A check may have caught the new answer: show its mark without a reload. */
async function refreshMarks(m: UiMessage): Promise<void> {
  void quality.refresh();
  if (!m.id || m.seq === undefined) return;
  try {
    const [fresh] = await api().chatMessagesSince(props.id, m.seq - 1);
    if (fresh?.id === m.id && !m.flag) m.flag = fresh.flag ?? null;
  } catch {
    /* the mark shows on the next load */
  }
}

function stop(): void {
  abort?.abort();
}

// ── header actions ───────────────────────────────────────────────────────
async function rename(): Promise<void> {
  if (!chat.value) return;
  const title = await promptText("Rename chat", chat.value.title);
  if (title !== null && (await chats.patchChat(props.id, { title }))) {
    chat.value.title = title;
    chat.value.title_auto = false;
    setTab({ title });
  }
}

async function editTags(): Promise<void> {
  if (!chat.value) return;
  const tags = await promptTags(chat.value.tags);
  if (tags === null) return;
  const updated = await chats.patchChat(props.id, { tags });
  if (updated) {
    chat.value.tags = updated.tags;
    chat.value.tags_auto = false;
  }
}

async function togglePin(): Promise<void> {
  if (!chat.value) return;
  const updated = await chats.patchChat(props.id, { pinned: !chat.value.pinned });
  if (updated) chat.value.pinned = updated.pinned;
}

async function toggleArchive(): Promise<void> {
  if (!chat.value) return;
  const updated = await chats.patchChat(props.id, { archived: !chat.value.archived });
  if (updated) chat.value.archived = updated.archived;
}

function openWritten(path: string): void {
  files.markSeen(path);
  openFile(path);
}

function baseName(path: string): string {
  return path.split("/").pop() ?? path;
}

function copy(text: string): void {
  void navigator.clipboard?.writeText(text).catch(() => {});
}

watch(
  () => chats.revision,
  () => void refreshMeta(),
);

// ── right-click layer: message targets, side chats, focus requests ──────
function excerpt(text: string, n = 48): string {
  const one = text.replace(/[*_`#>]+/g, "").replace(/\s+/g, " ").trim();
  return one.length > n ? one.slice(0, n - 1) + "…" : one;
}

// Annotations on every saved message of this chat (one batched load).
const annotations = useAnnotationsStore();
const annotatedIds = computed(() => messages.value.filter((m) => m.id && !m.pending).map((m) => m.id as string));
function messageRoot(id: string): HTMLElement | null {
  return scroller.value?.querySelector<HTMLElement>(`[data-mid="${CSS.escape(id)}"]`) ?? null;
}

function messageTarget(m: UiMessage): Target | null {
  if (!m.id || m.pending) return null;
  return {
    kind: "message",
    ref: m.id,
    chatId: props.id,
    role: m.role,
    label: `${m.role === "user" ? "You" : "Pawn"}: ${excerpt(m.content)}`,
    text: m.content,
  };
}

/** Unpromoted side chats of this chat, keyed by the message they came from. */
const sideByMessage = computed(() => {
  const out = new Map<string, Chat[]>();
  for (const c of chat.value?.side_chats ?? []) {
    if (!isSideChat(c) || !c.origin) continue;
    const ids =
      c.origin.kind === "messages" && Array.isArray((c.origin.anchor as { message_ids?: string[] })?.message_ids)
        ? (c.origin.anchor as { message_ids: string[] }).message_ids
        : [c.origin.ref];
    for (const id of ids) out.set(id, [...(out.get(id) ?? []), c]);
  }
  return out;
});

function openSide(c: Chat, ev?: Event): void {
  const me = ev instanceof MouseEvent ? ev : null;
  openChat(c.id, { where: "float", at: me ? toWorkspace(me.clientX + 12, me.clientY + 8) : undefined });
}

function sideTitle(c: Chat): string {
  return c.title || (c.origin?.quote ? `“${excerpt(c.origin.quote, 40)}”` : "Side chat");
}

// This chat as a side chat: where it came from.
const origin = computed(() => chat.value?.origin ?? null);
function openOrigin(): void {
  const o = origin.value;
  if (!o) return;
  if (o.kind === "message" || o.kind === "messages") {
    const src = o.chat_id || chat.value?.parent_chat_id;
    if (!src) return;
    openChat(src);
    chats.requestFocus(src, o.ref);
  } else if (o.kind === "file") openFile(o.ref);
  else if (o.kind === "clip") openClip(o.ref);
  else if (o.kind === "chat") openChat(o.ref);
  else if (isBook(o.ref)) return void openBook(o.ref, { part: o.part, mark: o.annotation_id });
  else if (o.kind === "web") openPreview(o.ref);
  else if (o.kind === "item" || o.kind === "item_task") openBrainmap("items", `item:${o.ref}`);
  // Asked from an annotation: jump to its highlight too.
  if (o.annotation_id) annotations.requestFocus(o.annotation_id);
}

async function promote(): Promise<void> {
  const updated = await chats.patchChat(props.id, { promoted: true });
  if (updated && chat.value) chat.value.origin = updated.origin;
}

const flashId = ref("");
function jumpToMessage(messageId: string): void {
  const el = scroller.value?.querySelector<HTMLElement>(`[data-mid="${CSS.escape(messageId)}"]`);
  if (!el) return;
  reading.release();
  el.scrollIntoView({ block: "center", behavior: "smooth" });
  flashId.value = messageId;
  setTimeout(() => {
    if (flashId.value === messageId) flashId.value = "";
  }, 1600);
}
async function focusOn(req: { chatId: string; messageId: string } | null): Promise<void> {
  if (!req || req.chatId !== props.id) return;
  if (loading.value) await load();
  await nextTick();
  // A search hit on an archived message: show the archived part first.
  if (!messages.value.some((m) => m.id === req.messageId) && archivedCount.value && !showArchived.value) {
    showArchived.value = true;
    await load();
    await nextTick();
  }
  // Let the scroller restore its reading position before jumping.
  setTimeout(() => jumpToMessage(req.messageId), 50);
}
watch(() => chats.focusRequest, (req) => void focusOn(req));

// Quotes sent here from elsewhere ("Quote in chat") land in the draft.
watch(
  () => composer.quotes[props.id],
  (q) => {
    if (!q?.length) return;
    const block = composer
      .takeQuotes(props.id)
      .map((t) => t.trim().split("\n").map((l) => `> ${l}`).join("\n"))
      .join("\n\n");
    draft.value = draft.value.trim() ? `${draft.value.trimEnd()}\n\n${block}\n\n` : `${block}\n\n`;
    pinTab();
    void nextTick(() => input.value?.focus());
  },
  { immediate: true },
);

// "Change…" in the Pulses tab opens this chat with a draft.
watch(
  () => composer.drafts[props.id],
  (d) => {
    if (!d) return;
    const text = composer.takeDraft(props.id);
    draft.value = draft.value.trim() ? `${draft.value.trimEnd()}\n\n${text}` : text;
    pinTab();
    void nextTick(() => input.value?.focus());
  },
  { immediate: true },
);

onMounted(async () => {
  await load();
  startPulsePoll();
  // Opened by a search hit / annotation just now: the request came before this panel.
  const req = chats.focusRequest;
  if (req && req.chatId === props.id && Date.now() - req.at < 5_000) void focusOn(req);
  input.value?.focus();
  if (props.initialPrompt && !messages.value.length) {
    draft.value = props.initialPrompt;
    void send();
  } else if (chat.value?.origin?.kind === "item_task" && !messages.value.length) {
    // Guided Task: Pawn opens with its questions.
    draft.value = TASK_PROMPT;
    void send();
  } else if (!messages.value.length && !draft.value.trim() && webQuoteDraft(chat.value?.origin)) {
    // A page side chat (browser companion Ask, reader Ask): start from the passage.
    draft.value = webQuoteDraft(chat.value?.origin);
    pinTab();
  }
});

/** Alt+↑/↓ step between messages, Alt+Home/End jump to the ends. */
function onNavKey(e: KeyboardEvent): void {
  if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
  const go = { ArrowUp: reading.prev, ArrowDown: reading.next, Home: reading.top, End: reading.bottom }[e.key];
  if (!go) return;
  e.preventDefault();
  go();
}

/** "Board from this chat": a board whose chat is this chat; it proposes the pins. */
async function boardFromChat(): Promise<void> {
  const title = await promptText("Board from this chat", chat.value?.title || "", { label: "Board name" });
  if (title === null || !title.trim()) return;
  const b = await boards.create(
    { title: title.trim(), kind: "manual", chat_id: props.id },
    "Propose pins for the meetings, items, threads and decisions this conversation is about. " +
      "Then propose the strings between them.",
  );
  if (b) openBrainmap(b.name);
}
onBeforeUnmount(() => {
  unmounted = true;
  if (answerTimer) clearTimeout(answerTimer);
  abort?.abort();
  if (pollTimer) clearInterval(pollTimer);
  clearInterval(nowTimer);
  stopFollowUp();
  Object.values(imageUrls.value).forEach((u) => URL.revokeObjectURL(u));
});
</script>

<template>
  <div class="column no-wrap full-height" @keydown="onNavKey">
    <div v-if="loading" class="col flex flex-center"><q-spinner size="32px" /></div>
    <div v-else-if="loadError || !chat" class="col flex flex-center column text-muted">
      <q-icon name="error_outline" size="40px" />
      <div class="q-mt-sm">{{ loadError }}</div>
      <q-btn v-if="tabId" flat no-caps label="Close tab" class="q-mt-sm" @click="closeTab(tabId)" />
    </div>

    <template v-else>
      <EntryBanner
        v-if="!board && !issueId"
        kind="chat"
        :ref-id="chat.id"
        :title="chat.title || 'Untitled chat'"
        :default-icon="ICONS.chat"
      />
      <div v-if="issueId" class="row items-center no-wrap q-px-md q-py-sm border-b">
        <div class="section-label q-px-none">System</div>
        <span class="text-caption text-muted q-ml-md ellipsis-1">
          Ask Pawn about this fault. It has the evidence below.
        </span>
      </div>
      <div v-else class="row items-center no-wrap q-px-md q-py-sm border-b">
        <div class="col" style="min-width: 0">
          <div class="text-subtitle1 ellipsis-1 cursor-pointer" @click="rename">
            {{ chat.title || "New chat" }}
            <q-icon v-if="chat.title_auto && messages.length" name="auto_awesome" size="14px" class="text-muted q-ml-xs" />
            <q-tooltip>
              {{ chat.title_auto ? "Named automatically. Click to rename (keeps your title)." : "Rename" }}
            </q-tooltip>
          </div>
          <div class="row items-center q-gutter-x-xs">
            <q-chip
              v-for="t in chat.tags"
              :key="t"
              dense
              size="sm"
              icon="sell"
              :label="t"
              clickable
              class="q-ml-none"
              @click="editTags"
            />
            <q-btn v-if="!chat.tags.length" flat dense no-caps size="sm" icon="sell" label="Add tags" @click="editTags" />
            <q-badge v-if="chat.archived" outline color="grey" label="archived" />
          </div>
        </div>
        <q-btn v-if="!board && !origin?.board" flat dense round icon="dashboard_customize" @click="boardFromChat">
          <q-tooltip>Board from this chat: Pawn proposes the cards it is about</q-tooltip>
        </q-btn>
        <q-btn v-else-if="!board && origin?.board" flat dense round icon="dashboard" @click="openBrainmap(origin.board)">
          <q-tooltip>Open this chat's board</q-tooltip>
        </q-btn>
        <q-btn flat dense round icon="push_pin" :color="chat.pinned ? 'primary' : undefined" @click="togglePin">
          <q-tooltip>{{ chat.pinned ? "Unpin" : "Pin" }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="chat.archived ? 'unarchive' : 'archive'" @click="toggleArchive">
          <q-tooltip>{{ chat.archived ? "Unarchive" : "Archive" }}</q-tooltip>
        </q-btn>
      </div>

      <PulseDock v-if="chat?.pulse_count && chat.conversation_key" :chat-id="id" :conversation-key="chat.conversation_key" />
      <ResourceDock :resources="resources" @jump="jumpToMessage" />

      <div v-if="origin && origin.kind && origin.kind !== 'board' && !issueId" class="origin-bar row items-center no-wrap q-px-md q-py-xs border-b">
        <q-icon
          :name="origin.kind === 'file' ? 'find_in_page' : origin.kind === 'item_task' ? 'task_alt' : 'question_answer'"
          size="16px"
          class="text-muted q-mr-sm"
        />
        <span class="text-caption text-muted q-mr-xs">
          {{ origin.promoted ? "From" : origin.kind === "item_task" ? "Task from" : "Asked about" }}
        </span>
        <span class="col ellipsis-1 text-caption origin-quote cursor-pointer" @click="openOrigin">
          {{ origin.quote ? `“${origin.quote}”` : isBook(origin.ref) ? origin.title || chat?.title || "a book" : origin.ref }}
          <q-tooltip>Open the source</q-tooltip>
        </span>
        <q-btn v-if="!origin.promoted" flat dense no-caps size="sm" icon="upgrade" label="Promote" @click="promote">
          <q-tooltip>Make this a normal chat (keeps the link to its source)</q-tooltip>
        </q-btn>
      </div>

      <div class="col relative-position chat-body">
        <div ref="scroller" class="absolute-full scroll q-px-md q-py-md chat-scroller" tabindex="-1">
        <div class="thread">
          <AnnotationLayer
            v-if="annotatedIds.length"
            kind="message"
            mode="inline"
            :refs="annotatedIds"
            :root-for="messageRoot"
            :chat-id="id"
          />
          <div v-if="archivedCount" class="archived-bar row items-center no-wrap q-mb-md">
            <q-icon name="inventory_2" size="16px" class="q-mr-sm" />
            <span class="col text-caption">
              {{ archivedCount }} archived message{{ archivedCount === 1 ? "" : "s" }}
              <template v-if="chat.archived_until"> up to {{ relativeTime(chat.archived_until) }}</template>
              {{ showArchived ? "shown below" : "hidden (search still finds them)" }}
            </span>
            <q-btn flat dense no-caps size="sm" :label="showArchived ? 'Hide' : 'Show'" @click="setShowArchived(!showArchived)" />
            <q-btn flat dense no-caps size="sm" label="Unarchive" @click="runArchiveCommand('/unarchive')" />
          </div>
          <FaultCard v-if="issueId" :issue-id="issueId" />
          <div v-else-if="!messages.length && !archivedCount" class="text-center text-muted q-mt-xl">
            <q-icon name="forum" size="40px" />
            <div class="q-mt-sm">Ask Pawn anything. Drag files from the right sidebar to add them as context.</div>
          </div>

          <template v-for="m in messages" :key="m.key">
          <div v-if="dayBreaks[m.key]" class="day-divider q-mb-md">
            <span>{{ dayBreaks[m.key] }}</span>
          </div>
          <div v-if="m.key === reading.newFrom.value && m !== messages[0]" class="new-divider q-mb-md">
            <span>New</span>
          </div>
          <div
            v-show="!folds.hidden.has(m.key)"
            v-target="messageTarget(m)"
            class="msg q-mb-md"
            :class="[`msg-${m.role}`, { flash: m.id && m.id === flashId, 'msg-archived': m.archived }]"
            :data-mid="m.id ?? undefined"
            :data-mkey="m.key"
          >
            <div v-if="m.created_at" class="msg-time" :class="{ 'text-right': m.role === 'user' }">
              {{ stampOf(m) }}
              <q-tooltip :delay="500">{{ fullTime(m.created_at) }}</q-tooltip>
              <template v-if="m.role === 'assistant' && m.model">
                · <span class="msg-model">{{ modelLabel(m.model) }}<q-tooltip :delay="500">Answered by {{ m.model }}</q-tooltip></span>
              </template>
            </div>
            <div v-if="m.role === 'user'" class="bubble-user">
              <div class="user-text" data-pawn-anchor-root>{{ m.content }}</div>
              <div v-if="m.context.images?.length" class="user-images q-mt-xs">
                <template v-for="(im, i) in m.context.images" :key="i">
                  <img v-if="localThumbs[m.key]?.[i]" :src="localThumbs[m.key][i]" :alt="im.filename" class="user-img" />
                  <img v-else-if="imageUrls[im.path ?? '']" :src="imageUrls[im.path ?? '']" :alt="im.filename" class="user-img" />
                  <q-chip v-else dense size="sm" icon="image" :label="im.filename" />
                </template>
              </div>
              <div v-if="m.context.notes?.length" class="q-mt-xs">
                <q-chip
                  v-for="p in m.context.notes"
                  :key="p"
                  dense
                  size="sm"
                  icon="attach_file"
                  :label="baseName(p)"
                  clickable
                  @click="openWritten(p)"
                />
              </div>
            </div>

            <div v-else class="bubble-assistant">
              <div v-if="m.pending && !m.content" class="progress text-muted">
                <div v-for="(p, i) in m.progress" :key="i" class="text-caption">
                  <q-icon name="chevron_right" size="14px" /> {{ p }}
                </div>
                <q-spinner-dots size="22px" class="q-mt-xs" />
              </div>
              <details v-else-if="m.progress?.length" class="text-caption text-muted q-mb-xs">
                <summary>{{ m.progress.length }} steps</summary>
                <div v-for="(p, i) in m.progress" :key="i">· {{ p }}</div>
              </details>

              <MarkdownView
                v-if="m.content && !postedPulse(m)"
                :source="m.content"
                :chat-id="id"
                :link-paths="true"
                :known-keys="resourceKeys"
              />
              <q-banner v-if="m.error" dense rounded class="pawn-banner danger q-mt-xs">
                <template #avatar><q-icon name="error_outline" /></template>
                {{ m.error }}
              </q-banner>
              <div v-if="m.note" class="text-caption text-muted q-mt-xs">{{ m.note }}</div>

              <div v-if="m.context.night" class="text-caption text-muted q-mt-xs">
                <q-icon name="bedtime" size="14px" /> Night shift
              </div>
              <div v-if="m.context.pulse_react" class="text-caption text-muted q-mt-xs">
                <q-icon name="monitor_heart" size="14px" /> Pawn read
                {{ (m.context.pulse_react as { name?: string }).name || "a pulse" }} on its own
              </div>
              <div v-if="m.context.pulse_digest" class="text-caption text-muted q-mt-xs">
                <q-icon name="monitor_heart" size="14px" /> Digest
              </div>
              <div
                v-if="Array.isArray(m.context.board_proposals) && m.context.board_proposals.length"
                class="q-mt-sm text-caption text-muted"
              >
                <q-icon name="auto_awesome" size="14px" />
                {{ m.context.board_proposals.length }} ghost{{ m.context.board_proposals.length > 1 ? "s" : "" }}
                on the board: accept or burn them there.
              </div>
              <PulseCard
                v-if="postedPulse(m)"
                :event="postedPulse(m)!"
                :chat-id="id"
                :folded="folds.counts[m.key] ?? 0"
                @unfold="unfold(m.key)"
              />
              <PulseCard v-for="e in turnPulses(m)" :key="e.id" :event="e" :chat-id="id" />
              <SkillProposalCard v-for="p in turnSkills(m)" :key="p.slug + p.sha256" :proposal="p" />
              <WorkflowActionCard v-for="a in turnWorkflows(m)" :key="a.id" :action="a" @approved="awaitFollowUp" />
              <LearnedChip v-for="f in turnLearned(m)" :key="f.id" :fact="f" />
              <div v-if="m.context.written_files?.length" class="q-mt-sm row items-center q-gutter-xs">
                <span class="text-caption text-muted">Wrote</span>
                <q-chip
                  v-for="p in m.context.written_files"
                  :key="p"
                  dense
                  size="sm"
                  icon="description"
                  clickable
                  class="written-chip"
                  @click="openWritten(p)"
                >
                  {{ baseName(p) }}
                  <span v-if="files.isUnseen(p)" class="unseen-dot q-ml-xs" />
                  <q-tooltip>{{ p }}</q-tooltip>
                </q-chip>
              </div>

              <div
                v-if="(m.content || m.id) && !m.pending && !postedPulse(m)"
                class="msg-actions"
                :class="{ 'msg-actions--flagged': m.flag }"
              >
                <FlagButton v-if="m.id" :message-id="m.id" :flag="m.flag ?? null" @change="(f) => (m.flag = f)" />
                <q-btn v-if="m.content" flat dense round size="xs" icon="content_copy" aria-label="Copy" @click="copy(m.content)">
                  <q-tooltip>Copy Markdown</q-tooltip>
                </q-btn>
                <span class="text-caption text-muted q-ml-xs">Right-click or select text for more</span>
              </div>
            </div>
            <div v-if="m.id && sideByMessage.get(m.id)?.length" class="side-badges" :class="{ 'justify-end': m.role === 'user' }">
              <q-chip
                v-for="c in sideByMessage.get(m.id)"
                :key="c.id"
                dense
                size="sm"
                icon="question_answer"
                clickable
                class="side-chip"
                @click="openSide(c, $event)"
              >
                <span class="ellipsis-1" style="max-width: 220px">{{ sideTitle(c) }}</span>
                <q-tooltip>Side chat · click to open</q-tooltip>
              </q-chip>
            </div>
          </div>
          </template>
        </div>
        </div>
        <ChatScrollRail :reading="reading" />
      </div>

      <ChatComposer
        ref="input"
        v-model="draft"
        :streaming="streaming"
        :notes="contextNotes"
        @send="send"
        @stop="stop"
        @note="(p) => composer.addNote(id, p)"
        @remove-note="(p) => composer.removeNote(id, p)"
      />
    </template>
  </div>
</template>

<style scoped>
.thread {
  position: relative;
  max-width: 820px;
  margin: 0 auto;
}
.bubble-user {
  margin-left: auto;
  max-width: 85%;
  width: fit-content;
  background: var(--pawn-bubble-user);
  border-radius: 12px;
  padding: 8px 12px;
}
.user-text {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.msg-model {
  font-family: var(--pawn-mono, monospace);
}
.bubble-assistant {
  position: relative;
  padding: 2px 0;
}
.msg-actions {
  opacity: 0;
  transition: opacity 0.15s;
}
.msg:hover .msg-actions,
.msg-actions:focus-within,
.msg-actions--flagged {
  opacity: 1;
}
details summary {
  cursor: pointer;
  user-select: none;
}
.progress {
  user-select: none;
}
.side-badges {
  display: flex;
  flex-wrap: wrap;
  gap: 2px;
  margin-top: 2px;
}
.side-chip {
  background: var(--pawn-chip);
}
.origin-bar {
  background: var(--pawn-tabbar);
}
.origin-quote:hover {
  text-decoration: underline;
}
.user-images {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  justify-content: flex-end;
}
.user-img {
  max-width: 220px;
  max-height: 160px;
  object-fit: cover;
  border: 1px solid color-mix(in srgb, var(--pawn-neon, #5ce1ff) 40%, transparent);
}
.chat-body {
  min-height: 0;
}
.chat-scroller {
  /* Room for the scroll rail beside the native scrollbar. */
  padding-right: 48px;
  outline: none;
}
.new-divider {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--pawn-unseen);
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}
.new-divider::before,
.new-divider::after {
  content: "";
  flex: 1;
  height: 1px;
  background: var(--pawn-unseen);
  opacity: 0.6;
}
.day-divider {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--pawn-muted, #888);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
}
.day-divider::before,
.day-divider::after {
  content: "";
  flex: 1;
  height: 1px;
  background: currentColor;
  opacity: 0.35;
}
.msg-time {
  font-size: 11px;
  line-height: 1.2;
  margin-bottom: 2px;
  color: var(--pawn-muted, #888);
  opacity: 0.8;
  font-variant-numeric: tabular-nums;
}
.archived-bar {
  color: var(--pawn-muted, #888);
  border: 1px dashed currentColor;
  border-radius: 8px;
  padding: 2px 4px 2px 10px;
}
.msg-archived {
  opacity: 0.6;
}
.msg {
  border-radius: 8px;
  transition: box-shadow 0.3s, background 0.3s;
}
.msg.flash {
  background: var(--pawn-drop);
  box-shadow: 0 0 0 4px var(--pawn-drop);
}

/* Theme-aware: a fixed pale chip turned unreadable on the dark theme. */
.written-chip {
  background: var(--pawn-active);
  color: inherit;
}
.written-chip :deep(.q-chip__icon) {
  color: var(--pawn-unseen);
}
</style>
