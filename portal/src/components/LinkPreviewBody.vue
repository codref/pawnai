<script setup lang="ts">
// The body of a link preview, shared by the popup (LinkPreviewDialog) and the
// pinned web tab (WebPanel). Reader first (docs/LIBRARY.md#reader): every page
// is read by Pawn's server browser and shown as a clean article (ReaderView),
// framable or not. "Page" shows the original: a sandboxed iframe when the site
// allows framing, else a card. Links in the reader open in the same place
// (emit `navigate`). The toolbar has Save / Ask / Listen (ReaderActions); Ask
// docks the page's side chat on the right, and selecting text in the reader
// offers "Ask about this" / "Save with highlight".
import { computed, ref, watch } from "vue";
import { api, type Chat, type LibraryItem, type LinkPreview, type LinkRead } from "@/api";
import { errorText } from "@/lib/errors";
import { hostOf, takeCarried, type PreviewCarry } from "@/lib/linkPreview";
import { isOnion } from "@/lib/onion";
import { initialMode, readerPrefs, stepSize, type ReaderMode } from "@/lib/reader";
import { pageChat } from "@/lib/pageChat";
import ReaderView from "./ReaderView.vue";
import ReaderActions from "./ReaderActions.vue";
import SourceCard from "./SourceCard.vue";
import ChatPanel from "@/panels/ChatPanel.vue";

const props = defineProps<{ url: string }>();
const emit = defineEmits<{
  (e: "info", info: LinkPreview | null): void;
  (e: "read", read: LinkRead | null): void;
  (e: "navigate", url: string): void;
  (e: "open-in-browser"): void;
}>();

const info = ref<LinkPreview | null>(null);
const failed = ref("");
const loading = ref(false);
const slowHint = ref(false);
const reader = ref<LinkRead | null>(null);
const reading = ref(false);
const readError = ref("");
const mode = ref<ReaderMode>("reader");
const item = ref<LibraryItem | null>(null);
const chat = ref<Chat | null>(null);
const chatOpen = ref(false);
const chatQuote = ref("");
const width = ref(0);
const bubble = ref<{ x: number; y: number; text: string } | null>(null);
const actions = ref<InstanceType<typeof ReaderActions> | null>(null);
const narrow = computed(() => width.value > 0 && width.value < 720);
const pageUrl = computed(() => reader.value?.canonical || reader.value?.url || info.value?.url || props.url);
/** Where browser companion notes on this page may be filed (canonical URL first). */
const webRefs = computed(() =>
  [reader.value?.canonical, reader.value?.url, props.url].filter((u): u is string => Boolean(u && /^https?:/i.test(u))),
);
let hintTimer: ReturnType<typeof setTimeout> | undefined;
let ticket = 0;

watch(
  () => props.url,
  (url) => {
    clearTimeout(hintTimer);
    info.value = null;
    failed.value = "";
    slowHint.value = false;
    reader.value = null;
    readError.value = "";
    mode.value = "reader";
    chat.value = null;
    chatOpen.value = false;
    bubble.value = null;
    emit("info", null);
    emit("read", null);
    if (!url) return;
    const carried = takeCarried(url);
    if (carried) {
      mode.value = carried.mode;
      chat.value = carried.chat;
      chatQuote.value = carried.quote;
      chatOpen.value = Boolean(carried.chat);
    }
    const mine = ++ticket;
    void loadInfo(url, mine);
    void read(url, mine);
  },
  { immediate: true },
);

async function loadInfo(url: string, mine: number): Promise<void> {
  loading.value = true;
  try {
    const got = await api().linkPreview(url, window.location.origin);
    if (mine !== ticket) return;
    info.value = got;
    emit("info", got);
    if (readError.value) mode.value = initialMode(true, got.framable);
  } catch (e) {
    if (mine === ticket) failed.value = errorText(e);
  } finally {
    if (mine === ticket) loading.value = false;
  }
}

async function read(url: string, mine: number): Promise<void> {
  reading.value = true;
  readError.value = "";
  try {
    const got = await api().linkRead(url);
    if (mine !== ticket) return;
    reader.value = got;
    emit("read", got);
  } catch (e) {
    if (mine !== ticket) return;
    readError.value = errorText(e);
    // Nothing to read: the original page is better, when it can be framed.
    mode.value = initialMode(true, info.value?.framable);
  } finally {
    if (mine === ticket) reading.value = false;
  }
}

function retry(): void {
  void read(props.url, ticket);
}

function setMode(m: ReaderMode): void {
  mode.value = m;
  if (m === "page" && info.value?.framable) {
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => (slowHint.value = true), 4000);
  }
}

function onFrameLoad(): void {
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => (slowHint.value = true), 1500);
}

async function ask(quote = ""): Promise<void> {
  bubble.value = null;
  if (chatOpen.value && !quote) {
    chatOpen.value = false;
    return;
  }
  const got = await pageChat({
    url: pageUrl.value,
    title: reader.value?.title || info.value?.title,
    libraryId: item.value?.id,
    quote,
  });
  if (!got) return;
  chat.value = got;
  chatQuote.value = quote;
  chatOpen.value = true;
}

function onSelect(): void {
  const sel = window.getSelection();
  const text = sel?.toString().trim() ?? "";
  if (!sel || !text || sel.rangeCount === 0 || text.length < 3) {
    bubble.value = null;
    return;
  }
  const rect = sel.getRangeAt(0).getBoundingClientRect();
  const host = bodyEl.value?.getBoundingClientRect();
  if (!host) return;
  bubble.value = { x: rect.left - host.left + rect.width / 2, y: rect.top - host.top - 6, text: text.slice(0, 4000) };
}

function saveHighlight(): void {
  const text = bubble.value?.text;
  bubble.value = null;
  if (text) void actions.value?.saveSelection(text);
}

const bodyEl = ref<HTMLElement | null>(null);
let observer: ResizeObserver | undefined;
watch(bodyEl, (el) => {
  observer?.disconnect();
  if (!el || typeof ResizeObserver === "undefined") return;
  observer = new ResizeObserver(([e]) => (width.value = e.contentRect.width));
  observer.observe(el);
});

/** What a docked window takes along to its tab. */
function carry(): PreviewCarry {
  return { mode: mode.value, chat: chatOpen.value ? chat.value : null, quote: chatQuote.value };
}

defineExpose({ setMode, retry, ask, carry });
</script>

<template>
  <div class="lp-body">
    <div class="lp-tools">
      <div class="lp-seg" role="tablist" aria-label="View">
        <button
          type="button"
          class="lp-seg__btn seg-btn"
          :class="{ 'lp-seg__btn--on': mode === 'reader' }"
          role="tab"
          :aria-selected="mode === 'reader'"
          @click="setMode('reader')"
        >
          <q-icon name="chrome_reader_mode" size="14px" /> Reader
        </button>
        <button
          type="button"
          class="lp-seg__btn seg-btn"
          :class="{ 'lp-seg__btn--on': mode === 'page' }"
          role="tab"
          :aria-selected="mode === 'page'"
          @click="setMode('page')"
        >
          <q-icon name="web" size="14px" /> Page
        </button>
      </div>
      <template v-if="mode === 'reader'">
        <q-btn flat dense round size="sm" icon="text_decrease" @click="readerPrefs = stepSize(readerPrefs, -1)">
          <q-tooltip>Smaller text</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="text_increase" @click="readerPrefs = stepSize(readerPrefs, 1)">
          <q-tooltip>Larger text</q-tooltip>
        </q-btn>
        <q-btn
          flat
          dense
          round
          size="sm"
          :icon="readerPrefs.serif ? 'format_size' : 'font_download'"
          @click="readerPrefs = { ...readerPrefs, serif: !readerPrefs.serif }"
        >
          <q-tooltip>{{ readerPrefs.serif ? "Sans text" : "Serif text" }}</q-tooltip>
        </q-btn>
      </template>
      <div class="col" />
      <ReaderActions
        ref="actions"
        :url="pageUrl"
        :read="reader"
        :chat-open="chatOpen"
        :narrow="narrow"
        @update:item="(i) => (item = i)"
        @ask="ask()"
      />
    </div>
    <SourceCard :url="url" />
    <div ref="bodyEl" class="lp-split">
      <div class="lp-pane">
        <ReaderView
          v-if="mode === 'reader'"
          class="lp-main"
          :url="reader?.url || info?.url || url"
          :title="reader?.title || info?.title"
          :markdown="reader?.markdown || reader?.text"
          :byline="reader?.byline"
          :published="reader?.published"
          :site="reader?.site || info?.site_name"
          :reading-minutes="reader?.reading_minutes"
          :via="reader?.via"
          :challenge="reader?.challenge"
          :truncated="reader?.truncated && !reader?.markdown"
          :links="reader?.links"
          :web-refs="webRefs"
          :loading="reading"
          :loading-text="isOnion(url) ? 'Opening over Tor. This can take a minute…' : undefined"
          :error="readError"
          @navigate="(u) => emit('navigate', u)"
          @retry="retry"
          @page="setMode('page')"
          @mouseup="onSelect"
          @keyup="onSelect"
        >
          <template #badges>
            <div v-if="item" class="lp-stamp">
              <span class="lp-stamp__mark">ARCHIVED // LIBRARY</span>
              <span v-for="t in item.tags" :key="t" class="tag-chip lp-stamp__tag">{{ t }}</span>
              <span v-if="item.enrich_status === 'running' || item.enrich_status === 'pending'" class="lp-stamp__busy">tagging…</span>
            </div>
            <p v-if="item?.summary" class="lp-summary">{{ item.summary }}</p>
          </template>
        </ReaderView>

        <div v-else-if="loading" class="lp-main lp-center">
          <q-spinner size="32px" color="primary" />
        </div>

        <div v-else-if="info?.framable" class="lp-main lp-framewrap">
          <iframe
            :key="info.url"
            :src="info.frame_url || info.url"
            class="lp-frame"
            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox"
            referrerpolicy="no-referrer"
            @load="onFrameLoad"
          />
          <div v-if="slowHint" class="lp-hint">
            Page looks blank?
            <a href="#" @click.prevent="setMode('reader')">Read it with Pawn</a>
            ·
            <a href="#" @click.prevent="emit('open-in-browser')">Open in browser</a>
          </div>
        </div>

        <div v-else class="lp-main lp-center">
          <q-card flat bordered class="lp-card">
            <q-img v-if="info?.image" :src="info.image" :ratio="1.91" referrerpolicy="no-referrer" />
            <q-card-section>
              <div class="text-overline text-muted">{{ info?.site_name || hostOf(url) }}</div>
              <div class="text-h6">{{ info?.title || hostOf(url) }}</div>
              <div v-if="info?.description" class="q-mt-sm">{{ info.description }}</div>
              <div class="q-mt-md text-caption text-muted">
                <q-icon name="info" size="14px" />
                {{ failed || info?.error || (info?.onion ? "An onion site: your own browser cannot open it, Pawn's Tor browser can." : "") || (info?.reason ? `Can't show it here: ${info.reason}.` : "Can't show it here.") }}
              </div>
            </q-card-section>
            <q-card-actions align="right">
              <q-btn flat no-caps icon="chrome_reader_mode" label="Reader" @click="setMode('reader')" />
              <q-btn unelevated color="primary" no-caps icon="open_in_new" :label="info?.onion ? 'Open in the Tor browser' : 'Open in browser'" @click="emit('open-in-browser')" />
            </q-card-actions>
          </q-card>
        </div>
      </div>
      <aside v-if="chatOpen && chat" class="lp-chat" :class="{ 'lp-chat--over': narrow }">
        <div class="lp-chat__head">
          <span class="section-label">Ask about this page</span>
          <span v-if="chatQuote" class="lp-chat__quote ellipsis">“{{ chatQuote }}”</span>
          <div class="col" />
          <q-btn flat dense round size="sm" icon="close" @click="chatOpen = false" />
        </div>
        <ChatPanel :id="chat.id" class="lp-chat__body" />
      </aside>
      <div v-if="bubble && mode === 'reader'" class="lp-bubble" :style="{ left: `${bubble.x}px`, top: `${bubble.y}px` }" @mousedown.prevent>
        <button type="button" @click="ask(bubble.text)"><q-icon name="forum" size="14px" /> Ask about this</button>
        <button type="button" @click="saveHighlight"><q-icon name="bookmark_add" size="14px" /> Save with highlight</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.lp-body {
  position: relative;
  height: 100%;
  min-height: 0;
  display: flex;
  flex-direction: column;
  background: var(--pawn-bg);
}
.lp-tools {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 4px 8px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  min-height: 34px;
  flex-wrap: wrap;
}
.lp-seg {
  display: inline-flex;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  overflow: hidden;
  margin-right: 6px;
}
.lp-seg__btn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 10px;
  border: 0;
  background: transparent;
  color: var(--pawn-muted);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  cursor: pointer;
}
.lp-seg__btn + .lp-seg__btn {
  border-left: 1px solid var(--pawn-border);
}
.lp-seg__btn--on {
  color: var(--pawn-neon, var(--q-primary));
  background: var(--pawn-active);
}
.lp-split {
  position: relative;
  flex: 1;
  min-height: 0;
  display: flex;
}
.lp-pane {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.lp-main {
  flex: 1;
  min-height: 0;
}
.lp-chat {
  width: min(420px, 45%);
  flex: none;
  display: flex;
  flex-direction: column;
  border-left: 1px solid var(--pawn-border);
  background: var(--pawn-bg);
}
.lp-chat--over {
  position: absolute;
  inset: 0 0 0 auto;
  width: min(100%, 420px);
  z-index: 3;
  box-shadow: var(--pawn-shadow);
}
.lp-chat__head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 8px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  font-size: 11px;
}
.lp-chat__quote {
  min-width: 0;
  color: var(--pawn-muted);
}
.lp-chat__body {
  flex: 1;
  min-height: 0;
}
.lp-bubble {
  position: absolute;
  z-index: 4;
  transform: translate(-50%, -100%);
  display: flex;
  gap: 2px;
  padding: 2px;
  border: 1px solid var(--pawn-neon, var(--q-primary));
  background: var(--pawn-tabbar);
  box-shadow: var(--pawn-shadow);
}
.lp-bubble button {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  border: 0;
  background: transparent;
  color: inherit;
  font-size: 12px;
  padding: 3px 8px;
  cursor: pointer;
  white-space: nowrap;
}
.lp-bubble button:hover {
  background: var(--pawn-active);
}
.lp-stamp {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin: 8px 0 2px;
}
.lp-stamp__mark {
  font-family: var(--pawn-mono);
  font-size: 10px;
  letter-spacing: 0.16em;
  padding: 1px 6px;
  border: 1px solid var(--pawn-hot, var(--q-positive));
  color: var(--pawn-hot, var(--q-positive));
  transform: rotate(-1.5deg);
}
.lp-stamp__tag {
  font-size: 11px;
}
.lp-stamp__busy {
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-muted);
}
.lp-summary {
  margin: 8px 0 0;
  font-size: 0.92em;
  color: var(--pawn-muted);
  line-height: 1.5;
}
.lp-framewrap {
  position: relative;
}
.lp-frame {
  width: 100%;
  height: 100%;
  border: 0;
  background: #fff;
}
.lp-center {
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  overflow: auto;
}
.lp-card {
  width: min(520px, 100%);
}
.lp-hint {
  position: absolute;
  right: 12px;
  bottom: 12px;
  padding: 4px 10px;
  border-radius: 12px;
  font-size: 12px;
  background: var(--pawn-tabbar);
  border: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
}
.text-muted {
  color: var(--pawn-muted);
}
body.pawn-skin-cyberpunk .lp-seg {
  border-radius: 2px;
}
body.pawn-skin-cyberpunk.body--dark .lp-seg__btn--on {
  text-shadow: 0 0 8px color-mix(in srgb, var(--pawn-neon) 60%, transparent);
  box-shadow: inset 0 -2px 0 var(--pawn-neon);
}
</style>
