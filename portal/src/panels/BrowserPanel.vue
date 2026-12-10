<script setup lang="ts">
// The server browser, live: frames from its headless Chromium, your mouse and
// keys sent back. Use it to log the server profile into sites (Teams, M365)
// and to clear needs_human Items. Server side: docs/BROWSE.md "Logging in".
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, MOCK_ENABLED, type BrowserStatus } from "@/api";
import { useAuthStore } from "@/stores/auth";
import { useTabsStore } from "@/stores/tabs";
import { browserRoute } from "@/router";
import {
  endedText,
  liveSocketUrl,
  modifiersOf,
  mouseButton,
  normalizeAddress,
  tabLabel,
  toPageCoords,
  type FrameMeta,
  type LiveMessage,
  type LiveTab,
} from "@/lib/browserLive";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();
const auth = useAuthStore();

type State = "idle" | "connecting" | "starting" | "live" | "reconnecting" | "ended";

const status = ref<BrowserStatus | null>(null);
const state = ref<State>("idle");
const message = ref("");
const pages = ref<LiveTab[]>([]);
const activeTab = ref<string | null>(null);
const address = ref("");
const editingAddress = ref(false);
const canvas = ref<HTMLCanvasElement | null>(null);
const keys = ref<HTMLTextAreaElement | null>(null);
const focused = ref(false);
const meta = ref<FrameMeta>({ deviceWidth: 1366, deviceHeight: 900 });
const hasFrame = ref(false);
const stage = ref<HTMLElement | null>(null);
const stageSize = ref({ w: 0, h: 0 });
let resizer: ResizeObserver | null = null;

// The frame, scaled to fit the stage without distortion (clicks map through
// getBoundingClientRect, so the canvas box must be exactly the image).
const canvasStyle = computed(() => {
  const { w, h } = stageSize.value;
  const dw = meta.value.deviceWidth || 1;
  const dh = meta.value.deviceHeight || 1;
  if (!w || !h) return {};
  const scale = Math.min(w / dw, h / dh);
  return { width: `${Math.floor(dw * scale)}px`, height: `${Math.floor(dh * scale)}px` };
});

let ws: WebSocket | null = null;
let handledSeq = browserRoute.seq;
let pendingFrame: string | null = null;
let decoding = false;
let moveQueued: PointerEvent | null = null;
let pingTimer: ReturnType<typeof setInterval> | null = null;

const live = computed(() => state.value === "live");
const current = computed(() => pages.value.find((t) => t.id === activeTab.value) ?? null);
const stateLabel = computed(
  () =>
    ({
      idle: "Not connected",
      connecting: "Connecting…",
      starting: "Starting the browser…",
      live: "Live",
      reconnecting: "Reconnecting…",
      ended: "Ended",
    })[state.value],
);

watch(
  () => [state.value, current.value?.title] as const,
  () => {
    const title = current.value ? `Browser · ${tabLabel(current.value)}` : "Browser";
    tabs.setStatus(props.tabId, { title, busy: state.value === "starting" || state.value === "reconnecting" });
  },
  { immediate: true },
);
watch(current, (t) => {
  if (!editingAddress.value) address.value = t?.url === "about:blank" ? "" : (t?.url ?? "");
});

// ── Socket ───────────────────────────────────────────────────────────────

function send(msg: Record<string, unknown>): void {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

async function loadStatus(): Promise<void> {
  try {
    status.value = await api().browserStatus();
  } catch (e) {
    status.value = null;
    message.value = e instanceof Error ? e.message : String(e);
  }
}

async function connect(startUrl = ""): Promise<void> {
  disconnect();
  await loadStatus();
  if (!status.value?.available || MOCK_ENABLED) {
    state.value = "ended";
    message.value = status.value?.reason || message.value || "The server browser is not available.";
    return;
  }
  state.value = "connecting";
  message.value = "";
  hasFrame.value = false;
  const sock = new WebSocket(liveSocketUrl(window.location, startUrl));
  ws = sock;
  sock.onopen = () => sock.send(JSON.stringify({ type: "auth", token: auth.token }));
  sock.onmessage = (ev) => {
    if (ws !== sock) return;
    let msg: LiveMessage;
    try {
      msg = JSON.parse(String(ev.data)) as LiveMessage;
    } catch {
      return;
    }
    onMessage(msg);
  };
  sock.onclose = (ev) => {
    if (ws !== sock) return;
    ws = null;
    if (ev.code === 4401) {
      auth.rejected();
      message.value = "The server refused the token.";
    } else if (state.value !== "ended") {
      message.value = message.value || "The connection dropped.";
    }
    state.value = "ended";
  };
  if (pingTimer) clearInterval(pingTimer);
  pingTimer = setInterval(() => send({ type: "ping" }), 25_000);
}

function disconnect(): void {
  if (pingTimer) {
    clearInterval(pingTimer);
    pingTimer = null;
  }
  const sock = ws;
  ws = null;
  if (sock) {
    try {
      if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ type: "bye" }));
      sock.close(1000);
    } catch {
      /* already closed */
    }
  }
}

function onMessage(msg: LiveMessage): void {
  switch (msg.type) {
    case "frame":
      meta.value = msg.meta ?? meta.value;
      pendingFrame = msg.data;
      void drawLatest();
      break;
    case "tabs":
      pages.value = msg.tabs;
      activeTab.value = msg.active;
      break;
    case "status":
      state.value = msg.state;
      break;
    case "error":
      message.value = msg.message;
      setTimeout(() => {
        if (message.value === msg.message && live.value) message.value = "";
      }, 4000);
      break;
    case "ended":
      state.value = "ended";
      message.value = endedText(msg.reason, msg.message);
      break;
  }
}

async function drawLatest(): Promise<void> {
  if (decoding || !pendingFrame) return;
  decoding = true;
  const data = pendingFrame;
  pendingFrame = null;
  try {
    const img = new Image();
    img.src = `data:image/jpeg;base64,${data}`;
    await img.decode();
    const c = canvas.value;
    if (c) {
      if (c.width !== img.naturalWidth || c.height !== img.naturalHeight) {
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
      }
      c.getContext("2d")?.drawImage(img, 0, 0);
      hasFrame.value = true;
    }
  } catch {
    /* a bad frame: wait for the next */
  } finally {
    decoding = false;
    if (pendingFrame) void drawLatest();
  }
}

// ── Input ────────────────────────────────────────────────────────────────

function point(ev: { clientX: number; clientY: number }): { x: number; y: number } {
  const rect = canvas.value?.getBoundingClientRect() ?? { left: 0, top: 0, width: 1, height: 1 };
  return toPageCoords(ev.clientX, ev.clientY, rect, meta.value);
}

function focusKeys(): void {
  keys.value?.focus({ preventScroll: true });
}

function onPointer(kind: "down" | "up" | "move", ev: PointerEvent): void {
  if (!live.value) return;
  if (kind === "move") {
    if (!moveQueued) requestAnimationFrame(flushMove);
    moveQueued = ev;
    return;
  }
  ev.preventDefault();
  if (kind === "down") {
    focusKeys();
    (ev.target as Element).setPointerCapture?.(ev.pointerId);
  }
  send({
    type: "mouse",
    event: kind,
    ...point(ev),
    button: mouseButton(ev.button),
    buttons: ev.buttons,
    clickCount: ev.detail || 1,
    modifiers: modifiersOf(ev),
  });
}

function flushMove(): void {
  const ev = moveQueued;
  moveQueued = null;
  if (!ev || !live.value) return;
  send({ type: "mouse", event: "move", ...point(ev), buttons: ev.buttons, modifiers: modifiersOf(ev) });
}

function onWheel(ev: WheelEvent): void {
  if (!live.value) return;
  ev.preventDefault();
  const scale = ev.deltaMode === 1 ? 40 : ev.deltaMode === 2 ? 800 : 1;
  send({ type: "wheel", ...point(ev), dx: ev.deltaX * scale, dy: ev.deltaY * scale, modifiers: modifiersOf(ev) });
}

// Soft keyboards report "Unidentified"/"Process": their text arrives as input events.
function composing(ev: KeyboardEvent): boolean {
  return ev.isComposing || ev.key === "Unidentified" || ev.key === "Process";
}

function onKey(kind: "down" | "up", ev: KeyboardEvent): void {
  if (!live.value || composing(ev)) return;
  // Leave paste to the paste event (it carries the text from your clipboard).
  if (kind === "down" && (ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "v") return;
  ev.preventDefault();
  send({
    type: "key",
    event: kind,
    key: ev.key,
    code: ev.code,
    keyCode: ev.keyCode,
    modifiers: modifiersOf(ev),
  });
}

function onTextInput(ev: Event): void {
  const el = ev.target as HTMLTextAreaElement;
  if (live.value && el.value) send({ type: "text", text: el.value });
  el.value = "";
}

function onPaste(ev: ClipboardEvent): void {
  if (!live.value) return;
  ev.preventDefault();
  const text = ev.clipboardData?.getData("text/plain") ?? "";
  if (text) send({ type: "text", text });
}

// ── Toolbar ──────────────────────────────────────────────────────────────

function go(): void {
  const url = normalizeAddress(address.value);
  editingAddress.value = false;
  if (!url) return;
  if (live.value) send({ type: "navigate", url });
  else void connect(url);
  focusKeys();
}

function newTab(): void {
  send({ type: "new_tab" });
  void nextTick(() => {
    address.value = "";
    editingAddress.value = true;
    (document.querySelector(`[data-browser-url="${props.tabId}"] input`) as HTMLInputElement | null)?.focus();
  });
}

watch(
  () => browserRoute.seq,
  (seq) => {
    if (seq === handledSeq) return;
    handledSeq = seq;
    const url = browserRoute.url;
    if (!url) return;
    if (live.value) send({ type: "new_tab", url });
    else void connect(url);
  },
);

onMounted(() => {
  if (stage.value && typeof ResizeObserver !== "undefined") {
    resizer = new ResizeObserver(([entry]) => {
      stageSize.value = { w: entry.contentRect.width, h: entry.contentRect.height };
    });
    resizer.observe(stage.value);
  }
  const start = browserRoute.url && browserRoute.seq > 0 ? browserRoute.url : "";
  handledSeq = browserRoute.seq;
  browserRoute.url = "";
  void connect(start);
});

onBeforeUnmount(() => {
  resizer?.disconnect();
  disconnect();
});
</script>

<template>
  <div class="browserp column no-wrap">
    <header class="browserp__bar row items-center no-wrap q-px-sm q-gutter-x-xs">
      <q-btn flat dense round size="sm" icon="arrow_back" aria-label="Back" :disable="!live" @click="send({ type: 'back' })" />
      <q-btn flat dense round size="sm" icon="arrow_forward" aria-label="Forward" :disable="!live" @click="send({ type: 'forward' })" />
      <q-btn flat dense round size="sm" icon="refresh" aria-label="Reload" :disable="!live" @click="send({ type: 'reload' })" />
      <q-input
        v-model="address"
        :data-browser-url="tabId"
        dense
        outlined
        class="col browserp__url"
        placeholder="Address (e.g. teams.microsoft.com)"
        @focus="editingAddress = true"
        @blur="editingAddress = false"
        @keydown.enter.prevent="go"
        @keydown.escape="(address = current?.url ?? ''), (editingAddress = false)"
      >
        <template #prepend><q-icon name="lock" size="14px" class="text-muted" /></template>
      </q-input>
      <q-btn flat dense round size="sm" icon="add" aria-label="New tab" :disable="!live" @click="newTab">
        <q-tooltip>New tab</q-tooltip>
      </q-btn>
      <span class="browserp__state text-caption" :class="`is-${state}`">{{ stateLabel }}</span>
      <q-btn
        v-if="live || state === 'starting' || state === 'reconnecting' || state === 'connecting'"
        flat
        dense
        no-caps
        size="sm"
        label="Disconnect"
        @click="disconnect(), (state = 'ended'), (message = 'Disconnected. The server closes its DevTools port shortly.')"
      />
      <q-btn v-else flat dense no-caps size="sm" icon="play_arrow" label="Connect" @click="connect()" />
    </header>

    <nav v-if="pages.length" class="browserp__tabs row no-wrap q-px-sm">
      <div
        v-for="t in pages"
        :key="t.id"
        class="browserp__tab row items-center no-wrap"
        :class="{ 'is-active': t.id === activeTab }"
        :title="t.url"
        @click="t.id !== activeTab && send({ type: 'select', tab: t.id })"
      >
        <span class="ellipsis">{{ tabLabel(t) }}</span>
        <q-btn
          flat
          dense
          round
          size="xs"
          icon="close"
          aria-label="Close tab"
          @click.stop="send({ type: 'close_tab', tab: t.id })"
        />
      </div>
    </nav>

    <div ref="stage" class="browserp__stage col" :class="{ 'is-focused': focused }">
      <canvas
        ref="canvas"
        class="browserp__canvas"
        :style="canvasStyle"
        :class="{ 'is-hidden': !hasFrame }"
        @pointerdown="onPointer('down', $event)"
        @pointerup="onPointer('up', $event)"
        @pointermove="onPointer('move', $event)"
        @wheel="onWheel"
        @contextmenu.prevent
      />
      <textarea
        ref="keys"
        class="browserp__keys"
        aria-label="Keyboard input for the server browser"
        autocapitalize="off"
        autocomplete="off"
        spellcheck="false"
        @keydown="onKey('down', $event)"
        @keyup="onKey('up', $event)"
        @input="onTextInput"
        @paste="onPaste"
        @focus="focused = true"
        @blur="focused = false"
      />
      <div v-if="!live || !hasFrame" class="browserp__overlay column items-center justify-center text-center q-pa-lg">
        <q-spinner v-if="state === 'connecting' || state === 'starting' || state === 'reconnecting' || (live && !hasFrame)" size="28px" class="q-mb-md" />
        <div class="text-body2">{{ message || stateLabel }}</div>
        <div v-if="state === 'starting'" class="text-caption text-muted q-mt-xs">
          The server restarts its browser with a local DevTools port; this takes a few seconds.
        </div>
        <q-btn
          v-if="state === 'ended' || state === 'idle'"
          class="q-mt-md"
          unelevated
          no-caps
          color="primary"
          icon="play_arrow"
          label="Connect"
          :disable="status ? !status.available : false"
          @click="connect()"
        />
      </div>
      <div v-else-if="message" class="browserp__toast text-caption">{{ message }}</div>
    </div>

    <footer class="browserp__foot row items-center no-wrap q-px-sm text-caption text-muted">
      <span class="ellipsis col">
        Logins you make here stay in the server browser's profile, so Pawn's browser tasks and pulses can use them.
      </span>
      <q-btn flat dense no-caps size="sm" icon="keyboard" label="Keyboard" :disable="!live" @click="focusKeys">
        <q-tooltip>Type into the page (also brings up the keyboard on a phone)</q-tooltip>
      </q-btn>
    </footer>
  </div>
</template>

<style scoped>
.browserp {
  height: 100%;
  min-height: 0;
}
.browserp__bar {
  height: 44px;
  border-bottom: 1px solid var(--pawn-border);
}
.browserp__url :deep(.q-field__control) {
  height: 30px;
  min-height: 30px;
}
.browserp__url :deep(input) {
  font-family: var(--pawn-mono);
  font-size: 12px;
}
.browserp__state {
  white-space: nowrap;
  padding: 0 6px;
  color: var(--pawn-muted);
}
.browserp__state.is-live {
  color: var(--pawn-neon);
}
.browserp__state.is-ended {
  color: var(--pawn-hot);
}
.browserp__tabs {
  gap: 4px;
  overflow-x: auto;
  padding-top: 4px;
  border-bottom: 1px solid var(--pawn-border);
}
.browserp__tab {
  max-width: 220px;
  gap: 2px;
  padding: 2px 4px 2px 10px;
  font-size: 12px;
  border: 1px solid var(--pawn-border);
  border-bottom: 0;
  border-radius: 6px 6px 0 0;
  cursor: pointer;
  color: var(--pawn-muted);
}
.browserp__tab.is-active {
  color: inherit;
  background: var(--pawn-card);
}
.browserp__stage {
  position: relative;
  min-height: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  background: var(--pawn-bg);
  outline: 1px solid transparent;
}
.browserp__stage.is-focused {
  outline-color: var(--pawn-neon);
}
.browserp__canvas {
  display: block;
  touch-action: none;
  cursor: default;
  background: #fff;
}
.browserp__canvas.is-hidden {
  visibility: hidden;
}
.browserp__keys {
  position: absolute;
  left: 0;
  bottom: 0;
  width: 1px;
  height: 1px;
  opacity: 0;
  border: 0;
  padding: 0;
  resize: none;
}
.browserp__overlay {
  position: absolute;
  inset: 0;
}
.browserp__toast {
  position: absolute;
  top: 8px;
  left: 50%;
  transform: translateX(-50%);
  padding: 4px 10px;
  border-radius: 6px;
  background: var(--pawn-card);
  border: 1px solid var(--pawn-hot);
}
.browserp__foot {
  height: 30px;
  border-top: 1px solid var(--pawn-border);
}
</style>
