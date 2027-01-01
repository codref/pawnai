<script setup lang="ts">
// One of the server's browsers, live: frames from its headless Chromium, your
// mouse, fingers and keys sent back. `server` is the one to log into sites
// (Teams, M365) and to clear needs_human Items; `tor` opens onion sites, by
// default in a private session that is erased when you leave. Nothing of the
// page itself reaches your browser. Server side: docs/BROWSE.md.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, MOCK_ENABLED, type BrowserDownload, type BrowserProfile, type BrowserStatus } from "@/api";
import { useAuthStore } from "@/stores/auth";
import { useLibraryStore } from "@/stores/library";
import { browserRoute, openBrowser, openLibrary, openSettings } from "@/router";
import { confirmAction } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { hostName, isOnion, shortOnion } from "@/lib/onion";
import {
  addressMark,
  endedText,
  liveSocketUrl,
  modifiersOf,
  mouseButton,
  normalizeAddress,
  openToOthers,
  phoneViewport,
  tabLabel,
  toPageCoords,
  TouchGesture,
  type FrameMeta,
  type LiveMessage,
  type LiveTab,
} from "@/lib/browserLive";

const props = defineProps<{ profile: BrowserProfile; shown: boolean }>();
const emit = defineEmits<{
  (e: "status", s: { title: string; busy: boolean }): void;
  (e: "downloads", items: BrowserDownload[]): void;
}>();
const tor = props.profile === "tor";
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
/** Tor: your own session, or the profile Pawn uses there (to log it in). */
const isPrivate = ref(tor);
const scripts = ref(true);
const loading = ref(false);
const saving = ref(false);
const renewing = ref(false);
const exposed = openToOthers(window.location);
const touch = new TouchGesture();
let sentWidth = 0;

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
let handledSeq = -1;
let pendingFrame: string | null = null;
let decoding = false;
let moveQueued: PointerEvent | null = null;
let pingTimer: ReturnType<typeof setInterval> | null = null;

const live = computed(() => state.value === "live");
const current = computed(() => pages.value.find((t) => t.id === activeTab.value) ?? null);
const mark = computed(() => addressMark(editingAddress.value ? "" : address.value));
/** Tor's own start page, on an empty tab. */
const startPage = computed(() => tor && live.value && (!current.value || current.value.url === "about:blank"));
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
    const name = tor ? "Tor" : "Browser";
    const title = current.value ? `${name} · ${tabLabel(current.value)}` : name;
    emit("status", { title, busy: state.value === "starting" || state.value === "reconnecting" });
  },
  { immediate: true },
);
watch(current, (t) => {
  if (!editingAddress.value) address.value = t?.url === "about:blank" ? "" : (t?.url ?? "");
});

const note = computed(() => {
  if (!tor) return "Logins you make here stay in the server browser's profile, so Pawn's browser tasks and pulses can use them.";
  if (!isPrivate.value) return "Pawn's Tor profile: logins stay, and Pawn can use them.";
  return `Private: erased when you leave. Pawn cannot see these tabs.${scripts.value ? "" : " Scripts are blocked."}`;
});

// ── Socket ───────────────────────────────────────────────────────────────

function send(msg: Record<string, unknown>): void {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

async function loadStatus(): Promise<void> {
  try {
    status.value = await api().browserStatus(props.profile);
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
  sentWidth = 0;
  const sock = new WebSocket(liveSocketUrl(window.location, props.profile, isPrivate.value));
  ws = sock;
  let opened = false;
  sock.onopen = () => {
    opened = true;
    sock.send(JSON.stringify({ type: "auth", token: auth.token, url: startUrl }));
  };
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
      // The status request just worked, so a socket that never opened was
      // most likely stopped on the way (docs/PORTAL.md#browser-tab-behind-nginx).
      message.value =
        message.value ||
        (opened
          ? "The connection dropped."
          : "The live view could not connect. If Pawn is behind a proxy such as nginx, the proxy must let WebSockets through.");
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
      if (msg.state !== "live") break;
      scripts.value = msg.scripts ?? true;
      if (msg.private !== undefined) isPrivate.value = msg.private;
      fitScreen();
      break;
    case "loading":
      loading.value = msg.on;
      break;
    case "downloads":
      saving.value = false;
      emit("downloads", msg.items);
      break;
    case "identity":
      renewing.value = false;
      Notify.create({
        message: msg.circuits
          ? "New identity: your tabs and cookies are gone, and new pages take a new path through Tor."
          : "Your tabs and cookies are gone. The path through Tor may stay the same.",
        position: "bottom-right",
        timeout: 4000,
      });
      break;
    case "saved":
      saving.value = false;
      saved(msg.item.id, msg.item.title, msg.created);
      break;
    case "error":
      message.value = msg.message;
      saving.value = false;
      renewing.value = false;
      setTimeout(() => {
        if (message.value === msg.message && live.value) message.value = "";
      }, 4000);
      break;
    case "ended":
      state.value = "ended";
      loading.value = false;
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

/** A small screen gets phone-sized pages. Only a new width counts: the soft
 * keyboard changes the height all the time. */
function fitScreen(): void {
  const { w, h } = stageSize.value;
  if (!live.value || !w || Math.abs(w - sentWidth) < 20) return;
  const size = phoneViewport(w, h, props.profile);
  if (size || sentWidth) send({ type: "viewport", width: size?.width ?? 0, height: size?.height ?? 0 });
  sentWidth = w;
}
watch(stageSize, fitScreen);

/** Fingers: a tap clicks, a drag scrolls. */
function onTouch(kind: "down" | "up" | "move", ev: PointerEvent): void {
  if (!ev.isPrimary) return;
  if (kind === "down") {
    (ev.target as Element).setPointerCapture?.(ev.pointerId);
    touch.down(ev.clientX, ev.clientY);
  } else if (kind === "move") {
    const by = touch.move(ev.clientX, ev.clientY);
    const width = canvas.value?.getBoundingClientRect().width || 1;
    const scale = meta.value.deviceWidth / width;
    if (by) send({ type: "wheel", ...point(ev), dx: by.dx * scale, dy: by.dy * scale });
  } else if (touch.up()) {
    const at = { type: "mouse", ...point(ev), button: "left", clickCount: 1 };
    send({ ...at, event: "down", buttons: 1 });
    send({ ...at, event: "up", buttons: 0 });
  }
}

function onPointer(kind: "down" | "up" | "move", ev: PointerEvent): void {
  if (!live.value) return;
  if (ev.pointerType === "touch") return onTouch(kind, ev);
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
  if (!tor && isOnion(url)) {
    address.value = current.value?.url ?? "";
    openBrowser(url);
    return;
  }
  if (live.value) send({ type: "navigate", url });
  else void connect(url);
  focusKeys();
}

function newTab(): void {
  send({ type: "new_tab" });
  void nextTick(() => {
    address.value = "";
    editingAddress.value = true;
    (document.querySelector(`[data-browser-url="${props.profile}"] input`) as HTMLInputElement | null)?.focus();
  });
}

function openPage(url: string): void {
  address.value = url;
  send({ type: "navigate", url });
  focusKeys();
}

function savePage(): void {
  saving.value = true;
  send({ type: "save_page" });
}

function saved(id: string, title: string, created: boolean): void {
  Notify.create({
    message: created ? `Saved to the Library: ${title}` : `Updated in the Library: ${title}`,
    position: "bottom-right",
    timeout: 5000,
    actions: [
      {
        label: "Open",
        color: "white",
        handler: () => {
          openLibrary();
          void api()
            .libraryGet(id)
            .then((n) => useLibraryStore().show(n))
            .catch((e) => notifyError(e, "Open"));
        },
      },
    ],
  });
}

function newIdentity(): void {
  renewing.value = true;
  send({ type: "new_identity" });
}

function setScripts(on: boolean): void {
  scripts.value = on;
  send({ type: "scripts", on });
}

/** Private ↔ Pawn's own Tor profile: another session, so your tabs close. */
async function setPrivate(on: boolean, url = ""): Promise<void> {
  // Leaving a private session erases it; Pawn's own tabs stay where they are.
  const loses = !on && pages.value.some((t) => t.url !== "about:blank");
  if (loses && !(await confirmAction("Use Pawn's profile", "Your private tabs and their logins are erased.", "Switch"))) return;
  isPrivate.value = on;
  await connect(url);
}

function leave(): void {
  disconnect();
  state.value = "ended";
  pages.value = [];
  message.value = tor && isPrivate.value ? "Disconnected. Your private tabs are erased." : "Disconnected.";
}

// Tor may still be connecting when the start page shows: ask again.
let torPoll: ReturnType<typeof setTimeout> | undefined;
watch([startPage, () => status.value?.tor?.ready, () => props.shown], function check() {
  clearTimeout(torPoll);
  if (!startPage.value || !props.shown || status.value?.tor?.ready) return;
  torPoll = setTimeout(() => void loadStatus().then(check), 2000);
});

defineExpose({ cancelDownload: (id: string) => send({ type: "cancel_download", id }) });

/** The last request wants Pawn's own profile (to log in), not a private session. */
let asked = false;

/** The page asked for with openBrowser(url), when it is meant for this browser. */
function takeRequest(): string {
  if (browserRoute.seq === handledSeq || (browserRoute.profile || "server") !== props.profile) return "";
  handledSeq = browserRoute.seq;
  const url = browserRoute.url;
  browserRoute.url = "";
  asked = browserRoute.shared;
  return url;
}

async function openRequest(url: string): Promise<void> {
  if (tor && asked && isPrivate.value) await setPrivate(false, url);
  else if (live.value) send({ type: "new_tab", url });
  else await connect(url);
}

watch(
  () => browserRoute.seq,
  () => {
    const url = takeRequest();
    if (url) void openRequest(url);
  },
);

onMounted(() => {
  if (stage.value && typeof ResizeObserver !== "undefined") {
    resizer = new ResizeObserver(([entry]) => {
      stageSize.value = { w: entry.contentRect.width, h: entry.contentRect.height };
    });
    resizer.observe(stage.value);
  }
  const url = takeRequest();
  if (tor && url && asked) isPrivate.value = false;
  void connect(url);
});

onBeforeUnmount(() => {
  resizer?.disconnect();
  clearTimeout(torPoll);
  disconnect();
});
</script>

<template>
  <div class="browserp column no-wrap" :class="{ 'browserp--tor': tor }">
    <header class="browserp__bar row items-center q-px-sm">
      <slot name="switch" />
      <q-btn flat dense round size="sm" icon="arrow_back" aria-label="Back" :disable="!live" @click="send({ type: 'back' })" />
      <q-btn flat dense round size="sm" icon="arrow_forward" aria-label="Forward" class="browserp__wide" :disable="!live" @click="send({ type: 'forward' })" />
      <q-btn v-if="loading" flat dense round size="sm" icon="close" aria-label="Stop" @click="send({ type: 'stop' })" />
      <q-btn v-else flat dense round size="sm" icon="refresh" aria-label="Reload" :disable="!live" @click="send({ type: 'reload' })" />
      <q-input
        v-model="address"
        :data-browser-url="profile"
        dense
        outlined
        class="browserp__url"
        :placeholder="tor ? 'Onion or web address' : 'Address (e.g. teams.microsoft.com)'"
        autocapitalize="off"
        autocomplete="off"
        spellcheck="false"
        inputmode="url"
        @focus="editingAddress = true"
        @blur="editingAddress = false"
        @keydown.enter.prevent="go"
        @keydown.escape="(address = current?.url ?? ''), (editingAddress = false)"
      >
        <template #prepend>
          <q-icon :name="mark.icon" size="14px" :class="mark.warn ? 'text-negative' : 'text-muted'" :aria-label="mark.text">
            <q-tooltip>{{ mark.text }}</q-tooltip>
          </q-icon>
        </template>
      </q-input>
      <q-btn flat dense round size="sm" icon="add" aria-label="New tab" :disable="!live" @click="newTab">
        <q-tooltip>New tab</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="bookmark_add" aria-label="Save this page or file" :loading="saving" :disable="!live || !/^https?:/.test(current?.url ?? '')" @click="savePage">
        <q-tooltip>Save this page to the Library. A PDF or a song shown here is downloaded.</q-tooltip>
      </q-btn>
      <q-btn v-if="tor && isPrivate" flat dense round size="sm" icon="autorenew" aria-label="New identity" :loading="renewing" :disable="!live" @click="newIdentity">
        <q-tooltip>New identity: close these tabs, erase their data and take a new path through Tor</q-tooltip>
      </q-btn>
      <span class="browserp__state browserp__wide text-caption" :class="`is-${state}`">{{ stateLabel }}</span>
      <q-btn flat dense round size="sm" icon="more_vert" aria-label="More">
        <q-menu>
          <q-list dense style="min-width: 240px">
            <template v-if="tor">
              <q-item tag="label" :disable="!live || !isPrivate">
                <q-item-section>
                  <q-item-label>Block scripts</q-item-label>
                  <q-item-label caption>Safest. Some sites stop working.</q-item-label>
                </q-item-section>
                <q-item-section side>
                  <q-toggle :model-value="!scripts" :disable="!live || !isPrivate" @update:model-value="(v: boolean) => setScripts(!v)" />
                </q-item-section>
              </q-item>
              <q-item tag="label">
                <q-item-section>
                  <q-item-label>Use Pawn's profile</q-item-label>
                  <q-item-label caption>To log in to a site Pawn should use.</q-item-label>
                </q-item-section>
                <q-item-section side>
                  <q-toggle :model-value="!isPrivate" @update:model-value="(v: boolean) => void setPrivate(!v)" />
                </q-item-section>
              </q-item>
              <q-separator />
            </template>
            <q-item v-if="state !== 'ended' && state !== 'idle'" v-close-popup clickable @click="leave">
              <q-item-section>Disconnect</q-item-section>
            </q-item>
            <q-item v-else v-close-popup clickable @click="connect()">
              <q-item-section>Connect</q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
    </header>
    <div v-if="exposed" class="browserp__warn text-caption">
      This portal is open over plain HTTP: people on your network could see what you browse and type here. Open it over HTTPS.
    </div>

    <nav v-if="pages.length" class="browserp__tabs row no-wrap q-px-sm">
      <div
        v-for="t in pages"
        :key="t.id"
        class="browserp__tab row items-center no-wrap"
        :class="{ 'is-active': t.id === activeTab }"
        :title="t.url"
        @click="t.id !== activeTab && send({ type: 'select', tab: t.id })"
      >
        <span class="ellipsis">{{ shortOnion(tabLabel(t)) }}</span>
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
        @pointercancel="touch.cancel()"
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
      <q-linear-progress v-if="loading && live && !startPage" indeterminate size="2px" class="browserp__loading" />
      <div v-if="startPage" class="browserp__start column items-center q-pa-lg">
        <q-icon name="vpn_lock" size="40px" class="browserp__mark" />
        <div class="text-h6 q-mt-sm">Tor browser</div>
        <div v-if="loading" class="browserp__lead">Opening over Tor. The first page of a site can take a minute.</div>
        <div v-else-if="status?.tor?.ready" class="browserp__lead">Connected to Tor. Sites see neither you nor this server.</div>
        <div v-else class="browserp__lead">Connecting to Tor… {{ status?.tor?.progress ?? 0 }}%<br />{{ status?.tor?.summary }}</div>
        <div v-if="status?.sites?.length" class="browserp__sites">
          <button v-for="s in status.sites" :key="s.name" type="button" class="browserp__site" @click="openPage(s.url)">
            <span class="ellipsis">{{ s.name }}</span>
            <span class="browserp__host ellipsis">{{ shortOnion(hostName(s.url)) }}</span>
          </button>
        </div>
        <div v-else class="browserp__lead text-muted">
          Name the onion sites you use and they show here, and Pawn knows them by name.
          <a href="#" @click.prevent="openSettings()">Settings → Tor</a>
        </div>
      </div>
      <div v-if="!live || (!hasFrame && !startPage)" class="browserp__overlay column items-center justify-center text-center q-pa-lg">
        <q-spinner v-if="state === 'connecting' || state === 'starting' || state === 'reconnecting' || (live && !hasFrame)" size="28px" class="q-mb-md" />
        <div class="text-body2">{{ message || stateLabel }}</div>
        <div v-if="state === 'starting'" class="text-caption text-muted q-mt-xs">
          {{ tor ? "The server connects to Tor first. This can take a minute." : "The server restarts its browser with a local DevTools port; this takes a few seconds." }}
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
        {{ note }}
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
.browserp {
  container-type: inline-size;
}
.browserp__bar {
  flex-wrap: wrap;
  gap: 4px;
  min-height: 44px;
  padding-top: 4px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--pawn-border);
}
.browserp--tor .browserp__bar {
  border-bottom-color: var(--pawn-neon);
}
.browserp__url {
  flex: 1 1 220px;
}
.browserp__warn {
  padding: 4px 10px;
  color: var(--pawn-danger);
  border-bottom: 1px solid var(--pawn-border);
}
@container (max-width: 620px) {
  .browserp__wide {
    display: none;
  }
  .browserp__url {
    order: 9;
    flex-basis: 100%;
  }
}
.browserp__loading {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
}
.browserp__start {
  position: absolute;
  inset: 0;
  overflow-y: auto;
  text-align: center;
  background: var(--pawn-bg);
}
.browserp__mark {
  margin-top: 5vh;
  color: var(--pawn-neon);
}
.browserp__lead {
  max-width: 46ch;
  margin-top: 6px;
  font-size: 13px;
  color: var(--pawn-muted);
}
.browserp__sites {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 8px;
  width: min(640px, 100%);
  margin-top: 20px;
}
.browserp__site {
  display: flex;
  flex-direction: column;
  min-width: 0;
  padding: 10px 12px;
  text-align: left;
  font: inherit;
  color: inherit;
  background: var(--pawn-card);
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  cursor: pointer;
}
.browserp__site:hover,
.browserp__site:focus-visible {
  border-color: var(--pawn-neon);
}
.browserp__host {
  font-family: var(--pawn-mono);
  font-size: 11px;
  color: var(--pawn-muted);
}
.browserp__url :deep(.q-field__control) {
  height: 30px;
  min-height: 30px;
}
.browserp__url :deep(.q-field__marginal) {
  height: 30px;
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
