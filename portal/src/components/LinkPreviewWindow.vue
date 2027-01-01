<script setup lang="ts">
// One link preview window (LinkPreviewDialog holds them all). Drag it by its
// header, resize it from any edge or corner, double-click the header to
// maximize. Minimized, it stays mounted but hidden, so the page, the scroll
// position and a running side chat survive. "Dock as tab", or dropping the
// header on a tab strip, moves the page into a web tab.
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { copyToClipboard, Notify } from "quasar";
import type { LinkPreview } from "@/api";
import {
  carryPreview,
  clampRect,
  closePreview,
  defaultRect,
  dockTarget,
  dragRect,
  hostOf,
  minimizePreview,
  openPreview,
  type PreviewWin,
  type WinRect,
} from "@/lib/linkPreview";
import { loadJson, saveJson } from "@/lib/storage";
import { isOnion } from "@/lib/onion";
import { openBrowser, openWeb } from "@/router";
import { useTabsStore } from "@/stores/tabs";
import LinkPreviewBody from "./LinkPreviewBody.vue";

const props = defineProps<{ win: PreviewWin }>();
const emit = defineEmits<{ (e: "info", info: LinkPreview | null): void }>();
const tabs = useTabsStore();
const body = ref<InstanceType<typeof LinkPreviewBody> | null>(null);

const RECT_KEY = "pawn.linkPreview.rect";
const EDGES = ["n", "s", "e", "w", "ne", "nw", "se", "sw"] as const;

const info = ref<LinkPreview | null>(null);
const maximized = ref(false);
const dragging = ref(false);
const rect = ref<WinRect>(viewportClamp(loadJson<WinRect | null>(RECT_KEY, null)));

function viewport(): { vw: number; vh: number } {
  return { vw: window.innerWidth || 1200, vh: window.innerHeight || 800 };
}

function viewportClamp(r: WinRect | null): WinRect {
  const { vw, vh } = viewport();
  const ok = r && [r.x, r.y, r.w, r.h].every((n) => typeof n === "number" && Number.isFinite(n));
  return clampRect(ok ? r : defaultRect(vw, vh), vw, vh);
}

/** Too narrow for button labels. */
const compact = computed(() => !maximized.value && rect.value.w < 680);

const style = computed(() =>
  maximized.value
    ? { left: "8px", top: "8px", right: "8px", bottom: "8px" }
    : {
        left: `${rect.value.x}px`,
        top: `${rect.value.y}px`,
        width: `${rect.value.w}px`,
        height: `${rect.value.h}px`,
      },
);

// ── drag / resize ─────────────────────────────────────────────────────────
let edge = "";
let sx = 0;
let sy = 0;
let start: WinRect = rect.value;
/** A window that already sits over a tab strip only docks after leaving it. */
let armed = false;

/** The tab group whose strip is under the pointer (below this window). */
function stripAt(ev: PointerEvent): string | null {
  for (const el of document.elementsFromPoint(ev.clientX, ev.clientY)) {
    const head = el.closest<HTMLElement>("[data-strip-group]");
    if (head) return head.dataset.stripGroup ?? null;
  }
  return null;
}

function begin(ev: PointerEvent, which: string): void {
  if (ev.button !== 0) return;
  if ((ev.target as HTMLElement).closest(".q-btn")) return; // header buttons stay buttons
  if (maximized.value) {
    if (which !== "move") return;
    maximized.value = false; // dragging a maximized window restores it under the pointer
    const { vw } = viewport();
    rect.value = clampRect({ ...rect.value, x: ev.clientX - rect.value.w / 2, y: ev.clientY - 16 }, vw, viewport().vh);
  }
  ev.preventDefault();
  edge = which;
  sx = ev.clientX;
  sy = ev.clientY;
  start = { ...rect.value };
  armed = which === "move" && !stripAt(ev);
  dragging.value = true; // the iframe would swallow pointer events mid-drag
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", end, { once: true });
  window.addEventListener("pointercancel", cancel, { once: true });
}

function onMove(ev: PointerEvent): void {
  const { vw, vh } = viewport();
  rect.value = clampRect(dragRect(start, edge, ev.clientX - sx, ev.clientY - sy), vw, vh);
  if (edge !== "move") return;
  const strip = stripAt(ev);
  if (!strip) armed = true;
  dockTarget.value = armed ? strip : null;
}

function stopDrag(): void {
  window.removeEventListener("pointermove", onMove);
  window.removeEventListener("pointerup", end);
  window.removeEventListener("pointercancel", cancel);
  dragging.value = false;
  dockTarget.value = null;
}

function end(): void {
  const target = dockTarget.value;
  stopDrag();
  if (target) {
    rect.value = start; // the next window opens where this one was, not on the strip
    dock(target);
    return;
  }
  saveJson(RECT_KEY, rect.value);
}

function cancel(): void {
  stopDrag();
  rect.value = start;
}

function toggleMax(): void {
  maximized.value = !maximized.value;
}

function onResize(): void {
  rect.value = viewportClamp(rect.value);
}

onMounted(() => window.addEventListener("resize", onResize));
onBeforeUnmount(() => {
  window.removeEventListener("resize", onResize);
  if (dragging.value) stopDrag();
});

// ── actions ───────────────────────────────────────────────────────────────
function onInfo(i: LinkPreview | null): void {
  info.value = i;
  emit("info", i);
}

function current(): string {
  return info.value?.url || props.win.url;
}

function close(): void {
  closePreview(props.win.id);
}

function openInBrowser(): void {
  if (isOnion(current())) openBrowser(current());
  else window.open(current(), "_blank", "noopener,noreferrer");
  close();
}

/** Move the page (and its open side chat) into a tab of *groupId*, or of the main workspace. */
function dock(groupId?: string): void {
  const url = current();
  const state = body.value?.carry();
  if (state) carryPreview(url, state);
  close();
  tabs.focusGroup(groupId ?? tabs.lastDocked);
  openWeb(url, { pin: true });
}

defineExpose({ dock });

async function copyLink(): Promise<void> {
  await copyToClipboard(current());
  Notify.create({ message: "Link copied", timeout: 1200, position: "bottom-right" });
}
</script>

<template>
  <div
    class="lpw shadow-10"
    :class="{ 'lpw--dragging': dragging, 'lpw--min': win.minimized, 'lpw--docking': dragging && dockTarget }"
    :inert="win.minimized"
    :style="style"
    role="dialog"
    :aria-label="info?.title || hostOf(win.url)"
  >
    <div class="lpw__bar" @pointerdown="begin($event, 'move')" @dblclick="toggleMax">
      <img v-if="info?.icon" :src="info.icon" class="lpw__icon" alt="" referrerpolicy="no-referrer" />
      <q-icon v-else name="public" size="18px" class="text-muted" />
      <div class="lpw__title ellipsis">
        <div class="ellipsis text-weight-medium">{{ info?.title || hostOf(win.url) }}</div>
        <div class="ellipsis text-caption text-muted">{{ info?.url || win.url }}</div>
      </div>
      <q-btn flat dense no-caps icon="open_in_new" :label="compact ? undefined : 'Open in browser'" aria-label="Open in browser" @click="openInBrowser">
        <q-tooltip v-if="compact">Open in browser</q-tooltip>
      </q-btn>
      <q-btn flat dense no-caps icon="tab" :label="compact ? undefined : 'Dock as tab'" aria-label="Dock as tab" @click="dock()">
        <q-tooltip>Move into the tabbed workspace (or drag the window onto a tab strip)</q-tooltip>
      </q-btn>
      <q-btn flat dense round icon="content_copy" @click="copyLink">
        <q-tooltip>Copy link</q-tooltip>
      </q-btn>
      <q-btn flat dense round icon="minimize" aria-label="Minimize" @click="minimizePreview(win.id)">
        <q-tooltip>Minimize to a chip</q-tooltip>
      </q-btn>
      <q-btn flat dense round :icon="maximized ? 'fullscreen_exit' : 'fullscreen'" @click="toggleMax">
        <q-tooltip>{{ maximized ? "Restore" : "Maximize" }}</q-tooltip>
      </q-btn>
      <q-btn flat dense round icon="close" aria-label="Close" @click="close">
        <q-tooltip>Close (Esc)</q-tooltip>
      </q-btn>
    </div>
    <LinkPreviewBody
      ref="body"
      class="lpw__body"
      :url="win.url"
      @info="onInfo"
      @navigate="openPreview"
      @open-in-browser="openInBrowser"
    />
    <template v-if="!maximized">
      <div
        v-for="e in EDGES"
        :key="e"
        :class="['lpw__edge', `lpw__edge--${e}`]"
        @pointerdown="begin($event, e)"
      />
    </template>
  </div>
</template>

<style scoped>
.lpw {
  position: fixed;
  z-index: 5000;
  display: flex;
  flex-direction: column;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-bg);
}
.lpw--dragging {
  user-select: none;
}
.lpw--dragging :deep(iframe) {
  pointer-events: none;
}
.lpw--min {
  visibility: hidden;
  pointer-events: none;
}
.lpw--docking {
  opacity: 0.6;
}
.lpw__bar {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px 6px 12px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  cursor: move;
  touch-action: none;
}
.lpw__icon {
  width: 18px;
  height: 18px;
  object-fit: contain;
}
.lpw__title {
  flex: 1;
  min-width: 0;
  line-height: 1.2;
}
.lpw__body {
  flex: 1;
  min-height: 0;
}
.lpw__edge {
  position: absolute;
  z-index: 2;
  touch-action: none;
}
.lpw__edge--n,
.lpw__edge--s {
  left: 8px;
  right: 8px;
  height: 6px;
  cursor: ns-resize;
}
.lpw__edge--n {
  top: -3px;
}
.lpw__edge--s {
  bottom: -3px;
}
.lpw__edge--e,
.lpw__edge--w {
  top: 8px;
  bottom: 8px;
  width: 6px;
  cursor: ew-resize;
}
.lpw__edge--e {
  right: -3px;
}
.lpw__edge--w {
  left: -3px;
}
.lpw__edge--ne,
.lpw__edge--nw,
.lpw__edge--se,
.lpw__edge--sw {
  width: 14px;
  height: 14px;
}
.lpw__edge--ne {
  top: -3px;
  right: -3px;
  cursor: nesw-resize;
}
.lpw__edge--sw {
  bottom: -3px;
  left: -3px;
  cursor: nesw-resize;
}
.lpw__edge--nw {
  top: -3px;
  left: -3px;
  cursor: nwse-resize;
}
.lpw__edge--se {
  bottom: -3px;
  right: -3px;
  cursor: nwse-resize;
}
.text-muted {
  color: var(--pawn-muted);
}
</style>
