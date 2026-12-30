<script setup lang="ts">
// Link previews (lib/linkPreview). Listens for plain clicks on web links
// anywhere in rendered Markdown and shows the page in a floating window
// (LinkPreviewWindow). Not modal: the chat behind stays usable and another
// link click swaps the page. Minimized windows wait in a tray of chips that
// can be dragged anywhere; its place is remembered per browser.
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import type { LinkPreview } from "@/api";
import {
  clampTray,
  closePreview,
  frontPreview,
  hostOf,
  openPreview,
  previews,
  previewTarget,
  restorePreview,
  type TrayPos,
} from "@/lib/linkPreview";
import { loadJson, saveJson } from "@/lib/storage";
import LinkPreviewWindow from "./LinkPreviewWindow.vue";

const TRAY_KEY = "pawn.linkPreview.tray";
const DRAG_PX = 5;

const infos = ref<Record<number, LinkPreview | null>>({});
/** Not reactive: only called from clicks, and ref callbacks run on every render. */
const windows = new Map<number, InstanceType<typeof LinkPreviewWindow>>();
const chips = computed(() => previews.value.filter((w) => w.minimized));

function titleOf(id: number, url: string): string {
  return infos.value[id]?.title || hostOf(url);
}

function setWindow(id: number, el: unknown): void {
  if (el) windows.set(id, el as InstanceType<typeof LinkPreviewWindow>);
  else windows.delete(id);
}

// ── chip tray: placed from the bottom right corner ────────────────────────
const tray = ref<HTMLElement | null>(null);
const pos = ref<TrayPos>(fit(loadJson<TrayPos | null>(TRAY_KEY, null)));
let from = { x: 0, y: 0, pos: pos.value };
let moved = false;

function fit(p: TrayPos | null): TrayPos {
  const box = tray.value?.getBoundingClientRect();
  return clampTray(p, window.innerWidth || 1200, window.innerHeight || 800, box?.width ?? 240, box?.height ?? 40);
}

function onTrayDown(ev: PointerEvent): void {
  if (ev.button !== 0) return;
  from = { x: ev.clientX, y: ev.clientY, pos: pos.value };
  moved = false;
  window.addEventListener("pointermove", onTrayMove);
  window.addEventListener("pointerup", onTrayUp);
  window.addEventListener("pointercancel", onTrayUp);
}

function onTrayMove(ev: PointerEvent): void {
  const dx = ev.clientX - from.x;
  const dy = ev.clientY - from.y;
  if (!moved && Math.hypot(dx, dy) < DRAG_PX) return;
  moved = true;
  pos.value = fit({ right: from.pos.right - dx, bottom: from.pos.bottom - dy });
}

function onTrayUp(): void {
  window.removeEventListener("pointermove", onTrayMove);
  window.removeEventListener("pointerup", onTrayUp);
  window.removeEventListener("pointercancel", onTrayUp);
  if (moved) saveJson(TRAY_KEY, pos.value);
}

/** The click that ends a drag is not a click on a chip. */
function onTrayClick(ev: MouseEvent): void {
  if (!moved) return;
  moved = false;
  ev.preventDefault();
  ev.stopPropagation();
}

// ── global listeners ──────────────────────────────────────────────────────
function onDocClick(ev: MouseEvent): void {
  const url = previewTarget(ev, ev.target);
  if (!url) return;
  ev.preventDefault();
  openPreview(url);
}

function onKey(ev: KeyboardEvent): void {
  const front = frontPreview();
  if (ev.key === "Escape" && front && !ev.defaultPrevented) closePreview(front.id);
}

function onResize(): void {
  pos.value = fit(pos.value);
}

onMounted(() => {
  document.addEventListener("click", onDocClick);
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", onResize);
});
onBeforeUnmount(() => {
  document.removeEventListener("click", onDocClick);
  document.removeEventListener("keydown", onKey);
  window.removeEventListener("resize", onResize);
  onTrayUp();
});
</script>

<template>
  <Teleport to="body">
    <LinkPreviewWindow
      v-for="w in previews"
      :key="w.id"
      :ref="(el) => setWindow(w.id, el)"
      :win="w"
      @info="(i) => (infos[w.id] = i)"
    />
    <div
      v-if="chips.length"
      ref="tray"
      class="lpc-tray"
      :style="{ right: `${pos.right}px`, bottom: `${pos.bottom}px` }"
      aria-label="Minimized pages"
      @pointerdown="onTrayDown"
      @click.capture="onTrayClick"
    >
      <div v-for="w in chips" :key="w.id" class="lpc shadow-4">
        <button type="button" class="lpc__open" :title="`Restore ${titleOf(w.id, w.url)}`" @click="restorePreview(w.id)">
          <img
            v-if="infos[w.id]?.icon"
            :src="infos[w.id]?.icon ?? undefined"
            class="lpc__icon"
            alt=""
            draggable="false"
            referrerpolicy="no-referrer"
          />
          <q-icon v-else name="public" size="16px" />
          <span class="ellipsis">{{ titleOf(w.id, w.url) }}</span>
        </button>
        <q-btn flat dense round size="sm" icon="tab" aria-label="Dock as tab" @click="windows.get(w.id)?.dock()">
          <q-tooltip>Dock as tab</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="close" aria-label="Close page" @click="closePreview(w.id)">
          <q-tooltip>Close</q-tooltip>
        </q-btn>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.lpc-tray {
  position: fixed;
  z-index: 5100; /* above preview windows (5000), so chips stay in reach */
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 6px;
  max-height: calc(100vh - 16px);
  touch-action: none;
  user-select: none;
}
.lpc {
  display: flex;
  align-items: center;
  gap: 2px;
  width: 260px;
  max-width: calc(100vw - 16px);
  padding: 3px 6px 3px 4px;
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  background: var(--pawn-tabbar);
}
.lpc:hover {
  border-color: var(--pawn-neon, var(--q-primary));
}
.lpc__open {
  flex: 1;
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 4px 6px;
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  font-size: 12px;
  text-align: left;
  cursor: pointer;
}
.lpc__icon {
  width: 16px;
  height: 16px;
  flex: none;
  object-fit: contain;
}
</style>
