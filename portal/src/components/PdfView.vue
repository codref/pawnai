<script setup lang="ts">
// A PDF as a column of pages with real, selectable text.
//
// Every page holds its text from the start (a plain transparent block), so
// annotations and the browser's own search work on the whole document. Pages
// near the viewport are drawn, and their block is replaced by pdf.js's text
// layer, which has the same characters in the right places. Far pages drop
// their canvas again to save memory.
//
// Selecting text shows a small bar with the shared actions (lib/actions.ts).
// Snapshot mode drags a rectangle over a page and emits it as a PNG.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { ACTIONS } from "@/lib/actions";
import { promptText } from "@/lib/dialogs";
import { errorText } from "@/lib/errors";
import { openPdf, pageText, type PDFPageProxy, type TextLayer } from "@/lib/pdf";
import { pageRequest } from "@/lib/pdfLinks";
import { resolveTarget, type ResolvedTarget } from "@/lib/targets";

const props = defineProps<{ blob: Blob; fileKey: string }>();
const emit = defineEmits<{ (e: "snapshot", png: Blob, page: number): void }>();

interface PageView {
  n: number;
  /** Size in CSS px at scale 1. */
  w: number;
  h: number;
  el: HTMLElement | null;
  page?: PDFPageProxy;
  text?: HTMLElement;
  layer?: TextLayer;
  canvas?: HTMLCanvasElement;
  /** Scale the canvas was drawn at. */
  drawn?: number;
  task?: { cancel: () => void };
  near: boolean;
}

const root = ref<HTMLElement | null>(null);
const count = ref(0);
const current = ref(1);
const zoom = ref(1);
const width = ref(0);
const loading = ref(true);
const error = ref("");
/** Known once every page was read. */
const noText = ref(false);
const sizes = ref<{ w: number; h: number }[]>([]);
let pages: PageView[] = [];
let opened: Awaited<ReturnType<typeof openPdf>> | null = null;
let gone = false;

const widest = computed(() => Math.max(1, ...sizes.value.map((s) => s.w)));
const scale = computed(() => (Math.max(200, width.value) / widest.value) * zoom.value);

function setEl(i: number, el: unknown): void {
  if (pages[i]) pages[i].el = el as HTMLElement | null;
}

async function load(): Promise<void> {
  try {
    const pdf = await openPdf(await props.blob.arrayBuffer(), (wrong) =>
      promptText("Protected PDF", "", { label: "Password", message: wrong ? "Wrong password, try again." : undefined }),
    );
    if (gone) return pdf.destroy();
    opened = pdf;
    const first = (await pdf.doc.getPage(1)).getViewport({ scale: 1 });
    pages = Array.from({ length: pdf.doc.numPages }, (_, i) => ({
      n: i + 1,
      w: first.width,
      h: first.height,
      el: null,
      near: false,
    }));
    sizes.value = pages.map(({ w, h }) => ({ w, h }));
    count.value = pages.length;
    loading.value = false;
    await nextTick();
    for (const p of pages) if (p.el) watcher?.observe(p.el);
    goToRequested();
    await readText();
  } catch (e) {
    if (!gone) error.value = errorText(e);
  } finally {
    loading.value = false;
  }
}

/** Text and true size of every page, in order. */
async function readText(): Promise<void> {
  let any = false;
  for (const p of pages) {
    if (gone || !opened) return;
    try {
      p.page ??= await opened.doc.getPage(p.n);
      const v = p.page.getViewport({ scale: 1 });
      if (v.width !== p.w || v.height !== p.h) {
        p.w = v.width;
        p.h = v.height;
        sizes.value[p.n - 1] = { w: v.width, h: v.height };
      }
      const text = await pageText(p.page);
      if (text.trim()) any = true;
      if (p.layer || p.text || !p.el) continue;
      p.text = document.createElement("div");
      p.text.className = "pdf-plain";
      p.text.textContent = text;
      p.el.append(p.text);
    } catch {
      /* one broken page must not stop the rest */
    }
  }
  noText.value = !any;
}

// ── drawing ──────────────────────────────────────────────────────────────
const dpr = Math.min(window.devicePixelRatio || 1, 2);

async function draw(p: PageView): Promise<void> {
  const s = scale.value;
  if (!opened || !p.el || p.drawn === s) return;
  p.task?.cancel();
  p.drawn = s;
  try {
    p.page ??= await opened.doc.getPage(p.n);
    const viewport = p.page.getViewport({ scale: s });
    const canvas = document.createElement("canvas");
    canvas.width = Math.floor(viewport.width * dpr);
    canvas.height = Math.floor(viewport.height * dpr);
    const task = p.page.render({ canvas, viewport, transform: dpr === 1 ? undefined : [dpr, 0, 0, dpr, 0, 0] });
    p.task = task;
    await task.promise;
    if (gone || p.drawn !== s || !p.near) return;
    p.canvas?.remove();
    p.canvas = canvas;
    p.el.prepend(canvas);
    const layer = p.layer ?? opened.textLayer(p.page);
    await layer.render({ viewport, images: undefined as never });
    if (!p.layer && !gone) {
      p.layer = layer;
      p.text?.remove();
      p.text = undefined;
      p.el.append(layer.div);
    }
  } catch (e) {
    if ((e as Error)?.name !== "RenderingCancelledException") {
      console.warn(`PDF page ${p.n}`, e);
    }
    if (p.drawn === s) p.drawn = undefined;
  }
}

function release(p: PageView): void {
  p.task?.cancel();
  p.canvas?.remove();
  if (p.canvas) p.canvas.width = 0;
  p.canvas = undefined;
  p.drawn = undefined;
}

let watcher: IntersectionObserver | null = null;
let resizes: ResizeObserver | null = null;
let scroller: HTMLElement | null = null;
let redraw: ReturnType<typeof setTimeout> | undefined;
// The page being read stays in place when the zoom or the width changes. This
// runs before the DOM update, so the old position can still be measured.
watch(scale, () => {
  hideBar();
  const p = pages[current.value - 1];
  const el = p?.el;
  const top = scroller?.getBoundingClientRect().top ?? 0;
  const at = el ? (top - el.getBoundingClientRect().top) / el.offsetHeight : 0;
  // Above the first page (toolbar in view) there is nothing to hold on to.
  if (el && scroller && (current.value > 1 || at > 0)) {
    const box = scroller;
    void nextTick(() => (box.scrollTop += el.getBoundingClientRect().top - top + at * el.offsetHeight));
  }
  clearTimeout(redraw);
  redraw = setTimeout(() => pages.forEach((p) => p.near && void draw(p)), 120);
});

function onScroll(): void {
  hideBar();
  if (!scroller) return;
  const mid = scroller.getBoundingClientRect().top + scroller.clientHeight / 3;
  const p = pages.find((x) => (x.el?.getBoundingClientRect().bottom ?? 0) > mid);
  if (p) current.value = p.n;
}

function goTo(n: number): void {
  const p = pages[Math.min(Math.max(1, Math.round(n) || 1), pages.length) - 1];
  p?.el?.scrollIntoView({ block: "start" });
}

function goToRequested(): void {
  const r = pageRequest.value;
  if (!r || r.key !== props.fileKey || !pages.length) return;
  pageRequest.value = null;
  goTo(r.page);
}
watch(pageRequest, goToRequested);

function setZoom(z: number): void {
  zoom.value = Math.min(4, Math.max(0.4, Math.round(z * 100) / 100));
}

// ── selection bar ────────────────────────────────────────────────────────
const BAR = ["annotate", "clip", "ask", "add-context", "copy-selection"];
const SHORT: Record<string, string> = {
  annotate: "Annotate",
  clip: "Clip",
  ask: "Ask",
  "add-context": "Quote in chat",
  "copy-selection": "Copy",
};
const bar = ref<{ x: number; y: number; target: ResolvedTarget } | null>(null);
const barActions = computed(() => {
  const t = bar.value?.target;
  return t ? BAR.map((id) => ACTIONS.find((a) => a.id === id)!).filter((a) => a?.when(t)) : [];
});
function hideBar(): void {
  bar.value = null;
}
function onMouseUp(ev: MouseEvent): void {
  if (ev.button !== 0 || snapping.value || (ev.target as HTMLElement).closest?.(".pdf-bar")) return;
  // The browser updates the selection after mouseup when a click clears it.
  setTimeout(() => {
    const sel = window.getSelection();
    const range = sel?.rangeCount && !sel.isCollapsed ? sel.getRangeAt(0) : null;
    if (!range || !range.toString().trim() || !root.value?.contains(range.commonAncestorContainer)) return hideBar();
    const target = resolveTarget(ev);
    if (!target?.quote) return hideBar();
    const r = range.getBoundingClientRect();
    bar.value = {
      x: Math.min(Math.max(r.left + r.width / 2, 170), window.innerWidth - 170),
      y: r.top > 110 ? r.top - 42 : Math.min(r.bottom + 8, window.innerHeight - 50),
      target,
    };
  }, 0);
}
async function runAction(id: string): Promise<void> {
  const b = bar.value;
  const action = ACTIONS.find((a) => a.id === id);
  hideBar();
  if (b && action) await action.run(b.target, { x: b.x, y: b.y });
}

// ── snapshot ─────────────────────────────────────────────────────────────
const snapping = ref(false);
const box = ref<{ n: number; x: number; y: number; w: number; h: number } | null>(null);
let from: { x: number; y: number } | null = null;

function point(ev: PointerEvent, el: HTMLElement): { x: number; y: number } {
  const r = el.getBoundingClientRect();
  return {
    x: Math.min(Math.max(0, ev.clientX - r.left), r.width),
    y: Math.min(Math.max(0, ev.clientY - r.top), r.height),
  };
}
function onSnapDown(ev: PointerEvent, n: number): void {
  if (!snapping.value || ev.button !== 0) return;
  ev.preventDefault();
  const el = ev.currentTarget as HTMLElement;
  el.setPointerCapture(ev.pointerId);
  from = point(ev, el);
  box.value = { n, ...from, w: 0, h: 0 };
}
function onSnapMove(ev: PointerEvent): void {
  if (!from || !box.value) return;
  const to = point(ev, ev.currentTarget as HTMLElement);
  box.value = {
    n: box.value.n,
    x: Math.min(from.x, to.x),
    y: Math.min(from.y, to.y),
    w: Math.abs(to.x - from.x),
    h: Math.abs(to.y - from.y),
  };
}
function boxStyle(b: NonNullable<typeof box.value>): Record<string, string> {
  const r = pages[b.n - 1]?.el?.getBoundingClientRect();
  return {
    left: `${(r?.left ?? 0) + b.x}px`,
    top: `${(r?.top ?? 0) + b.y}px`,
    width: `${b.w}px`,
    height: `${b.h}px`,
  };
}
async function onSnapUp(): Promise<void> {
  const b = box.value;
  from = null;
  box.value = null;
  if (!b || b.w < 8 || b.h < 8) return;
  const page = pages[b.n - 1]?.page;
  if (!page) return;
  snapping.value = false;
  // Drawn again from the document: sharper than cropping the screen canvas.
  const k = Math.min(Math.max(dpr, 2.5 / scale.value), 4096 / Math.max(b.w, b.h));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(b.w * k);
  canvas.height = Math.round(b.h * k);
  const viewport = page.getViewport({ scale: scale.value * k, offsetX: -b.x * k, offsetY: -b.y * k });
  await page.render({ canvas, viewport }).promise;
  canvas.toBlob((png) => png && emit("snapshot", png, b.n), "image/png");
}

function onKey(ev: KeyboardEvent): void {
  if (ev.key !== "Escape") return;
  hideBar();
  snapping.value = false;
  from = box.value = null;
}

onMounted(() => {
  scroller = root.value?.closest<HTMLElement>(".pawn-scroll") ?? null;
  watcher = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        const p = pages[Number((e.target as HTMLElement).dataset.pdfPage) - 1];
        if (!p) continue;
        p.near = e.isIntersecting;
        if (p.near) void draw(p);
        else release(p);
      }
    },
    { root: scroller, rootMargin: "1200px 0px" },
  );
  resizes = new ResizeObserver((entries) => {
    // A tab in the background has no width: keep the last one.
    const w = entries[0].contentRect.width;
    if (w) width.value = w;
  });
  if (root.value) resizes.observe(root.value);
  scroller?.addEventListener("scroll", onScroll, { passive: true });
  document.addEventListener("mouseup", onMouseUp);
  document.addEventListener("keydown", onKey);
  void load();
});
onBeforeUnmount(() => {
  gone = true;
  watcher?.disconnect();
  resizes?.disconnect();
  clearTimeout(redraw);
  scroller?.removeEventListener("scroll", onScroll);
  document.removeEventListener("mouseup", onMouseUp);
  document.removeEventListener("keydown", onKey);
  pages.forEach((p) => {
    p.layer?.cancel();
    release(p);
  });
  opened?.destroy();
});
</script>

<template>
  <div ref="root" class="pdf-view">
    <div v-if="count" class="pdf-tools row items-center no-wrap">
      <input
        :value="current"
        class="pdf-page-input"
        type="number"
        min="1"
        :max="count"
        aria-label="Page"
        @change="goTo(Number(($event.target as HTMLInputElement).value))"
      />
      <span class="text-caption text-muted">/ {{ count }}</span>
      <q-space />
      <q-btn flat dense round size="sm" icon="zoom_out" aria-label="Zoom out" @click="setZoom(zoom / 1.2)" />
      <q-btn flat dense no-caps size="sm" :label="`${Math.round(zoom * 100)}%`" @click="setZoom(1)">
        <q-tooltip>Fit to width</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="zoom_in" aria-label="Zoom in" @click="setZoom(zoom * 1.2)" />
      <q-btn
        flat
        dense
        no-caps
        size="sm"
        icon="crop"
        label="Snapshot"
        :color="snapping ? 'primary' : undefined"
        :aria-pressed="snapping"
        @click="snapping = !snapping"
      >
        <q-tooltip>Drag over a figure or table to save it as an image (Esc cancels)</q-tooltip>
      </q-btn>
    </div>
    <div v-if="noText" class="text-caption text-muted q-mb-sm">
      This PDF has no text to select (probably a scan). Snapshot still works.
    </div>
    <div v-if="loading" class="flex flex-center q-pa-xl"><q-spinner size="32px" /></div>
    <div v-else-if="error" class="text-negative q-pa-md">Could not open this PDF: {{ error }}</div>
    <div class="pdf-pages" :class="{ snapping }" data-pawn-anchor-root>
      <div
        v-for="(s, i) in sizes"
        :key="i"
        :ref="(el) => setEl(i, el)"
        class="pdf-page"
        :data-pdf-page="i + 1"
        :style="{
          width: `${s.w * scale}px`,
          height: `${s.h * scale}px`,
          '--total-scale-factor': scale,
          '--scale-round-x': '1px',
          '--scale-round-y': '1px',
        }"
        @pointerdown="onSnapDown($event, i + 1)"
        @pointermove="onSnapMove"
        @pointerup="onSnapUp"
      />
    </div>
    <Teleport to="body">
      <div v-if="bar" class="pdf-bar row no-wrap" :style="{ left: `${bar.x}px`, top: `${bar.y}px` }" @mousedown.prevent>
        <q-btn
          v-for="a in barActions"
          :key="a.id"
          flat
          dense
          no-caps
          size="sm"
          :icon="a.icon"
          :label="SHORT[a.id]"
          @click="runAction(a.id)"
        />
      </div>
      <div v-if="box" class="pdf-box" :style="boxStyle(box)" />
    </Teleport>
  </div>
</template>

<style scoped>
.pdf-view {
  width: 100%;
}
.pdf-tools {
  position: sticky;
  top: 0;
  z-index: 3;
  gap: 4px;
  padding: 4px 6px;
  margin-bottom: 8px;
  background: var(--pawn-bg);
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
}
.pdf-tools > * {
  flex: none;
  white-space: nowrap;
}
.pdf-tools > .q-space {
  flex: 1 1 0;
}
.pdf-page-input {
  width: 52px;
  padding: 2px 4px;
  text-align: right;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  background: transparent;
  color: inherit;
}
.pdf-pages {
  overflow-x: auto;
}
.pdf-page {
  position: relative;
  margin: 0 auto 12px;
  background: #fff;
  box-shadow: 0 1px 5px rgba(0, 0, 0, 0.35);
}
.snapping .pdf-page {
  cursor: crosshair;
  touch-action: none;
}
.pdf-bar {
  position: fixed;
  z-index: 5000;
  transform: translateX(-50%);
  padding: 3px 5px;
  gap: 2px;
  background: var(--pawn-bg);
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
}
.pdf-box {
  position: fixed;
  z-index: 5000;
  pointer-events: none;
  border: 1.5px solid var(--q-primary);
  background: color-mix(in srgb, var(--q-primary) 15%, transparent);
}
</style>

<!-- Elements made by pdf.js: rules from pdfjs-dist/web/pdf_viewer.css (Apache-2.0). -->
<style>
.pdf-page > canvas {
  display: block;
  width: 100%;
  height: 100%;
}
.pdf-plain {
  position: absolute;
  inset: 0;
  overflow: hidden;
  color: transparent;
  font-size: 10px;
  overflow-wrap: anywhere;
}
.snapping .textLayer,
.snapping .pdf-plain {
  pointer-events: none;
}
.pdf-page .textLayer {
  position: absolute;
  inset: 0;
  overflow: clip;
  text-align: initial;
  line-height: 1;
  letter-spacing: normal;
  word-spacing: normal;
  text-size-adjust: none;
  forced-color-adjust: none;
  transform-origin: 0 0;
  outline: none;
  z-index: 0;
  --min-font-size: 1;
  --text-scale-factor: calc(var(--total-scale-factor) * var(--min-font-size));
  --min-font-size-inv: calc(1 / var(--min-font-size));
}
.pdf-page .textLayer :is(span, br) {
  color: transparent;
  position: absolute;
  white-space: pre;
  cursor: text;
  transform-origin: 0% 0%;
}
.pdf-page .textLayer > :not(.markedContent),
.pdf-page .textLayer .markedContent span:not(.markedContent) {
  z-index: 1;
  --font-height: 0;
  font-size: calc(var(--text-scale-factor) * var(--font-height));
  --scale-x: 1;
  --rotate: 0deg;
  transform: rotate(var(--rotate)) scaleX(var(--scale-x)) scale(var(--min-font-size-inv));
}
.pdf-page .textLayer .markedContent {
  display: contents;
}
.pdf-page .textLayer ::selection {
  background: rgba(0, 90, 255, 0.3);
  color: transparent;
}
.pdf-page .textLayer br::selection {
  background: transparent;
}
.pdf-page .textLayer .endOfContent {
  display: block;
  position: absolute;
  inset: 100% 0 0;
  z-index: 0;
  cursor: default;
  user-select: none;
}
.pdf-page .textLayer.selecting .endOfContent {
  top: 0;
}
</style>
