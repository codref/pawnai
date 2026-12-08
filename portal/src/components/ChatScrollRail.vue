<script setup lang="ts">
// Navigation rail beside a chat thread: top / previous / minimap / next /
// bottom. The minimap marks every prompt (tick), every answer (bar; unread
// ones in the "unseen" colour) and the viewport. Hover names the prompt under
// the pointer; a click jumps to that turn, a drag scrubs.
import { computed, ref } from "vue";
import { atBottom, turnAt, type Box, type ChatReading } from "@/lib/chatScroll";

const props = defineProps<{ reading: ChatReading }>();

const geo = computed(() => props.reading.geo.value);
const total = computed(() => Math.max(1, geo.value.m.scrollHeight));
const overflow = computed(() => geo.value.m.scrollHeight > geo.value.m.clientHeight + 40);
const seen = computed(() => props.reading.seen.value);
const below = computed(() => props.reading.unread.value.length);
const atEnd = computed(() => atBottom(geo.value.m));
const atStart = computed(() => geo.value.m.scrollTop < 8);

function pct(px: number): string {
  return `${(px / total.value) * 100}%`;
}

const viewport = computed(() => ({
  top: pct(geo.value.m.scrollTop),
  height: pct(geo.value.m.clientHeight),
}));

const prompts = computed(() => geo.value.boxes.filter((b) => b.role === "user"));
const answers = computed(() => geo.value.boxes.filter((b) => b.role !== "user"));

function unseen(b: Box): boolean {
  return b.seq !== undefined && b.seq > seen.value;
}

// ── pointer: hover label, click-to-turn, drag-to-scrub ──────────────────
const track = ref<HTMLElement | null>(null);
const hover = ref<{ y: number; box: Box | null } | null>(null);
let drag: { startY: number; moved: boolean } | null = null;

function fraction(e: PointerEvent): { f: number; y: number } {
  const r = track.value!.getBoundingClientRect();
  const y = Math.min(r.height, Math.max(0, e.clientY - r.top));
  return { f: r.height ? y / r.height : 0, y };
}

function onMove(e: PointerEvent): void {
  if (!track.value) return;
  const { f, y } = fraction(e);
  const at = f * total.value;
  hover.value = { y, box: turnAt(geo.value.boxes, at) };
  if (drag) {
    if (Math.abs(e.clientY - drag.startY) > 3) drag.moved = true;
    if (drag.moved) props.reading.scrollTo(at - geo.value.m.clientHeight / 2, false);
  }
}

function onDown(e: PointerEvent): void {
  if (e.button !== 0) return;
  track.value?.setPointerCapture(e.pointerId);
  drag = { startY: e.clientY, moved: false };
}

function onUp(e: PointerEvent): void {
  if (!drag) return;
  const moved = drag.moved;
  drag = null;
  track.value?.releasePointerCapture(e.pointerId);
  if (moved) return;
  const box = hover.value?.box;
  if (box) props.reading.goKey(box.key);
  else props.reading.scrollTo(fraction(e).f * total.value - geo.value.m.clientHeight / 2);
}

function firstUnread(): void {
  const first = props.reading.unread.value[0];
  if (first) props.reading.goKey(first.key);
  else props.reading.bottom();
}
</script>

<template>
  <div v-if="overflow" class="rail" @pointerdown.stop>
    <q-btn
      flat
      dense
      round
      size="sm"
      icon="vertical_align_top"
      :disable="atStart"
      aria-label="Top"
      @click="reading.top()"
    >
      <q-tooltip anchor="center left" self="center right">Top <span class="kbd">Alt+Home</span></q-tooltip>
    </q-btn>
    <q-btn
      flat
      dense
      round
      size="sm"
      icon="keyboard_arrow_up"
      :disable="atStart"
      aria-label="Previous message"
      @click="reading.prev()"
    >
      <q-tooltip anchor="center left" self="center right">Previous message <span class="kbd">Alt+↑</span></q-tooltip>
    </q-btn>

    <div
      ref="track"
      class="track"
      @pointermove="onMove"
      @pointerleave="hover = drag ? hover : null"
      @pointerdown="onDown"
      @pointerup="onUp"
    >
      <div
        v-for="b in answers"
        :key="b.key"
        class="answer"
        :class="{ unseen: unseen(b) }"
        :style="{ top: pct(b.top), height: pct(b.height) }"
      />
      <div
        v-for="b in prompts"
        :key="b.key"
        class="prompt"
        :class="{ hot: hover?.box?.key === b.key }"
        :style="{ top: pct(b.top) }"
      />
      <div class="viewport" :style="viewport" />
      <div v-if="hover?.box" class="hover-label" :style="{ top: `${hover.y}px` }">
        <q-icon name="person" size="12px" class="q-mr-xs" />{{ hover.box.label || "(empty prompt)" }}
      </div>
    </div>

    <q-btn
      flat
      dense
      round
      size="sm"
      icon="keyboard_arrow_down"
      :disable="atEnd"
      aria-label="Next message"
      @click="reading.next()"
    >
      <q-tooltip anchor="center left" self="center right">Next message <span class="kbd">Alt+↓</span></q-tooltip>
    </q-btn>
    <q-btn
      flat
      dense
      round
      size="sm"
      icon="vertical_align_bottom"
      :disable="atEnd"
      aria-label="Bottom"
      @click="reading.bottom()"
    >
      <q-badge v-if="below" floating rounded color="primary" :label="below" />
      <q-tooltip anchor="center left" self="center right">Bottom <span class="kbd">Alt+End</span></q-tooltip>
    </q-btn>
  </div>

  <transition name="fade">
    <q-btn
      v-if="below && !atEnd"
      unelevated
      rounded
      dense
      no-caps
      size="sm"
      color="primary"
      icon="south"
      class="new-pill"
      :label="below === 1 ? '1 new message' : `${below} new messages`"
      @click="firstUnread"
    />
  </transition>
</template>

<style scoped>
.rail {
  position: absolute;
  top: 6px;
  bottom: 6px;
  right: 14px;
  width: 26px;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 2px;
  z-index: 2;
  opacity: 0.55;
  transition: opacity 0.15s;
  user-select: none;
}
.rail:hover {
  opacity: 1;
}
.track {
  position: relative;
  flex: 1;
  width: 14px;
  margin: 4px 0;
  border-radius: 7px;
  background: var(--pawn-chip);
  cursor: pointer;
  touch-action: none;
}
.answer {
  position: absolute;
  left: 5px;
  width: 4px;
  min-height: 2px;
  border-radius: 2px;
  background: var(--pawn-guide);
}
.answer.unseen {
  background: var(--pawn-unseen);
}
.prompt {
  position: absolute;
  left: 1px;
  right: 1px;
  height: 3px;
  margin-top: -1px;
  border-radius: 2px;
  background: var(--q-primary);
  opacity: 0.8;
}
.prompt.hot {
  opacity: 1;
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--q-primary) 40%, transparent);
}
.viewport {
  position: absolute;
  left: -2px;
  right: -2px;
  min-height: 8px;
  border-radius: 4px;
  border: 1px solid var(--pawn-muted);
  background: var(--pawn-hover);
  pointer-events: none;
}
.hover-label {
  position: absolute;
  right: 22px;
  transform: translateY(-50%);
  max-width: 320px;
  width: max-content;
  padding: 4px 8px;
  border-radius: 6px;
  font-size: 12px;
  line-height: 1.3;
  background: var(--pawn-tabbar);
  border: 1px solid var(--pawn-border);
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
  pointer-events: none;
  white-space: normal;
}
.kbd {
  opacity: 0.7;
  margin-left: 6px;
  font-family: var(--pawn-mono);
  font-size: 11px;
}
.new-pill {
  position: absolute;
  bottom: 12px;
  left: 50%;
  transform: translateX(-50%);
  z-index: 2;
}
.fade-enter-active,
.fade-leave-active {
  transition: opacity 0.15s;
}
.fade-enter-from,
.fade-leave-to {
  opacity: 0;
}
</style>
