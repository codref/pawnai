<script setup lang="ts">
// The pinned chip: a small fixed button near the top of the sidebar. Hovering
// (or clicking) opens a flyout with the pinned list; its dock button pins the
// list open inline instead (the sidebar renders it while `docked`).
import { computed, onBeforeUnmount, ref } from "vue";
import { useBoardsStore } from "@/stores/boards";
import { useChatsStore } from "@/stores/chats";
import PinnedList from "./PinnedList.vue";

const docked = defineModel<boolean>("docked", { default: false });
const boards = useBoardsStore();
const chats = useChatsStore();

const count = computed(
  () =>
    (boards.boards.some((b) => b.kind === "items") ? 1 : 0) +
    boards.pinned.length +
    chats.pinned.filter((c) => !chats.nested(c)).length,
);

const open = ref(false);
// Once the user clicks inside the flyout (or opens a row's context menu) it
// stays open until a click outside, so a submenu doesn't vanish under the pointer.
const sticky = ref(false);
const OPEN_MS = 120;
const CLOSE_MS = 250;
let timer: ReturnType<typeof setTimeout> | undefined;

function enter(): void {
  clearTimeout(timer);
  if (!open.value) timer = setTimeout(() => (open.value = true), OPEN_MS);
}
function leave(): void {
  clearTimeout(timer);
  if (sticky.value) return;
  timer = setTimeout(() => (open.value = false), CLOSE_MS);
}
function toggle(): void {
  clearTimeout(timer);
  open.value = !open.value;
  sticky.value = open.value;
}
function onHide(): void {
  open.value = false;
  sticky.value = false;
}
function dock(): void {
  open.value = false;
  sticky.value = false;
  docked.value = true;
}
onBeforeUnmount(() => clearTimeout(timer));
</script>

<template>
  <q-btn
    dense
    flat
    no-caps
    class="pinned-chip"
    :class="{ open }"
    aria-label="Pinned"
    @mouseenter="enter"
    @mouseleave="leave"
    @click="toggle"
  >
    <q-icon name="push_pin" size="16px" />
    <span class="pinned-count">{{ count }}</span>
    <q-menu
      v-model="open"
      no-parent-event
      anchor="bottom left"
      self="top left"
      :offset="[0, 4]"
      class="pinned-flyout"
      @hide="onHide"
    >
      <div
        class="pinned-flyout-body"
        @mouseenter="enter"
        @mouseleave="leave"
        @mousedown="sticky = true"
        @contextmenu="sticky = true"
      >
        <div class="row items-center no-wrap q-px-sm q-pt-xs">
          <div class="section-label col q-px-none"><q-icon name="push_pin" size="13px" />Pinned</div>
          <q-btn flat dense round size="sm" icon="vertical_align_top" aria-label="Dock pinned" @click="dock">
            <q-tooltip>Dock in the sidebar</q-tooltip>
          </q-btn>
        </div>
        <PinnedList class="q-pa-xs" @click="onHide" />
      </div>
    </q-menu>
  </q-btn>
</template>

<style scoped>
.pinned-chip {
  min-width: 44px;
  padding: 0 8px;
  border: 1px solid var(--pawn-border);
  border-radius: 999px;
  color: var(--pawn-muted);
}
.pinned-chip.open,
.pinned-chip:hover {
  color: var(--q-primary);
  border-color: var(--q-primary);
}
.pinned-count {
  margin-left: 4px;
  font-size: 0.75rem;
}
.pinned-flyout-body {
  width: 280px;
  max-height: 60vh;
}
</style>
