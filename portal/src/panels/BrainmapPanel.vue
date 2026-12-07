<script setup lang="ts">
// Brainmap tool tab: one tab per board (`brainmap:{board}`). The board is
// always cyberpunk, whatever the portal skin. `?focus=` flies to a card.
// User boards dock their board chat on the right (C toggles it): it sees the
// board and the selected cards, and proposes ghosts the user accepts or burns.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, type BoardView, type Chat } from "@/api";
import { useTabsStore } from "@/stores/tabs";
import { useBoardsStore } from "@/stores/boards";
import { useBrainmapStore } from "@/stores/brainmap";
import { brainmapRoute, openBrainmap } from "@/router";
import { notifyError } from "@/lib/errors";
import { loadJson, saveJson } from "@/lib/storage";
import BrainBoard from "@/components/brainmap/BrainBoard.vue";
import ChatPanel from "@/panels/ChatPanel.vue";
import BoardDesk from "@/components/brainmap/BoardDesk.vue";
import CaseFile from "@/components/brainmap/CaseFile.vue";
import EntryBanner from "@/components/style/EntryBanner.vue";
import ShiftBar from "@/components/brainmap/ShiftBar.vue";

const props = withDefaults(defineProps<{ board: string; tabId: string; active?: boolean }>(), { active: true });
const tabs = useTabsStore();
const boards = useBoardsStore();
const store = useBrainmapStore(props.board);

const focus = computed(() => (brainmapRoute.board === props.board ? brainmapRoute.focus : ""));
const custom = computed(() => props.board !== "items");
const BOARD_ICON: Record<string, string> = { manual: "dashboard", lens: "filter_alt", question: "bedtime" };
const boardRow = computed(() => boards.byName.get(props.board) ?? null);
const showMuted = computed(() => Boolean(boardRow.value?.spec?.include_muted));

/** Lens boards leave muted sessions out; this brings them back on purpose. */
async function toggleMuted(): Promise<void> {
  const b = boardRow.value;
  if (!b) return;
  const updated = await boards.patch(b.name, { spec: { ...(b.spec ?? {}), include_muted: !showMuted.value } });
  if (updated) await store.load();
}

function setTitle(title: string): void {
  tabs.setStatus(props.tabId, { title });
}

// ── views: Case (the case file), Matrix (evidence × claims), Web (the wall) ──
// A question board opens as a case file; others on the wall. The board
// remembers the last view (V cycles).
const VIEWS: { id: BoardView; icon: string; label: string; tip: string }[] = [
  { id: "case", icon: "view_column", label: "Case", tip: "The question, its claims, and the evidence for and against each" },
  { id: "matrix", icon: "grid_on", label: "Matrix", tip: "Evidence × claims: which facts tell the claims apart" },
  { id: "web", icon: "hub", label: "Web", tip: "The cork wall: every card and string, free to explore" },
];
const picked = ref<BoardView | null>(null);
const view = computed<BoardView>(() => {
  if (!custom.value) return "web";
  const v = picked.value ?? boardRow.value?.view ?? store.meta?.view;
  if (v) return v;
  return (boardRow.value?.kind ?? store.meta?.kind) === "question" ? "case" : "web";
});

function setView(v: BoardView, focusId = ""): void {
  if (focusId) openBrainmap(props.board, focusId);
  if (v === view.value) return;
  picked.value = v;
  void boards.patch(props.board, { view: v });
}

// ── the desk: tray, activity log, discarded pile (T) ──────────────────────
const deskOpen = ref(loadJson<boolean>(`brainmap.${props.board}.desk`, false));
watch(deskOpen, (on) => saveJson(`brainmap.${props.board}.desk`, on));
const trayCount = computed(() => store.meta?.tray_count ?? 0);

// ── docked board chat ─────────────────────────────────────────────────────
const saved = loadJson<{ open: boolean; width: number }>(`brainmap.${props.board}.chat`, { open: true, width: 400 });
const chatOpen = ref(saved.open);
const chatWidth = ref(Math.min(Math.max(saved.width, 300), 720));
const chat = ref<Chat | null>(null);
const ensuring = ref(false);
const firstPrompt = ref("");

watch([chatOpen, chatWidth], () =>
  saveJson(`brainmap.${props.board}.chat`, { open: chatOpen.value, width: chatWidth.value }),
);

async function ensureChat(): Promise<void> {
  if (chat.value || ensuring.value || !custom.value) return;
  ensuring.value = true;
  try {
    chat.value = await api().boardChat(props.board);
    firstPrompt.value = boards.takePrompt(props.board);
  } catch (e) {
    notifyError(e, "Could not open the board chat");
  } finally {
    ensuring.value = false;
  }
}

watch(
  () => chatOpen.value && custom.value && store.loaded,
  (on) => {
    if (on) void ensureChat();
  },
  { immediate: true },
);

function onKey(ev: KeyboardEvent): void {
  if (!props.active || !custom.value) return;
  const t = ev.target as HTMLElement;
  if (t.closest("input, textarea, [contenteditable=true]")) return;
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
  if (ev.key === "c") {
    chatOpen.value = !chatOpen.value;
    ev.preventDefault();
  } else if (ev.key === "t") {
    deskOpen.value = !deskOpen.value;
    ev.preventDefault();
  } else if (ev.key === "v") {
    const i = VIEWS.findIndex((x) => x.id === view.value);
    setView(VIEWS[(i + 1) % VIEWS.length].id);
    ev.preventDefault();
  }
}
onMounted(() => window.addEventListener("keydown", onKey));
onBeforeUnmount(() => window.removeEventListener("keydown", onKey));

let dragStart: { x: number; w: number } | null = null;
function startResize(ev: PointerEvent): void {
  dragStart = { x: ev.clientX, w: chatWidth.value };
  (ev.currentTarget as HTMLElement).setPointerCapture(ev.pointerId);
}
function moveResize(ev: PointerEvent): void {
  if (!dragStart) return;
  chatWidth.value = Math.min(720, Math.max(300, dragStart.w - (ev.clientX - dragStart.x)));
}
function endResize(): void {
  dragStart = null;
}

const selectedTitles = computed(() =>
  [...store.selection].map((id) => store.nodeById.get(id)?.title ?? id).filter(Boolean),
);
</script>

<template>
  <div class="brainmap-shell">
  <EntryBanner
    v-if="custom"
    kind="board"
    :ref-id="board"
    :title="boardRow?.title"
    :default-icon="BOARD_ICON[boardRow?.kind ?? 'manual'] ?? 'dashboard'"
  />
  <div v-if="custom" class="view-strip">
    <div class="views" role="tablist">
      <button
        v-for="v in VIEWS"
        :key="v.id"
        type="button"
        role="tab"
        :aria-selected="view === v.id"
        :class="{ on: view === v.id }"
        @click="setView(v.id)"
      >
        <q-icon :name="v.icon" size="15px" />{{ v.label }}
        <q-tooltip>{{ v.tip }} (V)</q-tooltip>
      </button>
    </div>
    <ShiftBar :board="board" :active="active" class="shifts" />
  </div>
  <div class="brainmap-panel" :class="{ 'with-chat': custom && chatOpen }">
    <div class="board-area">
      <CaseFile
        v-if="view !== 'web'"
        :board="board"
        :mode="view"
        :active="active"
        @title="setTitle"
        @web="(id) => setView('web', id)"
      />
      <BrainBoard v-else :board="board" :focus="focus" :active="active" @title="setTitle" />
      <BoardDesk v-if="custom && deskOpen" :board="board" @close="deskOpen = false" />
      <q-btn
        v-if="custom && !deskOpen"
        class="desk-toggle"
        :class="{ waiting: trayCount > 0 }"
        dense
        unelevated
        no-caps
        icon="inbox"
        :label="trayCount ? `Tray · ${trayCount}` : 'Tray'"
        @click="deskOpen = true"
      >
        <q-tooltip>
          {{ trayCount ? `${trayCount} card(s) dropped here wait to be sorted` : "The tray, the activity log and the discarded pile" }} (T)
        </q-tooltip>
      </q-btn>
      <q-btn
        v-if="boardRow?.kind === 'lens'"
        class="muted-toggle"
        :class="{ on: showMuted }"
        dense
        unelevated
        no-caps
        :icon="showMuted ? 'volume_up' : 'volume_off'"
        :label="showMuted ? 'Muted shown' : 'Muted hidden'"
        @click="toggleMuted"
      >
        <q-tooltip>
          {{ showMuted ? "Hide muted sessions, items and subjects again" : "Bring muted sessions, items and subjects onto this lens" }}
        </q-tooltip>
      </q-btn>
      <q-btn
        v-if="custom"
        class="chat-toggle"
        dense
        unelevated
        no-caps
        :icon="chatOpen ? 'chevron_right' : 'forum'"
        :label="chatOpen ? '' : 'Board chat'"
        @click="chatOpen = !chatOpen"
      >
        <q-tooltip>{{ chatOpen ? "Hide the board chat (C)" : "Talk about this board (C)" }}</q-tooltip>
      </q-btn>
    </div>
    <template v-if="custom && chatOpen">
      <div class="resizer" @pointerdown="startResize" @pointermove="moveResize" @pointerup="endResize" />
      <aside class="board-chat" :style="{ width: `${chatWidth}px` }">
        <div class="sel-strip">
          <template v-if="selectedTitles.length">
            <q-icon name="select_all" size="14px" />
            Asking about {{ selectedTitles.length }} card{{ selectedTitles.length > 1 ? "s" : "" }}:
            <span class="ellipsis-1">{{ selectedTitles.slice(0, 3).join(" · ") }}{{ selectedTitles.length > 3 ? " …" : "" }}</span>
          </template>
          <template v-else>Click or shift-click cards to ask about them; the chat sees the whole board.</template>
        </div>
        <ChatPanel v-if="chat" :id="chat.id" :board="board" :initial-prompt="firstPrompt" class="chat-body" />
        <div v-else class="col flex flex-center"><q-spinner size="28px" /></div>
      </aside>
    </template>
  </div>
  </div>
</template>

<style scoped>
.brainmap-shell {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  background: #050403;
}
.view-strip {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 4px 10px;
  background: #07090c;
  border-bottom: 1px solid rgba(92, 225, 255, 0.15);
}
.shifts {
  margin-left: auto;
}
.views {
  display: inline-flex;
  border: 1px solid rgba(92, 225, 255, 0.3);
  border-radius: 4px;
  overflow: hidden;
}
.views button {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 10px;
  font-size: 12px;
  background: none;
  border: none;
  color: rgba(220, 230, 240, 0.7);
  cursor: pointer;
}
.views button + button {
  border-left: 1px solid rgba(92, 225, 255, 0.2);
}
.views button.on {
  background: rgba(92, 225, 255, 0.16);
  color: #5ce1ff;
}
.brainmap-panel {
  position: relative;
  flex: 1;
  min-height: 0;
  display: flex;
  background: #050403;
}
.board-area {
  position: relative;
  flex: 1;
  min-width: 0;
}
.chat-toggle {
  position: absolute;
  right: 12px;
  bottom: 12px;
  z-index: 6;
  color: #5ce1ff;
  background: rgba(5, 8, 12, 0.9);
  border: 1px solid rgba(92, 225, 255, 0.4);
}
.desk-toggle {
  position: absolute;
  left: 12px;
  bottom: 12px;
  z-index: 6;
  color: rgba(220, 230, 240, 0.75);
  background: rgba(5, 8, 12, 0.9);
  border: 1px solid rgba(220, 230, 240, 0.25);
}
.desk-toggle.waiting {
  color: #ffd23f;
  border-color: rgba(255, 210, 63, 0.55);
}
.muted-toggle {
  position: absolute;
  right: 12px;
  bottom: 52px;
  z-index: 6;
  color: rgba(220, 230, 240, 0.7);
  background: rgba(5, 8, 12, 0.9);
  border: 1px solid rgba(220, 230, 240, 0.25);
}
.muted-toggle.on {
  color: #ffcf5c;
  border-color: rgba(255, 207, 92, 0.5);
}
.resizer {
  width: 5px;
  cursor: col-resize;
  background: rgba(92, 225, 255, 0.12);
}
.resizer:hover {
  background: rgba(92, 225, 255, 0.35);
}
.board-chat {
  display: flex;
  flex-direction: column;
  min-width: 300px;
  background: var(--pawn-bg, #fff);
  color: var(--pawn-fg, inherit);
}
.chat-body {
  flex: 1 1 0;
  min-height: 0;
  height: auto !important;
}
.sel-strip {
  display: flex;
  gap: 6px;
  align-items: center;
  padding: 6px 12px;
  font-size: 12px;
  opacity: 0.8;
  border-bottom: 1px solid var(--pawn-border, rgba(0, 0, 0, 0.1));
}
</style>
