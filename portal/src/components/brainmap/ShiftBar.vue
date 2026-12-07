<script setup lang="ts">
// Pawn's shifts on a board (docs/plans/BOARDS_V2.md, phase 3), in the strip
// above the board: the board's state, what Pawn is doing right now (with
// Pause), Work this board, Reopen, the board's autonomy, and its Sources
// (which sites shifts may read, phase 4).
//
// It polls the board's latest shift: every few seconds while one runs, and
// slowly otherwise, so an intake shift started by a drop shows up too. When
// a shift ends the board reloads.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type BoardAutonomy, type BoardShift } from "@/api";
import { useBoardsStore } from "@/stores/boards";
import { useBrainmapStore } from "@/stores/brainmap";
import { notifyError } from "@/lib/errors";
import BoardSourcesDialog from "./BoardSourcesDialog.vue";

const props = withDefaults(defineProps<{ board: string; active?: boolean }>(), { active: true });
const emit = defineEmits<{ finished: [shift: BoardShift] }>();

const boards = useBoardsStore();
const store = useBrainmapStore(props.board);
const row = computed(() => boards.byName.get(props.board) ?? null);
const state = computed(() => store.meta?.state ?? row.value?.state ?? "draft");
const autonomy = computed<BoardAutonomy | null>(() => row.value?.autonomy ?? store.meta?.autonomy ?? null);

const latest = ref<BoardShift | null>(null);
const sourcesOpen = ref(false);
const sourcesLabel = computed(() => {
  const src = row.value?.sources;
  if (src?.mode === "allow_only") return `Sources: ${src.allow.length} only`;
  if (src?.deny?.length) return `Sources: ${src.deny.length} blocked`;
  return "Sources: open";
});
const busy = ref(false);
const working = computed(() => latest.value?.status === "running" || latest.value?.status === "queued");

const STATE_LABEL: Record<string, string> = {
  draft: "Draft",
  open: "Open",
  stalled: "Stalled",
  concluded: "Concluded",
  dropped: "Dropped",
};
const STATE_TIP: Record<string, string> = {
  draft: "No question yet: Pawn sorts it into themes and proposes one.",
  open: "Pawn works it at night, after a drop, and when you ask.",
  stalled: "Nothing moved for a few shifts: Pawn needs you. Night shifts skip it.",
  concluded: "Pawn reached a verdict. New evidence against it reopens the board.",
  dropped: "Dropped: nobody works it.",
};
const AUTONOMY: { id: BoardAutonomy | ""; label: string; tip: string }[] = [
  { id: "full", label: "Full", tip: "Pawn sorts, rates, adds and retires claims, concludes. Everything is logged and undoable." },
  { id: "propose", label: "Propose", tip: "Pawn's placements wait as ghosts and its claims as hunches." },
  { id: "off", label: "Off", tip: "No shifts. Drops just wait in the tray." },
  { id: "", label: "Default", tip: "Follow Settings → Boards." },
];

let timer: ReturnType<typeof setTimeout> | undefined;

async function poll(): Promise<void> {
  clearTimeout(timer);
  try {
    const { shifts } = await api().boardShifts(props.board, 1);
    const next = shifts[0] ?? null;
    const was = working.value;
    const prevId = latest.value?.id;
    latest.value = next;
    if (next && (was || (prevId && prevId !== next.id)) && !working.value) {
      // A shift just ended: show what it did.
      await store.load();
      boards.upsert(await api().getBoard(props.board));
      emit("finished", next);
    }
  } catch {
    /* the board may be gone; the panel reports that */
  }
  if (props.active) timer = setTimeout(poll, working.value ? 2500 : 20000);
}

onMounted(poll);
onBeforeUnmount(() => clearTimeout(timer));
watch(
  () => props.active,
  (on) => {
    if (on) void poll();
    else clearTimeout(timer);
  },
);

async function work(): Promise<void> {
  busy.value = true;
  try {
    latest.value = await api().startBoardShift(props.board);
    if (!working.value) {
      // The mock (and a skipped shift) finish at once.
      await store.load();
      boards.upsert(await api().getBoard(props.board));
      emit("finished", latest.value);
    }
    void poll();
  } catch (e) {
    notifyError(e, "Could not start a shift");
  } finally {
    busy.value = false;
  }
}

async function pause(): Promise<void> {
  busy.value = true;
  try {
    latest.value = await api().stopBoardShift(props.board);
    Notify.create({ message: "Paused. What Pawn did so far stays (undo it in the log).", position: "bottom-right" });
    await store.load();
  } catch (e) {
    notifyError(e, "Could not pause the shift");
  } finally {
    busy.value = false;
  }
}

async function reopen(): Promise<void> {
  try {
    boards.upsert(await api().reopenBoard(props.board));
    await store.load();
  } catch (e) {
    notifyError(e, "Could not reopen the board");
  }
}

async function setAutonomy(a: BoardAutonomy | ""): Promise<void> {
  const b = await boards.patch(props.board, { autonomy: a });
  if (b) await store.load();
}

const autonomyLabel = computed(() => {
  const a = autonomy.value;
  return a ? AUTONOMY.find((x) => x.id === a)?.label : "Default";
});
</script>

<template>
  <div class="shift-bar">
    <span class="state" :class="`st-${state}`">
      {{ STATE_LABEL[state] ?? state }}
      <q-tooltip>{{ STATE_TIP[state] ?? "" }}</q-tooltip>
    </span>
    <template v-if="working">
      <q-spinner-dots size="16px" color="cyan-4" />
      <span class="progress ellipsis">Pawn is working: {{ latest?.progress || "starting" }}…</span>
      <button type="button" class="act" :disabled="busy" @click="pause">
        <q-icon name="pause" size="14px" />Pause
        <q-tooltip>Stop the shift now and keep what it did</q-tooltip>
      </button>
    </template>
    <template v-else>
      <button
        v-if="state === 'concluded' || state === 'stalled'"
        type="button"
        class="act"
        @click="reopen"
      >
        <q-icon name="replay" size="14px" />Reopen
      </button>
      <button type="button" class="act work" :disabled="busy || autonomy === 'off'" @click="work">
        <q-icon name="play_arrow" size="14px" />Work this board
        <q-tooltip>
          {{ autonomy === "off" ? "Autonomy is off on this board" : "A full shift now: search, sort the tray, rate, weigh the claims" }}
        </q-tooltip>
      </button>
      <span v-if="latest && latest.ended_at" class="last ellipsis">
        Last shift: {{ latest.status }}
      </span>
    </template>
    <button type="button" class="act" @click="sourcesOpen = true">
      <q-icon name="public" size="14px" />{{ sourcesLabel }}
      <q-tooltip>Which sites Pawn may read for this board, and how many pages per shift</q-tooltip>
    </button>
    <BoardSourcesDialog v-model="sourcesOpen" :board="board" />
    <q-btn-dropdown dense flat no-caps size="sm" class="autonomy" :label="`Autonomy: ${autonomyLabel}`">
      <q-list dense dark class="bm-menu">
        <q-item v-for="a in AUTONOMY" :key="a.id" v-close-popup clickable @click="setAutonomy(a.id)">
          <q-item-section>
            <q-item-label>{{ a.label }}</q-item-label>
            <q-item-label caption>{{ a.tip }}</q-item-label>
          </q-item-section>
          <q-item-section v-if="(autonomy ?? '') === a.id" side><q-icon name="check" size="16px" /></q-item-section>
        </q-item>
      </q-list>
    </q-btn-dropdown>
  </div>
</template>

<style scoped>
.shift-bar {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
  font-size: 12px;
  color: rgba(220, 230, 240, 0.8);
}
.state {
  font-family: var(--pawn-mono, monospace);
  font-size: 10.5px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 1px 6px;
  border-radius: 3px;
  border: 1px solid rgba(220, 230, 240, 0.3);
}
.st-open {
  color: #3dffb0;
  border-color: rgba(61, 255, 176, 0.5);
}
.st-stalled {
  color: #ff9e3d;
  border-color: rgba(255, 158, 61, 0.6);
}
.st-concluded {
  color: #ffd23f;
  border-color: rgba(255, 210, 63, 0.6);
}
.progress {
  color: #5ce1ff;
  max-width: 320px;
}
.last {
  opacity: 0.55;
  max-width: 160px;
}
.act {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  background: none;
  border: 1px solid rgba(220, 230, 240, 0.25);
  color: rgba(220, 230, 240, 0.85);
  border-radius: 3px;
  font-size: 12px;
  padding: 1px 8px;
  cursor: pointer;
}
.act.work {
  border-color: rgba(92, 225, 255, 0.5);
  color: #5ce1ff;
}
.act:disabled {
  opacity: 0.4;
  cursor: default;
}
.autonomy {
  color: rgba(220, 230, 240, 0.7);
}
</style>
