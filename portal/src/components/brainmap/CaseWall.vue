<script setup lang="ts">
// The case wall (docs/plans/BOARDS_V2.md, phase 5): one tile per board with
// its question, the claim it leans to and how sure, its last shift and state.
// Red string runs between boards that have the same cards on their walls
// (thicker for more). Boards that need you (stalled) come first.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, type BoardWall, type WallTile } from "@/api";
import { openBrainmap } from "@/router";
import { useTabsStore } from "@/stores/tabs";
import { notifyError } from "@/lib/errors";
import { relativeTime } from "@/lib/time";

const props = withDefaults(defineProps<{ tabId: string; active?: boolean }>(), { active: true });
const tabs = useTabsStore();

const wall = ref<BoardWall | null>(null);
const loading = ref(false);
const hover = ref<string | null>(null);
const grid = ref<HTMLElement | null>(null);
const centers = ref<Record<string, { x: number; y: number }>>({});
const size = ref({ w: 0, h: 0 });

const ORDER: Record<string, number> = { stalled: 0, open: 1, draft: 2, concluded: 3, dropped: 4 };
const STATE_LABEL: Record<string, string> = {
  stalled: "Needs you",
  open: "Open",
  draft: "Draft",
  concluded: "Concluded",
  dropped: "Dropped",
};
const CONF: Record<string, number> = { low: 1, medium: 2, high: 3 };

const tiles = computed<WallTile[]>(() =>
  [...(wall.value?.boards ?? [])].sort(
    (a, b) =>
      (ORDER[a.state] ?? 9) - (ORDER[b.state] ?? 9) ||
      Number(b.pinned) - Number(a.pinned) ||
      (b.updated_at ?? "").localeCompare(a.updated_at ?? ""),
  ),
);
const linksOf = computed(() => {
  const m = new Map<string, number>();
  for (const l of wall.value?.links ?? []) {
    m.set(l.a, (m.get(l.a) ?? 0) + 1);
    m.set(l.b, (m.get(l.b) ?? 0) + 1);
  }
  return m;
});
const counts = computed(() => {
  const c = { stalled: 0, open: 0, concluded: 0, draft: 0 } as Record<string, number>;
  for (const t of wall.value?.boards ?? []) c[t.state] = (c[t.state] ?? 0) + 1;
  return c;
});

async function load(): Promise<void> {
  loading.value = true;
  try {
    wall.value = await api().boardWall();
    tabs.setStatus(props.tabId, { title: "Case wall" });
    await nextTick();
    measure();
  } catch (e) {
    notifyError(e, "Could not load the case wall");
  } finally {
    loading.value = false;
  }
}

function measure(): void {
  const root = grid.value;
  if (!root) return;
  const box = root.getBoundingClientRect();
  const out: Record<string, { x: number; y: number }> = {};
  for (const el of root.querySelectorAll<HTMLElement>("[data-board]")) {
    const r = el.getBoundingClientRect();
    // Strings are pinned at the top of each tile, like the cork board.
    out[el.dataset.board!] = { x: r.left - box.left + r.width / 2, y: r.top - box.top + 4 };
  }
  centers.value = out;
  size.value = { w: root.scrollWidth, h: root.scrollHeight };
}

const strings = computed(() =>
  (wall.value?.links ?? [])
    .map((l) => {
      const a = centers.value[l.a];
      const b = centers.value[l.b];
      if (!a || !b) return null;
      const mx = (a.x + b.x) / 2;
      // Arc over the tiles, higher for longer strings.
      const my = Math.max(4, Math.min(a.y, b.y) - 18 - Math.hypot(a.x - b.x, a.y - b.y) / 10);
      return { ...l, d: `M ${a.x} ${a.y} Q ${mx} ${my} ${b.x} ${b.y}`, lit: hover.value === l.a || hover.value === l.b };
    })
    .filter((x): x is NonNullable<typeof x> => x !== null),
);

let ro: ResizeObserver | undefined;
onMounted(() => {
  void load();
  ro = new ResizeObserver(() => measure());
  if (grid.value) ro.observe(grid.value);
});
onBeforeUnmount(() => ro?.disconnect());
watch(
  () => props.active,
  (on) => {
    if (on) void load();
  },
);

const learning = computed(() => wall.value?.learning ?? null);
</script>

<template>
  <div class="case-wall">
    <header class="wall-head">
      <div class="t">CASE WALL</div>
      <span class="sum">
        <b v-if="counts.stalled" class="need">{{ counts.stalled }} need you</b>
        {{ counts.open }} open · {{ counts.draft }} draft · {{ counts.concluded }} concluded
      </span>
      <q-space />
      <span v-if="learning" class="learn">
        <q-icon name="school" size="14px" />
        Learnt from {{ learning.reject }} undo(s) and {{ learning.accept }} kept call(s)
        <template v-if="learning.ranker?.status === 'trained'"> · ranker AUC {{ learning.ranker.auc ?? "?" }}</template>
        <template v-else-if="learning.ranker?.needed"> · ranker needs {{ learning.ranker.needed }} labels</template>
        <q-tooltip>
          Undoing or overruling Pawn's board work teaches it; work nobody undid is a quiet yes after a week.
        </q-tooltip>
      </span>
      <q-btn flat dense round icon="refresh" :loading="loading" aria-label="Reload" @click="load" />
    </header>
    <div class="wall-scroll">
      <div ref="grid" class="wall-grid">
        <svg class="strings" :width="size.w" :height="size.h" aria-hidden="true">
          <path
            v-for="s in strings"
            :key="`${s.a}-${s.b}`"
            :d="s.d"
            :class="{ lit: s.lit }"
            :stroke-width="Math.min(1.5 + s.count, 6)"
          />
        </svg>
        <button
          v-for="t in tiles"
          :key="t.name"
          type="button"
          class="tile"
          :class="[`st-${t.state}`, { dim: hover && hover !== t.name }]"
          :data-board="t.name"
          @click="openBrainmap(t.name)"
          @mouseenter="hover = t.name"
          @mouseleave="hover = null"
        >
          <div class="top">
            <span class="state">{{ STATE_LABEL[t.state] ?? t.state }}</span>
            <span v-if="t.autonomy !== 'full'" class="auto">autonomy: {{ t.autonomy }}</span>
            <q-space />
            <span v-if="linksOf.get(t.name)" class="shared" title="Boards sharing cards with this one">
              <q-icon name="link" size="12px" />{{ linksOf.get(t.name) }}
            </span>
          </div>
          <div class="name">{{ t.title }}</div>
          <div v-if="t.question && t.question !== t.title" class="q">{{ t.question }}</div>
          <div v-if="t.ask" class="ask">Pawn asks: {{ t.ask }}</div>
          <div v-else-if="t.leading" class="lead">
            <span class="lbl">{{ t.state === "concluded" ? "Answer" : "Leaning" }}</span>
            {{ t.leading }}
            <span v-if="t.confidence" class="conf" :title="`${t.confidence} confidence`">
              <i v-for="i in 3" :key="i" :class="{ on: i <= (CONF[t.confidence] ?? 0) }" />
            </span>
          </div>
          <div v-else class="lead none">{{ t.state === "draft" ? "No question yet" : "No claim leads yet" }}</div>
          <div class="foot">
            <span>{{ t.cards }} card(s)</span>
            <span v-if="t.tray_count" class="tray">· {{ t.tray_count }} in the tray</span>
            <q-space />
            <span v-if="t.last_shift">
              last shift {{ t.last_shift.status }} {{ t.last_shift.at ? relativeTime(t.last_shift.at) : "" }}
            </span>
            <span v-else class="none">no shift yet</span>
          </div>
        </button>
        <div v-if="wall && !tiles.length" class="empty">
          No boards yet. Make one from the sidebar's Boards section, or spin one off a lasso on any board.
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.case-wall {
  height: 100%;
  display: flex;
  flex-direction: column;
  background: #050403;
  color: #dfe6ee;
}
.wall-head {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 14px;
  border-bottom: 1px solid rgba(92, 225, 255, 0.15);
  font-size: 12.5px;
}
.t {
  font-family: var(--pawn-mono, monospace);
  letter-spacing: 0.14em;
  color: #ffd23f;
  font-size: 12px;
}
.sum {
  color: rgba(220, 230, 240, 0.7);
}
.need {
  color: #ff9e3d;
  margin-right: 6px;
}
.learn {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  color: #c9a3ff;
  font-size: 12px;
}
.wall-scroll {
  flex: 1;
  overflow: auto;
}
.wall-grid {
  position: relative;
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 34px 26px;
  padding: 44px 22px 22px;
}
.strings {
  position: absolute;
  inset: 0;
  pointer-events: none;
  z-index: 2;
}
.strings path {
  fill: none;
  stroke: rgba(255, 59, 92, 0.45);
  stroke-linecap: round;
}
.strings path.lit {
  stroke: #ff3b5c;
  filter: drop-shadow(0 0 4px rgba(255, 59, 92, 0.7));
}
.tile {
  position: relative;
  z-index: 1;
  text-align: left;
  background: rgba(14, 18, 24, 0.96);
  border: 1px solid rgba(220, 230, 240, 0.14);
  border-top: 3px solid #5ce1ff;
  border-radius: 4px;
  color: inherit;
  padding: 10px 12px;
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-height: 140px;
  transition:
    opacity 0.15s,
    box-shadow 0.15s;
}
.tile::before {
  content: "";
  position: absolute;
  top: -1px;
  left: 50%;
  width: 9px;
  height: 9px;
  margin: -5px 0 0 -4.5px;
  border-radius: 50%;
  background: #ff3b5c;
  box-shadow: 0 0 6px rgba(255, 59, 92, 0.7);
}
.tile:hover {
  box-shadow: 0 0 18px rgba(92, 225, 255, 0.2);
}
.tile.dim {
  opacity: 0.55;
}
.st-stalled {
  border-top-color: #ff9e3d;
}
.st-concluded {
  border-top-color: #ffd23f;
}
.st-draft {
  border-top-color: #8fa3b8;
}
.st-open {
  border-top-color: #3dffb0;
}
.top {
  display: flex;
  align-items: center;
  gap: 6px;
}
.state,
.auto {
  font-family: var(--pawn-mono, monospace);
  font-size: 10px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  opacity: 0.8;
}
.st-stalled .state {
  color: #ff9e3d;
}
.st-concluded .state {
  color: #ffd23f;
}
.st-open .state {
  color: #3dffb0;
}
.auto {
  color: #c9a3ff;
}
.shared {
  display: inline-flex;
  align-items: center;
  gap: 2px;
  color: #ff6b84;
  font-size: 11px;
}
.name {
  font-size: 14.5px;
  font-weight: 600;
}
.q {
  font-size: 12.5px;
  color: rgba(223, 230, 238, 0.75);
}
.ask {
  font-size: 12.5px;
  color: #ffd2a6;
}
.lead {
  font-size: 12.5px;
}
.lead .lbl {
  font-family: var(--pawn-mono, monospace);
  font-size: 10px;
  color: #ffd23f;
  margin-right: 4px;
}
.none {
  color: rgba(220, 230, 240, 0.45);
}
.conf {
  display: inline-flex;
  gap: 2px;
  margin-left: 4px;
  vertical-align: middle;
}
.conf i {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  border: 1px solid #ffd23f;
}
.conf i.on {
  background: #ffd23f;
}
.foot {
  margin-top: auto;
  display: flex;
  gap: 4px;
  font-size: 11px;
  color: rgba(220, 230, 240, 0.55);
}
.tray {
  color: #ffd23f;
}
.empty {
  grid-column: 1 / -1;
  color: rgba(220, 230, 240, 0.55);
  padding: 30px;
  text-align: center;
}
</style>
