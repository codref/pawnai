<script setup lang="ts">
// The board's desk (docs/plans/BOARDS_V2.md, phase 1), a drawer over the
// board's left edge (T toggles it):
// - Tray: cards dropped on the board (picker, Inbox, lens) that are not on the
//   wall yet. Place them, or discard them with a reason.
// - Activity: everything done on the board, by you or by Pawn, newest first,
//   with Undo where the action can be reversed.
// - Discarded: what was thrown out and why; restore puts it back in the tray.
// - Shifts: Pawn's working sessions on the board (phase 3), each with its
//   report and Undo shift.
import { computed, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type BoardLogEntry, type BoardShift, type TrayCard } from "@/api";
import MarkdownView from "@/components/MarkdownView.vue";
import { useBrainmapStore } from "@/stores/brainmap";
import { useBoardsStore } from "@/stores/boards";
import { notifyError } from "@/lib/errors";
import { kindMeta } from "@/lib/brainmap/boards";
import { relativeTime } from "@/lib/time";

const props = defineProps<{ board: string }>();
const emit = defineEmits<{ close: [] }>();

const store = useBrainmapStore(props.board);
const boards = useBoardsStore();

type Tab = "tray" | "activity" | "discarded" | "shifts";
const tab = ref<Tab>("tray");
const tray = ref<TrayCard[]>([]);
const discarded = ref<TrayCard[]>([]);
const log = ref<BoardLogEntry[]>([]);
const shifts = ref<BoardShift[]>([]);
const openShift = ref<string | null>(null);
const more = ref(true);
const loading = ref(false);
const busy = ref(false);
const picked = ref<Set<string>>(new Set());

const REASONS = ["off topic", "duplicate", "noise", "already known"];
const PAGE = 60;

const trayCount = computed(() => store.meta?.tray_count ?? tray.value.length);

async function loadTab(which: Tab = tab.value): Promise<void> {
  loading.value = true;
  try {
    if (which === "shifts") {
      shifts.value = (await api().boardShifts(props.board, 30)).shifts;
      if (!openShift.value && shifts.value[0]) openShift.value = shifts.value[0].id;
    } else if (which === "activity") {
      log.value = (await api().boardLog(props.board, { limit: PAGE })).entries;
      more.value = log.value.length >= PAGE;
    } else {
      const cards = (await api().boardTray(props.board, which)).cards;
      if (which === "tray") tray.value = cards;
      else discarded.value = cards;
    }
  } catch (e) {
    notifyError(e, "Could not load the board's desk");
  } finally {
    loading.value = false;
  }
}

async function loadMore(): Promise<void> {
  const last = log.value[log.value.length - 1];
  if (!last) return;
  const page = (await api().boardLog(props.board, { limit: PAGE, before: last.at })).entries;
  log.value = [...log.value, ...page];
  more.value = page.length >= PAGE;
}

watch(tab, (t) => {
  picked.value = new Set();
  void loadTab(t);
}, { immediate: true });
// The graph reloads after drops, lens refreshes and gestures: keep the desk current.
watch(() => [store.meta?.tray_count, store.graph], () => void loadTab(), { flush: "post" });

async function sort(refs: string[], to: "place" | "discard" | "tray", why?: string): Promise<void> {
  if (!refs.length || busy.value) return;
  busy.value = true;
  try {
    boards.upsert(await api().sortBoardTray(props.board, refs, to, why));
    picked.value = new Set();
    await store.load(); // the desk reloads with the graph
    const n = refs.length > 1 ? `${refs.length} cards` : "it";
    const done = { place: `Placed ${n} on the wall.`, discard: `Discarded ${n}.`, tray: `Put ${n} back in the tray.` }[to];
    Notify.create({ message: done, position: "bottom-right", timeout: 1500 });
  } catch (e) {
    notifyError(e, "Could not sort the tray");
  } finally {
    busy.value = false;
  }
}

async function undo(entry: BoardLogEntry): Promise<void> {
  busy.value = true;
  try {
    const res = await api().undoBoardLog(props.board, entry.id);
    Notify.create({ message: res.receipt, position: "bottom-right", timeout: 2000 });
    await store.load();
  } catch (e) {
    notifyError(e, "Could not undo it");
  } finally {
    busy.value = false;
  }
}

async function undoShift(sh: BoardShift): Promise<void> {
  busy.value = true;
  try {
    const res = await api().undoBoardShift(props.board, sh.id);
    const kept = res.kept.length ? ` ${res.kept.length} kept: you changed them since.` : "";
    Notify.create({ message: `Undid ${res.undone} step(s) of the shift.${kept}`, position: "bottom-right" });
    await store.load();
    await loadTab("shifts");
  } catch (e) {
    notifyError(e, "Could not undo the shift");
  } finally {
    busy.value = false;
  }
}

const TRIGGER: Record<string, string> = { drop: "After a drop", manual: "You asked", night: "Night shift" };

function shiftLine(sh: BoardShift): string {
  const s = sh.stats ?? {};
  const parts: string[] = [];
  if (s.placed) parts.push(`${s.placed} placed`);
  if (s.merged) parts.push(`${s.merged} merged`);
  if (s.discarded) parts.push(`${s.discarded} discarded`);
  if (s.rated) parts.push(`${s.rated} rated`);
  if (s.proposed) parts.push(`${s.proposed} proposed`);
  if (s.claims_added?.length) parts.push(`+${s.claims_added.length} claim(s)`);
  if (s.claims_retired?.length) parts.push(`${s.claims_retired.length} retired`);
  return parts.join(" · ") || (sh.status === "running" ? sh.progress || "working" : "nothing moved");
}

function toggle(ref_: string): void {
  const next = new Set(picked.value);
  if (next.has(ref_)) next.delete(ref_);
  else next.add(ref_);
  picked.value = next;
}

const cards = computed(() => (tab.value === "discarded" ? discarded.value : tray.value));
const pickedRefs = computed(() => cards.value.filter((c) => picked.value.has(c.ref)).map((c) => c.ref));

// ── activity labels ──────────────────────────────────────────────────────
const ACTION: Record<string, string> = {
  create: "made the board",
  drop: "dropped in the tray",
  place: "placed on the wall",
  discard: "discarded",
  remove: "took off the board",
  restore: "put back in the tray",
  note_add: "added a note",
  note_remove: "removed a note",
  tie: "tied a string",
  cut: "cut a string",
  ghost_tie: "tied a suggested string",
  ghost_snip: "snipped a suggestion",
  lasso: "grouped cards",
  proposal_accept: "accepted a proposal",
  proposal_reject: "burned a proposal",
  lens_edit: "changed the lens",
  link: "linked evidence",
  hunch: "had a hunch",
  night_note: "wrote the night note",
  merge: "merged a restatement",
  rate: "rated evidence",
  claim_add: "added a claim",
  claim_retire: "retired a claim",
  question_set: "set the question",
  conclude: "concluded the board",
  stall: "marked the board stalled",
  reopen: "reopened the board",
  verdict: "weighed the claims",
  shift_report: "filed a shift report",
  autonomy: "changed autonomy",
  page_read: "read a page",
  page_refused: "skipped a page (Sources)",
  sources: "changed the board's sources",
  split: "split the question into new boards",
  budget: "changed the board's limits",
};

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

async function neverSite(e: BoardLogEntry): Promise<void> {
  if (!e.url) return;
  busy.value = true;
  try {
    boards.upsert(await api().denyBoardSource(props.board, e.url));
    Notify.create({ message: `Pawn will not read ${hostOf(e.url)} for this board.`, position: "bottom-right", timeout: 2500 });
    await loadTab("activity");
  } catch (err) {
    notifyError(err, "Could not block the site");
  } finally {
    busy.value = false;
  }
}

const titles = computed(() => {
  const m = new Map<string, string>();
  for (const c of [...tray.value, ...discarded.value]) if (c.node) m.set(c.ref, c.node.title);
  for (const n of store.graph.nodes) m.set(n.id, n.title);
  return m;
});

function targetTitle(e: BoardLogEntry): string {
  const a = (e.after ?? e.before ?? {}) as Record<string, unknown>;
  const note = a.note as { title?: string } | undefined;
  const fromRow = (note?.title ?? a.text ?? a.title) as string | undefined;
  if (e.target_ref) return titles.value.get(e.target_ref) ?? fromRow ?? e.target_ref;
  return fromRow ?? "";
}

function cardKind(c: TrayCard): string {
  if (!c.node) return "gone";
  return kindMeta(c.node.kind).label;
}
</script>

<template>
  <aside class="bm-desk" @pointerdown.stop @wheel.stop>
    <header class="desk-head">
      <button type="button" :class="{ on: tab === 'tray' }" @click="tab = 'tray'">TRAY <b>{{ trayCount }}</b></button>
      <button type="button" :class="{ on: tab === 'activity' }" @click="tab = 'activity'">ACTIVITY</button>
      <button type="button" :class="{ on: tab === 'discarded' }" @click="tab = 'discarded'">DISCARDED</button>
      <button type="button" :class="{ on: tab === 'shifts' }" @click="tab = 'shifts'">SHIFTS</button>
      <span class="sp" />
      <q-btn flat dense round size="sm" icon="close" aria-label="Close the desk (T)" @click="emit('close')" />
    </header>

    <!-- Tray and discarded pile -->
    <template v-if="tab === 'shifts'">
      <div class="desk-hint">Pawn's shifts on this board. Undo shift reverses everything one did, except what you changed since.</div>
      <div class="desk-list">
        <div v-for="sh in shifts" :key="sh.id" class="desk-shift" :class="[`sh-${sh.status}`, { open: openShift === sh.id }]">
          <div class="sh-head" @click="openShift = openShift === sh.id ? null : sh.id">
            <q-icon :name="sh.trigger === 'night' ? 'bedtime' : sh.trigger === 'drop' ? 'move_to_inbox' : 'play_arrow'" size="14px" />
            <b>{{ TRIGGER[sh.trigger] ?? sh.trigger }}</b>
            <span class="status">{{ sh.status }}</span>
            <span class="when">{{ relativeTime(sh.ended_at || sh.started_at || "") }}</span>
          </div>
          <div class="sh-line">{{ shiftLine(sh) }}</div>
          <div v-if="sh.error" class="why">{{ sh.error }}</div>
          <template v-if="openShift === sh.id">
            <MarkdownView v-if="sh.report_md" class="sh-report" :source="sh.report_md" />
            <q-btn
              v-if="sh.status === 'done' || sh.status === 'stopped'"
              flat
              dense
              no-caps
              size="sm"
              icon="undo"
              label="Undo shift"
              :disable="busy"
              class="undo"
              @click="undoShift(sh)"
            />
          </template>
        </div>
        <div v-if="!shifts.length && !loading" class="desk-empty">
          No shifts yet. Pawn works the board at night, after a drop, or when you press Work this board.
        </div>
      </div>
    </template>
    <template v-else-if="tab !== 'activity'">
      <div class="desk-hint">
        <template v-if="tab === 'tray'">
          Dropped here, not on the wall yet. Place what belongs; discard the rest with a reason.
        </template>
        <template v-else>Thrown out, with why. A lens never brings these back; you can.</template>
      </div>
      <div v-if="cards.length" class="desk-bulk">
        <template v-if="pickedRefs.length">
          <b>{{ pickedRefs.length }}</b> picked
          <template v-if="tab === 'tray'">
            <button type="button" :disabled="busy" @click="sort(pickedRefs, 'place')">Place</button>
            <button type="button" :disabled="busy">
              Discard
              <q-menu dark auto-close>
                <q-list dense>
                  <q-item v-for="r in REASONS" :key="r" clickable @click="sort(pickedRefs, 'discard', r)">
                    <q-item-section>{{ r }}</q-item-section>
                  </q-item>
                </q-list>
              </q-menu>
            </button>
          </template>
          <template v-else>
            <button type="button" :disabled="busy" @click="sort(pickedRefs, 'tray')">Restore</button>
            <button type="button" :disabled="busy" @click="sort(pickedRefs, 'place')">Place</button>
          </template>
          <button type="button" @click="picked = new Set()">Clear</button>
        </template>
        <template v-else-if="tab === 'tray'">
          <button type="button" :disabled="busy" @click="sort(cards.map((c) => c.ref), 'place')">Place all {{ cards.length }}</button>
          <span class="muted">or pick cards</span>
        </template>
      </div>
      <div class="desk-list">
        <div v-for="c in cards" :key="c.ref" class="desk-card" :class="{ picked: picked.has(c.ref), gone: !c.node }">
          <q-checkbox dense dark size="xs" :model-value="picked.has(c.ref)" @update:model-value="toggle(c.ref)" />
          <div class="body" @click="toggle(c.ref)">
            <div class="kind">
              {{ cardKind(c) }}
              <span class="by">· {{ c.added_by === "user" ? "you" : c.added_by }} · {{ relativeTime(c.decided_at || c.created_at || "") }}</span>
            </div>
            <div class="title">{{ c.node?.title || c.ref }}</div>
            <div v-if="c.why" class="why">{{ c.why }}</div>
          </div>
          <div class="acts">
            <template v-if="tab === 'tray'">
              <q-btn flat dense round size="sm" icon="push_pin" :disable="busy || !c.node" aria-label="Place on the wall" @click="sort([c.ref], 'place')">
                <q-tooltip>Place on the wall</q-tooltip>
              </q-btn>
              <q-btn flat dense round size="sm" icon="delete_outline" :disable="busy" aria-label="Discard">
                <q-tooltip>Discard, with a reason</q-tooltip>
                <q-menu dark auto-close>
                  <q-list dense>
                    <q-item v-for="r in REASONS" :key="r" clickable @click="sort([c.ref], 'discard', r)">
                      <q-item-section>{{ r }}</q-item-section>
                    </q-item>
                  </q-list>
                </q-menu>
              </q-btn>
            </template>
            <template v-else>
              <q-btn flat dense round size="sm" icon="undo" :disable="busy" aria-label="Back to the tray" @click="sort([c.ref], 'tray')">
                <q-tooltip>Back to the tray</q-tooltip>
              </q-btn>
            </template>
          </div>
        </div>
        <div v-if="!cards.length && !loading" class="desk-empty">
          {{ tab === "tray" ? "The tray is empty. Drop cards on this board from the Inbox, a chat or another board." : "Nothing discarded." }}
        </div>
      </div>
    </template>

    <!-- Activity log -->
    <template v-else>
      <div class="desk-hint">Everything done on this board, by you and by Pawn.</div>
      <div class="desk-list">
        <div v-for="e in log" :key="e.id" class="desk-log" :class="{ undone: e.undone_at, pawn: e.actor === 'pawn' }">
          <q-icon :name="e.actor === 'pawn' ? 'smart_toy' : 'person'" size="14px" class="who" />
          <div class="body">
            <div class="line">
              <b>{{ e.actor === "pawn" ? "Pawn" : "You" }}</b> {{ ACTION[e.action] ?? e.action.replace(/_/g, " ") }}
              <span class="when">{{ relativeTime(e.at) }}</span>
            </div>
            <div v-if="targetTitle(e)" class="title">{{ targetTitle(e) }}</div>
            <div v-if="e.why" class="why">{{ e.why }}</div>
            <div v-if="e.url" class="url">
              <a :href="e.url" target="_blank" rel="noopener noreferrer">{{ hostOf(e.url) }}</a>
              <button
                v-if="e.action === 'page_read'"
                type="button"
                class="never"
                :disabled="busy"
                @click="neverSite(e)"
              >
                Never this site
                <q-tooltip>Never read {{ hostOf(e.url) }} for this board</q-tooltip>
              </button>
            </div>
            <div v-if="e.undone_at" class="undone-note">undone {{ relativeTime(e.undone_at) }}</div>
          </div>
          <q-btn v-if="e.undoable" flat dense no-caps size="sm" label="Undo" :disable="busy" class="undo" @click="undo(e)" />
        </div>
        <button v-if="more && log.length" type="button" class="desk-more" @click="loadMore">Older…</button>
        <div v-if="!log.length && !loading" class="desk-empty">Nothing yet.</div>
      </div>
    </template>
    <q-inner-loading :showing="loading" dark color="accent" />
  </aside>
</template>

<style scoped>
.bm-desk {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
  z-index: 7;
  width: 340px;
  display: flex;
  flex-direction: column;
  color: #d8e6ee;
  background: rgba(8, 11, 16, 0.96);
  border-right: 1px solid rgba(92, 225, 255, 0.3);
  box-shadow: 8px 0 24px rgba(0, 0, 0, 0.5);
  font-size: 12.5px;
}
.url {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 2px;
  font-size: 11.5px;
}
.url a {
  color: #7ab8ff;
}
.url .never {
  background: none;
  border: 1px solid rgba(255, 107, 132, 0.4);
  color: #ff8aa0;
  border-radius: 3px;
  font-size: 10.5px;
  padding: 0 5px;
  cursor: pointer;
}
.desk-shift {
  padding: 6px 8px;
  border-bottom: 1px solid rgba(92, 225, 255, 0.1);
}
.desk-shift .sh-head {
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
}
.desk-shift .status {
  font: 10px var(--pawn-mono);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #8fa3b8;
}
.desk-shift.sh-running .status {
  color: #5ce1ff;
}
.desk-shift.sh-failed .status {
  color: #ff5c7a;
}
.desk-shift.sh-undone {
  opacity: 0.55;
}
.desk-shift .when {
  margin-left: auto;
  color: #6c7f92;
  font-size: 11px;
}
.desk-shift .sh-line {
  color: #a9bccc;
  margin: 2px 0 0 20px;
}
.sh-report {
  margin: 6px 0 4px 20px;
  font-size: 12px;
}
.desk-head {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 6px 8px;
  border-bottom: 1px solid rgba(92, 225, 255, 0.2);
}
.desk-head button {
  font: 10.5px var(--pawn-mono);
  letter-spacing: 0.1em;
  color: #8fa3b8;
  background: transparent;
  border: 1px solid transparent;
  padding: 3px 7px;
  cursor: pointer;
}
.desk-head button.on {
  color: #5ce1ff;
  border-color: rgba(92, 225, 255, 0.45);
}
.desk-head b {
  color: #ffd23f;
}
.sp {
  flex: 1;
}
.desk-hint {
  padding: 8px 12px 4px;
  color: #8fa3b8;
  font-size: 11.5px;
}
.desk-bulk {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 12px 8px;
  font: 10.5px var(--pawn-mono);
  letter-spacing: 0.06em;
}
.desk-bulk button,
.desk-more {
  font: inherit;
  color: #5ce1ff;
  background: transparent;
  border: 1px solid rgba(92, 225, 255, 0.4);
  padding: 1px 7px;
  cursor: pointer;
}
.desk-bulk .muted {
  color: #8fa3b8;
}
.desk-list {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 0 8px 12px;
}
.desk-card,
.desk-log {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  padding: 7px 6px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
.desk-card.picked {
  background: rgba(92, 225, 255, 0.08);
}
.desk-card.gone .title {
  text-decoration: line-through;
  opacity: 0.6;
}
.body {
  flex: 1;
  min-width: 0;
  cursor: pointer;
}
.kind {
  font: 9.5px var(--pawn-mono);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #ff5c8a;
}
.kind .by {
  color: #8fa3b8;
  text-transform: none;
  letter-spacing: 0;
}
.title {
  margin-top: 2px;
  line-height: 1.3;
  overflow: hidden;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
}
.why {
  margin-top: 3px;
  font-size: 11px;
  color: #9fd8e8;
  border-left: 2px solid rgba(92, 225, 255, 0.45);
  padding-left: 6px;
}
.acts {
  display: flex;
  flex-direction: column;
}
.desk-log .who {
  margin-top: 2px;
  color: #8fa3b8;
}
.desk-log.pawn .who {
  color: #5ce1ff;
}
.desk-log .line {
  color: #b9cad6;
}
.desk-log .when {
  margin-left: 4px;
  color: #6f8496;
  font-size: 11px;
}
.desk-log.undone {
  opacity: 0.45;
}
.undone-note {
  font-size: 10.5px;
  font-style: italic;
  color: #8fa3b8;
}
.undo {
  color: #ffd23f;
}
.desk-empty {
  padding: 18px 8px;
  color: #8fa3b8;
  text-align: center;
}
.desk-more {
  display: block;
  margin: 10px auto 0;
}
</style>
