<script setup lang="ts">
// Drops: drop a thought, comment or reminder and watch it nest into an ordered
// neon timeline. The raw drop is saved at once; the background model proposes
// where it belongs (accept / reject). A drop with a time is also a reminder:
// the server speaks it on an assistant (or pushes it to the phone) when due.
// "Ask about" opens a side chat grounded on the chosen drops.
// Server side: docs/PORTAL.md "Drops", docs/QUICK_DROP.md "Reminders".
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, type Drop, type DropPatch, type DropsTimeline } from "@/api";
import { confirmAction, promptText } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import {
  buildTimeline,
  clockLabel,
  dueLabel,
  headline,
  localInput,
  matchesKind,
  proposalText,
  remindPresets,
  sourceIcon,
  sourceLabel,
  type TimelineBlock,
} from "@/lib/drops";
import { askAboutDrops } from "@/lib/actions";
import { addDays, dayHeading, todayISO } from "@/lib/planner";
import { dropsVersion, submitDrop } from "@/lib/quickDrop";
import { dropsRoute, router } from "@/router";
import { useFilesStore } from "@/stores/files";
import { useTabsStore } from "@/stores/tabs";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();
const files = useFilesStore();

const date = computed(() => dropsRoute.date || todayISO());
const data = ref<DropsTimeline | null>(null);
const loading = ref(false);
const text = ref("");
const extract = ref(false);
const sending = ref(false);
const dragId = ref("");
const overKey = ref("");
const kind = ref<"all" | "notes" | "reminders">("all");
const kinds = [
  { label: "All", value: "all" },
  { label: "Notes", value: "notes" },
  { label: "Reminders", value: "reminders" },
] as const;
const remindAt = ref("");
const selected = ref<Set<string>>(new Set());
const now = ref(new Date());

const shown = computed(() => (data.value?.drops ?? []).filter((d) => matchesKind(d, kind.value)));
const blocks = computed<TimelineBlock[]>(() => buildTimeline(shown.value, data.value?.threads ?? []));
const count = computed(() => data.value?.drops.length ?? 0);
const upcoming = computed(() => data.value?.reminders ?? []);
const presets = computed(() => remindPresets(now.value));
const remindChip = computed(() =>
  remindAt.value ? dueLabel({ remind_at: new Date(remindAt.value).toISOString() } as Drop, now.value)?.text ?? "" : "",
);
const isToday = computed(() => date.value === todayISO());
const threadTitle = computed(() => new Map((data.value?.threads ?? []).map((t) => [t.id, t.title])));

function setDate(next: string): void {
  dropsRoute.date = next === todayISO() ? "" : next;
  void router.replace({ name: "drops", query: dropsRoute.date ? { date: dropsRoute.date } : {} });
}

async function load(quiet = false): Promise<void> {
  if (!quiet) loading.value = true;
  try {
    data.value = await api().listDrops(date.value, 1, true);
    now.value = new Date();
    const known = new Set((data.value?.drops ?? []).map((d) => d.id));
    selected.value = new Set([...selected.value].filter((id) => known.has(id)));
  } catch (e) {
    if (!quiet) notifyError(e, "Drops");
  } finally {
    loading.value = false;
  }
}

async function send(): Promise<void> {
  if (sending.value || !text.value.trim()) return;
  sending.value = true;
  const receipt = await submitDrop(text.value, extract.value, remindAt.value);
  sending.value = false;
  if (!receipt) return;
  text.value = "";
  extract.value = false;
  remindAt.value = "";
  if (!isToday.value) setDate(todayISO());
}

function onEnter(ev: KeyboardEvent): void {
  if (ev.shiftKey || ev.isComposing) return;
  ev.preventDefault();
  void send();
}

async function run<T>(fn: () => Promise<T>, label: string): Promise<void> {
  try {
    await fn();
    await load(true);
  } catch (e) {
    notifyError(e, label);
  }
}

const patch = (d: Drop, body: DropPatch) => run(() => api().patchDrop(d.id, body), "Drop");
const accept = (d: Drop) => run(() => api().acceptDrop(d.id), "Accept");
const reject = (d: Drop) => run(() => api().rejectDrop(d.id), "Reject");
const promote = (d: Drop) => run(() => api().promoteDrop(d.id), "Extract");

// ── reminders ───────────────────────────────────────────────────────────────

const done = (d: Drop) => run(() => api().doneDrop(d.id), "Done");
const snooze = (d: Drop, minutes: number) => run(() => api().snoozeDrop(d.id, { minutes }), "Snooze");
const remindOn = (d: Drop, at: string) => run(() => api().snoozeDrop(d.id, { remind_at: at }), "Reminder");
const remindOff = (d: Drop) => patch(d, { remind_at: null });

/** Ask for a local time; returns `YYYY-MM-DDTHH:MM` or "" (cancelled / invalid). */
async function askTime(current?: string | null): Promise<string> {
  const start = current ? localInput(new Date(current)) : presets.value[0].at;
  const raw = await promptText("Remind at", start.replace("T", " "), { label: "YYYY-MM-DD HH:MM (local)" });
  if (!raw) return "";
  const at = raw.trim().replace(" ", "T");
  if (!/^\d{4}-\d{2}-\d{2}T\d{1,2}:\d{2}$/.test(at) || Number.isNaN(new Date(at).getTime())) {
    notifyError(new Error("Use YYYY-MM-DD HH:MM"), "Reminder");
    return "";
  }
  if (new Date(at).getTime() <= Date.now()) {
    notifyError(new Error("That time has passed"), "Reminder");
    return "";
  }
  return at;
}

async function pickTime(d: Drop): Promise<void> {
  const at = await askTime(d.remind_at);
  if (at) await remindOn(d, at);
}

async function pickComposeTime(): Promise<void> {
  const at = await askTime(remindAt.value || null);
  if (at) remindAt.value = at;
}

// ── ask about (side chat on drops) ──────────────────────────────────────────

function toggle(d: Drop): void {
  const next = new Set(selected.value);
  if (next.has(d.id)) next.delete(d.id);
  else next.add(d.id);
  selected.value = next;
}

function ask(ids: string[], label: string, ev?: Event): void {
  const at = ev instanceof MouseEvent ? { x: ev.clientX, y: ev.clientY } : undefined;
  void askAboutDrops(ids, label, at);
}

function askSelected(ev: Event): void {
  const ids = [...selected.value];
  ask(ids, `${ids.length} drops`, ev);
  selected.value = new Set();
}

function askDay(ev: Event): void {
  const ids = shown.value.map((d) => d.id);
  ask(ids, `Drops of ${dayHeading(date.value)}`, ev);
}

async function remove(d: Drop): Promise<void> {
  const label = d.kind === "thread" ? "thread (its drops stay)" : "drop and its note";
  if (!(await confirmAction("Delete", `Delete this ${label}?`))) return;
  await run(() => api().deleteDrop(d.id), "Delete");
}

async function rename(d: Drop): Promise<void> {
  const title = await promptText(d.kind === "thread" ? "Thread title" : "Drop title", d.title, { allowEmpty: true });
  if (title === null) return;
  await patch(d, { title });
}

async function newThread(d: Drop): Promise<void> {
  const title = await promptText("New thread", headline(d, 40), { label: "Title" });
  if (!title) return;
  await patch(d, { thread_id: "new", title });
}

// ── drag a drop onto a thread header (join it) or onto another drop (nest) ──

function onDragStart(ev: DragEvent, d: Drop): void {
  dragId.value = d.id;
  ev.dataTransfer?.setData("text/pawn-drop", d.id);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
}

function onDragEnd(): void {
  dragId.value = "";
  overKey.value = "";
}

function onDragOver(ev: DragEvent, key: string, target: Drop | null): void {
  if (!dragId.value || target?.id === dragId.value) return;
  ev.preventDefault();
  overKey.value = key;
}

async function dropOnThread(block: TimelineBlock): Promise<void> {
  const id = dragId.value;
  onDragEnd();
  const moved = data.value?.drops.find((d) => d.id === id);
  if (!moved || !block.thread || moved.thread_id === block.thread.id) return;
  await patch(moved, { thread_id: block.thread.id, parent_id: null });
}

async function dropOnNode(target: Drop): Promise<void> {
  const id = dragId.value;
  onDragEnd();
  const moved = data.value?.drops.find((d) => d.id === id);
  if (!moved || moved.id === target.id) return;
  await patch(moved, { parent_id: target.id, thread_id: target.thread_id });
}

// ── live refresh ────────────────────────────────────────────────────────────

let stopVault: (() => void) | null = null;
let timer: ReturnType<typeof setInterval> | null = null;
let clock: ReturnType<typeof setInterval> | null = null;

function bindVault(): void {
  stopVault?.();
  stopVault = files.onVaultChange(`${files.agentRoot || "Pawn"}/Drops`, () => void load(true));
}

watch(date, () => void load());
watch(dropsVersion, () => void load(true));
watch(() => files.agentRoot, bindVault);
watch(
  () => `Drops · ${date.value}`,
  (title) => tabs.setStatus(props.tabId, { title }),
  { immediate: true },
);

onMounted(() => {
  void load();
  bindVault();
  // Proposals land a little after the drop; keep the view fresh without the vault feed.
  timer = setInterval(() => void load(true), 15000);
  clock = setInterval(() => (now.value = new Date()), 30000);
});
onBeforeUnmount(() => {
  stopVault?.();
  if (timer) clearInterval(timer);
  if (clock) clearInterval(clock);
});
</script>

<template>
  <div class="drops">
    <header class="dr-head">
      <span class="dr-title">DROPS</span>
      <span class="dr-sub">{{ dayHeading(date) }} · {{ count }} {{ count === 1 ? "drop" : "drops" }}</span>
      <q-space />
      <q-btn flat dense round icon="chevron_left" aria-label="Previous day" @click="setDate(addDays(date, -1))" />
      <q-btn flat dense no-caps label="Today" :disable="isToday" @click="setDate(todayISO())" />
      <q-btn
        flat
        dense
        round
        icon="chevron_right"
        aria-label="Next day"
        :disable="isToday"
        @click="setDate(addDays(date, 1))"
      />
      <q-btn flat dense round icon="refresh" aria-label="Refresh" :loading="loading" @click="load()" />
    </header>

    <nav class="dr-bar">
      <div class="dr-kinds" role="radiogroup" aria-label="Show">
        <button
          v-for="k in kinds"
          :key="k.value"
          type="button"
          role="radio"
          class="dr-kind"
          :class="{ on: kind === k.value }"
          :aria-checked="kind === k.value"
          @click="kind = k.value"
        >
          {{ k.label }}
        </button>
      </div>
      <q-space />
      <q-btn
        v-if="selected.size"
        dense
        flat
        no-caps
        icon="forum"
        :label="`Ask about ${selected.size} selected`"
        class="dr-ask"
        @click="askSelected"
      />
      <q-btn v-if="selected.size" dense flat round size="sm" icon="close" aria-label="Clear selection" @click="selected = new Set()" />
      <q-btn v-else-if="shown.length" dense flat no-caps icon="forum" label="Ask about this day" class="dr-ask" @click="askDay" />
    </nav>

    <section v-if="upcoming.length" class="dr-upcoming">
      <div class="dr-up-head">
        <q-icon name="alarm" size="16px" />
        <span>REMINDERS</span>
        <span class="dr-thread-n">{{ upcoming.length }}</span>
      </div>
      <div v-for="r in upcoming" :key="r.id" class="dr-up-row">
        <span class="dr-due" :class="dueLabel(r, now)?.tone">{{ dueLabel(r, now)?.text }}</span>
        <span class="dr-up-text">{{ headline(r, 90) }}</span>
        <q-icon v-if="r.remind_guess" name="help_outline" size="14px" class="dr-guess">
          <q-tooltip>Time guessed from "{{ r.when_text || "no time said" }}": check it</q-tooltip>
        </q-icon>
        <q-btn flat dense round size="xs" icon="check" aria-label="Done" @click="done(r)"><q-tooltip>Done</q-tooltip></q-btn>
        <q-btn flat dense round size="xs" icon="snooze" aria-label="Snooze">
          <q-tooltip>Snooze</q-tooltip>
          <q-menu>
            <q-list dense style="min-width: 170px">
              <q-item v-close-popup clickable @click="snooze(r, 15)"><q-item-section>15 minutes</q-item-section></q-item>
              <q-item v-close-popup clickable @click="snooze(r, 60)"><q-item-section>1 hour</q-item-section></q-item>
              <q-item v-for="p in presets.slice(1)" :key="p.label" v-close-popup clickable @click="remindOn(r, p.at)">
                <q-item-section>{{ p.label }}</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="pickTime(r)"><q-item-section>Pick a time…</q-item-section></q-item>
            </q-list>
          </q-menu>
        </q-btn>
        <q-btn flat dense round size="xs" icon="forum" aria-label="Ask about" @click="ask([r.id], headline(r, 60), $event)" />
      </div>
    </section>

    <section class="dr-compose">
      <q-input
        v-model="text"
        type="textarea"
        autogrow
        borderless
        dense
        class="dr-input"
        placeholder="Drop a thought, comment or reminder… (Enter to save, Shift+Enter for a new line)"
        @keydown.enter="onEnter"
      />
      <div class="dr-compose-foot">
        <q-checkbox v-model="extract" dense size="xs" label="also extract tasks (!task)" />
        <q-btn flat dense no-caps size="sm" icon="alarm" :label="remindAt ? `remind ${remindChip}` : 'remind me'" class="dr-remind-btn">
          <q-menu>
            <q-list dense style="min-width: 170px">
              <q-item v-for="p in presets" :key="p.label" v-close-popup clickable @click="remindAt = p.at">
                <q-item-section>{{ p.label }}</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="pickComposeTime"><q-item-section>Pick a time…</q-item-section></q-item>
              <q-item v-if="remindAt" v-close-popup clickable @click="remindAt = ''"><q-item-section>No reminder</q-item-section></q-item>
            </q-list>
          </q-menu>
        </q-btn>
        <q-space />
        <q-btn dense no-caps unelevated class="dr-go" label="Drop" icon="bolt" :loading="sending" :disable="!text.trim()" @click="send" />
      </div>
    </section>

    <div class="dr-scroll">
      <div v-if="!blocks.length && !loading" class="dr-empty">
        <template v-if="kind !== 'all' && count">No {{ kind }} this day.</template>
        <template v-else>
          Nothing dropped {{ isToday ? "yet today" : "this day" }}. Press <kbd>q</kbd> anywhere to drop a thought, or
          say "hey pawn, annota …" / "ricordami tra due ore di …".
        </template>
      </div>

      <div class="dr-rail">
        <section v-for="b in blocks" :key="b.key" class="dr-block">
          <div
            v-if="b.thread"
            class="dr-thread"
            :class="{ over: overKey === b.key }"
            @dragover="onDragOver($event, b.key, null)"
            @dragleave="overKey = ''"
            @drop.prevent="dropOnThread(b)"
          >
            <q-icon name="account_tree" size="16px" />
            <span class="dr-thread-name" @dblclick="rename(b.thread)">{{ b.thread.title || "Untitled thread" }}</span>
            <span class="dr-thread-n">{{ b.nodes.length }}</span>
            <q-btn
              flat
              dense
              round
              size="xs"
              icon="forum"
              aria-label="Ask about thread"
              @click="ask([b.thread.id], b.thread.title || 'Thread', $event)"
            />
            <q-btn flat dense round size="xs" icon="edit" aria-label="Rename thread" @click="rename(b.thread)" />
            <q-btn flat dense round size="xs" icon="delete_outline" aria-label="Delete thread" @click="remove(b.thread)" />
          </div>

          <article
            v-for="n in b.nodes"
            :key="n.drop.id"
            class="dr-node"
            :class="{
              proposed: n.drop.status === 'proposed',
              pinned: n.drop.pinned,
              selected: selected.has(n.drop.id),
              reminder: !!n.drop.remind_at,
              over: overKey === n.drop.id,
              dragging: dragId === n.drop.id,
            }"
            :style="{ marginLeft: `${n.depth * 22}px` }"
            draggable="true"
            @dragstart="onDragStart($event, n.drop)"
            @dragend="onDragEnd"
            @dragover="onDragOver($event, n.drop.id, n.drop)"
            @dragleave="overKey = ''"
            @drop.prevent.stop="dropOnNode(n.drop)"
          >
            <span class="dr-dot" role="checkbox" :aria-checked="selected.has(n.drop.id)" title="Select" @click="toggle(n.drop)" />
            <div class="dr-meta">
              <span class="dr-time">{{ clockLabel(n.drop.captured_at) }}</span>
              <q-icon :name="sourceIcon(n.drop.source)" size="14px">
                <q-tooltip>{{ sourceLabel(n.drop.source) }}{{ n.drop.device ? ` · ${n.drop.device}` : "" }}</q-tooltip>
              </q-icon>
              <span v-if="n.drop.title" class="dr-name">{{ n.drop.title }}</span>
              <span v-if="n.drop.extract" class="dr-tag">task</span>
              <span v-if="dueLabel(n.drop, now)" class="dr-due" :class="dueLabel(n.drop, now)?.tone">
                <q-icon name="alarm" size="12px" /> {{ dueLabel(n.drop, now)?.text }}
                <q-tooltip v-if="n.drop.when_text">Said: "{{ n.drop.when_text }}"{{ n.drop.remind_guess ? " (time guessed)" : "" }}</q-tooltip>
              </span>
              <q-icon v-if="n.drop.pinned" name="push_pin" size="14px" class="dr-pin" />
              <q-space />
              <span class="dr-actions">
                <q-btn flat dense round size="xs" icon="forum" aria-label="Ask about" @click="ask([n.drop.id], headline(n.drop, 60), $event)">
                  <q-tooltip>Ask about this drop</q-tooltip>
                </q-btn>
                <q-btn flat dense round size="xs" :icon="n.drop.remind_at ? 'alarm_on' : 'alarm_add'" aria-label="Reminder">
                  <q-tooltip>{{ n.drop.remind_at ? "Reminder" : "Remind me" }}</q-tooltip>
                  <q-menu>
                    <q-list dense style="min-width: 170px">
                      <q-item
                        v-if="n.drop.remind_at && n.drop.remind_state !== 'done'"
                        v-close-popup
                        clickable
                        @click="done(n.drop)"
                      >
                        <q-item-section>Mark done</q-item-section>
                      </q-item>
                      <q-item v-for="p in presets" :key="p.label" v-close-popup clickable @click="remindOn(n.drop, p.at)">
                        <q-item-section>{{ p.label }}</q-item-section>
                      </q-item>
                      <q-item v-close-popup clickable @click="pickTime(n.drop)"><q-item-section>Pick a time…</q-item-section></q-item>
                      <q-item v-if="n.drop.remind_at" v-close-popup clickable @click="remindOff(n.drop)">
                        <q-item-section>Remove reminder</q-item-section>
                      </q-item>
                    </q-list>
                  </q-menu>
                </q-btn>
                <q-btn flat dense round size="xs" icon="push_pin" aria-label="Pin" @click="patch(n.drop, { pinned: !n.drop.pinned })" />
                <q-btn
                  v-if="!n.drop.extract"
                  flat
                  dense
                  round
                  size="xs"
                  icon="bolt"
                  aria-label="Extract tasks"
                  @click="promote(n.drop)"
                >
                  <q-tooltip>Extract tasks and decisions</q-tooltip>
                </q-btn>
                <q-btn flat dense round size="xs" icon="drive_file_move" aria-label="Nest">
                  <q-tooltip>Move to thread</q-tooltip>
                  <q-menu>
                    <q-list dense style="min-width: 190px">
                      <q-item v-for="t in data?.threads ?? []" :key="t.id" v-close-popup clickable @click="patch(n.drop, { thread_id: t.id, parent_id: null })">
                        <q-item-section>{{ t.title || "Untitled thread" }}</q-item-section>
                      </q-item>
                      <q-item v-close-popup clickable @click="newThread(n.drop)">
                        <q-item-section>New thread…</q-item-section>
                      </q-item>
                      <q-item v-if="n.drop.thread_id || n.drop.parent_id" v-close-popup clickable @click="patch(n.drop, { thread_id: null, parent_id: null })">
                        <q-item-section>Make standalone</q-item-section>
                      </q-item>
                    </q-list>
                  </q-menu>
                </q-btn>
                <q-btn flat dense round size="xs" icon="title" aria-label="Title" @click="rename(n.drop)" />
                <q-btn flat dense round size="xs" icon="delete_outline" aria-label="Delete" @click="remove(n.drop)" />
              </span>
            </div>
            <div class="dr-text">{{ n.drop.text }}</div>

            <div v-if="n.drop.status === 'proposed' && n.drop.proposal" class="dr-ghost">
              <q-icon name="auto_awesome" size="14px" />
              <span class="dr-ghost-text">
                {{ proposalText(n.drop.proposal, threadTitle.get(n.drop.proposal.thread_id ?? "")) }}
              </span>
              <q-btn dense flat no-caps size="sm" label="Accept" class="dr-yes" @click="accept(n.drop)" />
              <q-btn dense flat no-caps size="sm" label="Reject" @click="reject(n.drop)" />
            </div>
          </article>
        </section>
      </div>
    </div>
  </div>
</template>

<style scoped>
/* Always cyberpunk, whatever skin is active (same approach as the Brainmap). */
.drops {
  --dr-neon: #5ce1ff;
  --dr-hot: #ff4d9a;
  --dr-ink: #dff6ff;
  --dr-dim: #7f93a8;
  --dr-bg: #090d18;
  --dr-panel: #0e1424;
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 0;
  background: var(--dr-bg);
  color: var(--dr-ink);
}
.dr-head {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px;
  border-bottom: 1px solid rgba(92, 225, 255, 0.25);
  font-family: var(--pawn-mono, ui-monospace, monospace);
}
.dr-title {
  color: var(--dr-neon);
  letter-spacing: 0.18em;
  font-size: 13px;
  text-shadow: 0 0 8px rgba(92, 225, 255, 0.6);
}
.dr-sub {
  color: var(--dr-dim);
  font-size: 12px;
  margin-left: 8px;
}
.dr-compose {
  margin: 10px 14px 0;
  padding: 8px 12px;
  background: var(--dr-panel);
  border: 1px solid rgba(92, 225, 255, 0.4);
  box-shadow: 0 0 14px rgba(92, 225, 255, 0.12);
}
.dr-input :deep(textarea) {
  color: var(--dr-ink);
  min-height: 44px;
}
.dr-compose-foot {
  display: flex;
  align-items: center;
  font-size: 12px;
  color: var(--dr-dim);
}
.dr-go {
  background: var(--dr-neon);
  color: #04121a;
}
.dr-scroll {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: 14px 18px 40px;
}
.dr-empty {
  color: var(--dr-dim);
  font-size: 13px;
  padding: 24px 4px;
}
.dr-empty kbd {
  border: 1px solid var(--dr-neon);
  color: var(--dr-neon);
  padding: 0 5px;
  border-radius: 3px;
}
.dr-rail {
  position: relative;
  padding-left: 22px;
  border-left: 1px solid rgba(92, 225, 255, 0.35);
  margin-left: 6px;
}
.dr-block {
  margin-bottom: 18px;
}
.dr-thread {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 0 0 6px -22px;
  padding: 3px 10px;
  border-left: 3px solid var(--dr-hot);
  background: linear-gradient(90deg, rgba(255, 77, 154, 0.16), transparent);
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 12px;
  letter-spacing: 0.06em;
  color: var(--dr-hot);
  text-transform: uppercase;
}
.dr-thread-name {
  cursor: text;
}
.dr-thread-n {
  color: var(--dr-dim);
}
.dr-thread.over,
.dr-node.over {
  outline: 1px dashed var(--dr-hot);
}
.dr-node {
  position: relative;
  margin-bottom: 8px;
  padding: 6px 10px 8px;
  background: var(--dr-panel);
  border: 1px solid rgba(92, 225, 255, 0.18);
  border-left: 2px solid var(--dr-neon);
}
.dr-node.dragging {
  opacity: 0.4;
}
.dr-node.pinned {
  border-left-color: var(--dr-hot);
}
.dr-node.proposed {
  border-style: dashed;
}
.dr-dot {
  position: absolute;
  left: -29px;
  top: 12px;
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--dr-bg);
  border: 2px solid var(--dr-neon);
  box-shadow: 0 0 8px var(--dr-neon);
}
.dr-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 11px;
  color: var(--dr-dim);
  min-height: 22px;
}
.dr-time {
  color: var(--dr-neon);
}
.dr-name {
  color: var(--dr-ink);
  font-weight: 600;
}
.dr-tag {
  color: var(--dr-hot);
  border: 1px solid var(--dr-hot);
  padding: 0 4px;
  border-radius: 3px;
  text-transform: uppercase;
  font-size: 10px;
}
.dr-pin {
  color: var(--dr-hot);
}
.dr-actions {
  opacity: 0;
  transition: opacity 0.12s;
}
.dr-node:hover .dr-actions,
.dr-node:focus-within .dr-actions {
  opacity: 1;
}
.dr-text {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 14px;
  line-height: 1.45;
}
.dr-ghost {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 6px;
  padding: 3px 8px;
  border: 1px dashed var(--dr-hot);
  color: var(--dr-hot);
  font-size: 12px;
}
.dr-ghost-text {
  flex: 1;
  min-width: 0;
}
.dr-yes {
  color: var(--dr-neon);
}
.dr-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 8px 14px 0;
}
.dr-kinds {
  display: flex;
  gap: 4px;
}
.dr-kind {
  background: transparent;
  color: var(--dr-dim);
  border: 1px solid rgba(92, 225, 255, 0.3);
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  padding: 2px 9px;
  cursor: pointer;
}
.dr-kind:hover {
  color: var(--dr-ink);
}
.dr-kind.on {
  color: #04121a;
  background: var(--dr-neon);
  border-color: var(--dr-neon);
  box-shadow: 0 0 8px rgba(92, 225, 255, 0.5);
}
.dr-ask {
  color: var(--dr-neon);
}
.dr-upcoming {
  margin: 10px 14px 0;
  padding: 6px 10px;
  border: 1px solid rgba(255, 196, 77, 0.45);
  background: rgba(255, 196, 77, 0.05);
}
.dr-up-head {
  display: flex;
  align-items: center;
  gap: 8px;
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 12px;
  letter-spacing: 0.12em;
  color: #ffc44d;
}
.dr-up-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  min-height: 26px;
}
.dr-up-text {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dr-due {
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 11px;
  padding: 0 5px;
  border-radius: 3px;
  border: 1px solid currentColor;
  white-space: nowrap;
  color: #ffc44d;
}
.dr-due.soon {
  color: #ffe08a;
  box-shadow: 0 0 6px rgba(255, 196, 77, 0.5);
}
.dr-due.overdue,
.dr-due.failed {
  color: var(--dr-hot);
}
.dr-due.fired,
.dr-due.done {
  color: var(--dr-dim);
}
.dr-guess {
  color: var(--dr-dim);
}
.dr-remind-btn {
  color: #ffc44d;
  margin-left: 6px;
}
.dr-node.reminder {
  border-left-color: #ffc44d;
}
.dr-node.selected {
  outline: 1px solid var(--dr-neon);
  box-shadow: 0 0 10px rgba(92, 225, 255, 0.25);
}
.dr-dot {
  cursor: pointer;
}
.dr-node.selected .dr-dot {
  background: var(--dr-neon);
}
@media (hover: none) {
  .dr-actions {
    opacity: 1;
  }
}
</style>
