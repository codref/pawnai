<script setup lang="ts">
// Drops: drop a thought, comment or reminder and watch it nest into an ordered
// neon timeline. The raw drop is saved at once; the background model proposes
// where it belongs (accept / reject). Server side: docs/PORTAL.md "Drops".
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { api, type Drop, type DropPatch, type DropsTimeline } from "@/api";
import { confirmAction, promptText } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import {
  buildTimeline,
  clockLabel,
  headline,
  proposalText,
  sourceIcon,
  sourceLabel,
  type TimelineBlock,
} from "@/lib/drops";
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

const blocks = computed<TimelineBlock[]>(() => buildTimeline(data.value?.drops ?? [], data.value?.threads ?? []));
const count = computed(() => data.value?.drops.length ?? 0);
const isToday = computed(() => date.value === todayISO());
const threadTitle = computed(() => new Map((data.value?.threads ?? []).map((t) => [t.id, t.title])));

function setDate(next: string): void {
  dropsRoute.date = next === todayISO() ? "" : next;
  void router.replace({ name: "drops", query: dropsRoute.date ? { date: dropsRoute.date } : {} });
}

async function load(quiet = false): Promise<void> {
  if (!quiet) loading.value = true;
  try {
    data.value = await api().listDrops(date.value);
  } catch (e) {
    if (!quiet) notifyError(e, "Drops");
  } finally {
    loading.value = false;
  }
}

async function send(): Promise<void> {
  if (sending.value || !text.value.trim()) return;
  sending.value = true;
  const receipt = await submitDrop(text.value, extract.value);
  sending.value = false;
  if (!receipt) return;
  text.value = "";
  extract.value = false;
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
});
onBeforeUnmount(() => {
  stopVault?.();
  if (timer) clearInterval(timer);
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
        <q-space />
        <q-btn dense no-caps unelevated class="dr-go" label="Drop" icon="bolt" :loading="sending" :disable="!text.trim()" @click="send" />
      </div>
    </section>

    <div class="dr-scroll">
      <div v-if="!blocks.length && !loading" class="dr-empty">
        Nothing dropped {{ isToday ? "yet today" : "this day" }}. Press <kbd>q</kbd> anywhere to drop a thought.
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
            <span class="dr-dot" aria-hidden="true" />
            <div class="dr-meta">
              <span class="dr-time">{{ clockLabel(n.drop.captured_at) }}</span>
              <q-icon :name="sourceIcon(n.drop.source)" size="14px">
                <q-tooltip>{{ sourceLabel(n.drop.source) }}{{ n.drop.device ? ` · ${n.drop.device}` : "" }}</q-tooltip>
              </q-icon>
              <span v-if="n.drop.title" class="dr-name">{{ n.drop.title }}</span>
              <span v-if="n.drop.extract" class="dr-tag">task</span>
              <q-icon v-if="n.drop.pinned" name="push_pin" size="14px" class="dr-pin" />
              <q-space />
              <span class="dr-actions">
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
@media (hover: none) {
  .dr-actions {
    opacity: 1;
  }
}
</style>
