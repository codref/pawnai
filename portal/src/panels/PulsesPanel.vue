<script setup lang="ts">
// Pulses: recipes Pawn runs on a schedule (docs/BROWSE.md). This is the
// overview and the quick actions; changing how a pulse runs or alerts happens
// in its chat ("Change…"), where Pawn applies it and you can undo it.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { PulseEvent, PulseRow } from "@/api";
import { confirmAction } from "@/lib/dialogs";
import { fullTime, relativeTime } from "@/lib/time";
import { openChat, openFile, pulsesRoute } from "@/router";
import { usePulsesStore } from "@/stores/pulses";
import { useTabsStore } from "@/stores/tabs";
import PulseBlock from "@/components/blocks/PulseBlock.vue";
import PulseSubscribers from "@/components/PulseSubscribers.vue";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();
const pulses = usePulsesStore();

type Filter = "all" | "active" | "paused" | "proposed" | "rejected";
const filter = ref<Filter>("all");
const FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "active", label: "Active" },
  { value: "paused", label: "Paused" },
  { value: "proposed", label: "Waiting" },
  { value: "rejected", label: "Rejected" },
];
let timer: ReturnType<typeof setInterval> | null = null;

const rows = computed<PulseRow[]>(() =>
  filter.value === "all" || filter.value === "rejected"
    ? pulses.rows
    : pulses.rows.filter((r) =>
        filter.value === "proposed" ? r.status === "proposed" || !!r.pending_sha256 : r.status === filter.value,
      ),
);
const selected = computed(() => pulsesRoute.id);
const detail = computed(() => (selected.value ? pulses.details[selected.value] ?? null : null));
const waiting = computed(() => pulses.rows.filter((r) => r.status === "proposed" || r.pending_sha256).length);

async function reload(): Promise<void> {
  await pulses.loadList(filter.value === "rejected" ? "rejected" : undefined);
  if (!selected.value && pulses.rows.length) pulsesRoute.id = pulses.rows[0].id;
  if (selected.value) await pulses.load(selected.value, true);
  tabs.setStatus(props.tabId, { title: waiting.value ? `Pulses (${waiting.value})` : "Pulses" });
}

watch(filter, () => void reload());
watch(selected, (id) => {
  if (id) void pulses.load(id, true);
});

onMounted(() => {
  void reload();
  timer = setInterval(() => {
    if (document.visibilityState === "visible") void reload();
  }, 30_000);
});
onBeforeUnmount(() => {
  if (timer) clearInterval(timer);
});

function pick(id: string): void {
  pulsesRoute.id = id;
}

function statusColor(r: PulseRow): string {
  if (r.status === "proposed" || r.pending_sha256) return "info";
  if (r.status === "active") return "positive";
  if (r.status === "paused") return "warning";
  return "grey";
}

function statusLabel(r: PulseRow): string {
  if (r.status === "proposed") return "waiting";
  if (r.pending_sha256) return "changed recipe";
  return r.status;
}

function conditionText(r: PulseRow): string {
  return r.condition_kind + (r.condition ? `: ${r.condition}` : "");
}

const ACTOR: Record<string, string> = { agent: "Pawn in chat", user: "you", system: "Pawn" };

function eventLine(e: PulseEvent): string {
  return `${e.kind} · ${ACTOR[e.actor] ?? e.actor}`;
}

async function remove(r: PulseRow): Promise<void> {
  const ok = await confirmAction(
    "Delete pulse",
    `Delete “${r.name}”? It stops running; its recipe note and past alerts stay.`,
  );
  if (!ok) return;
  if (await pulses.remove(r.id)) pulsesRoute.id = pulses.rows[0]?.id ?? "";
}

function change(r: PulseRow): void {
  void pulses.openPulseChat(r.id, `Change pulse ${r.name}: `);
}

function openTheChat(r: PulseRow): void {
  if (r.chat) openChat(r.chat.id, { pin: true });
  else void pulses.openPulseChat(r.id);
}

const showConfig = ref(false);
</script>

<template>
  <div class="pulses column no-wrap full-height">
    <div class="row items-center q-pa-xs q-gutter-xs border-b">
      <div class="text-subtitle2 q-pl-sm">Pulses</div>
      <q-btn-toggle
        v-model="filter"
        dense
        no-caps
        flat
        toggle-color="primary"
        size="sm"
        :options="FILTERS"
      />
      <q-space />
      <span class="text-caption text-muted gt-sm">New pulses start in chat: “tell me when…”</span>
      <q-btn flat dense round icon="refresh" aria-label="Refresh" :loading="pulses.listLoading" @click="reload()" />
    </div>

    <div class="row col no-wrap body">
      <aside class="list col-auto pawn-scroll">
        <button
          v-for="r in rows"
          :key="r.id"
          type="button"
          class="entry"
          :class="{ picked: r.id === selected }"
          @click="pick(r.id)"
        >
          <span class="col meta">
            <span class="row items-center no-wrap q-gutter-x-xs">
              <span class="ellipsis text-weight-medium">{{ r.name }}</span>
              <q-badge v-if="r.open_alerts" color="pink-7" :label="r.open_alerts">
                <q-tooltip>Open alerts in the Inbox</q-tooltip>
              </q-badge>
              <span v-if="pulses.unread[r.id]" class="unread-count">{{ pulses.unread[r.id] }} unread</span>
            </span>
            <span class="text-caption text-muted ellipsis">{{ r.schedule }} · {{ conditionText(r) }}</span>
            <span class="text-caption text-muted ellipsis">
              {{ r.last_run_at ? `ran ${relativeTime(r.last_run_at)}` : "not run yet" }}
              <template v-if="r.last_alert_at"> · alerted {{ relativeTime(r.last_alert_at) }}</template>
            </span>
          </span>
          <q-chip dense size="sm" :color="statusColor(r)" text-color="white">{{ statusLabel(r) }}</q-chip>
        </button>
        <div v-if="!rows.length && !pulses.listLoading" class="q-pa-md text-muted">
          No pulses here. Ask Pawn in any chat, e.g. “tell me when a 55 inch TV drops under 500 euro”.
        </div>
      </aside>

      <section class="detail col pawn-scroll q-pa-md">
        <div v-if="!detail" class="text-muted">Pick a pulse.</div>
        <template v-else>
          <div class="row items-center q-gutter-sm">
            <div class="text-h6">{{ detail.name }}</div>
            <q-chip dense :color="statusColor(detail)" text-color="white">{{ statusLabel(detail) }}</q-chip>
            <q-chip v-if="detail.interrupt" dense icon="notifications_active" label="interrupts" />
          </div>
          <div v-if="detail.paused_reason && detail.status === 'paused'" class="text-warning q-mt-xs">
            {{ detail.paused_reason }}
          </div>
          <div v-if="detail.last_error" class="text-negative text-caption q-mt-xs">Last error: {{ detail.last_error }}</div>

          <div class="row q-gutter-sm q-mt-md">
            <template v-if="detail.status === 'proposed' || detail.pending_sha256">
              <q-btn unelevated no-caps color="primary" icon="check" label="Approve" :loading="pulses.busy[detail.id]" @click="pulses.act(detail.id, 'approve')" />
              <q-btn outline no-caps icon="close" label="Reject" @click="pulses.act(detail.id, 'reject')" />
            </template>
            <q-btn v-if="detail.status === 'active'" outline no-caps icon="pause" label="Pause" @click="pulses.act(detail.id, 'pause')" />
            <q-btn
              v-if="detail.status === 'paused' && !detail.pending_sha256"
              outline
              no-caps
              icon="play_arrow"
              label="Resume"
              @click="pulses.act(detail.id, 'resume')"
            />
            <q-btn
              v-if="detail.status === 'active'"
              outline
              no-caps
              icon="bolt"
              label="Run now"
              :loading="pulses.busy[detail.id] || !!detail.run_requested"
              @click="pulses.act(detail.id, 'run')"
            />
            <q-btn unelevated no-caps color="secondary" icon="chat" label="Change…" @click="change(detail)">
              <q-tooltip>Tell Pawn what to change in the pulse's chat (schedule, condition, notifications)</q-tooltip>
            </q-btn>
            <q-btn flat no-caps icon="forum" :label="detail.chat ? 'Open chat' : 'Start a chat'" @click="openTheChat(detail)" />
            <q-space />
            <q-btn flat no-caps color="negative" icon="delete" label="Delete" @click="remove(detail)" />
          </div>

          <div class="text-subtitle2 q-mt-lg feed-head">Feed</div>
          <PulseBlock :pulse-id="detail.id" mode="full" max-height="60vh" />

          <PulseSubscribers class="q-mt-lg" :pulse="detail" />

          <q-expansion-item
            v-model="showConfig"
            dense
            dense-toggle
            switch-toggle-side
            class="q-mt-lg config"
            :label="`Configuration & history (${detail.schedule} · ${conditionText(detail)})`"
          >
          <div class="facts q-mt-sm">
            <span class="text-muted">Schedule</span><span>{{ detail.schedule }}</span>
            <span class="text-muted">Alerts on</span><span>{{ conditionText(detail) }}</span>
            <span class="text-muted">Runs on</span><span>{{ detail.device || "default browser" }}</span>
            <span class="text-muted">Last run</span>
            <span :title="fullTime(detail.last_run_at)">{{ detail.last_run_at ? relativeTime(detail.last_run_at) : "—" }}</span>
            <span class="text-muted">Next run</span>
            <span :title="fullTime(detail.next_run_at)">{{ detail.status === "active" && detail.next_run_at ? relativeTime(detail.next_run_at) : "—" }}</span>
            <span class="text-muted">Last alert</span>
            <span>{{ detail.last_alert_at ? relativeTime(detail.last_alert_at) : "—" }}</span>
            <span class="text-muted">Entries seen</span><span>{{ detail.entries ?? "—" }}</span>
            <span class="text-muted">Chat</span>
            <span>
              <a v-if="detail.chat" href="#" @click.prevent="openChat(detail.chat.id, { pin: true })">{{ detail.chat.title || "chat" }}</a>
              <template v-else>{{ detail.origin_conversation || "none" }}</template>
            </span>
          </div>

          <div class="text-subtitle2 q-mt-lg">Recipe</div>
          <div v-if="detail.recipe_info.error" class="text-negative text-caption">{{ detail.recipe_info.error }}</div>
          <div v-else class="facts q-mt-xs">
            <span class="text-muted">Note</span>
            <span><a href="#" @click.prevent="openFile(detail.recipe_info.path!)">{{ detail.recipe_info.path }}</a></span>
            <span class="text-muted">Start page</span><span class="ellipsis">{{ detail.recipe_info.start_url }}</span>
            <span class="text-muted">May load</span><span>{{ (detail.recipe_info.origins ?? []).join(", ") }}</span>
            <span class="text-muted">Access</span><span>{{ detail.recipe_info.read_only ? "read-only" : "can click and type" }}</span>
            <span class="text-muted">Fields</span><span>{{ (detail.recipe_info.fields ?? []).join(", ") || "—" }}</span>
            <span class="text-muted">Version</span>
            <span>
              <code>{{ (detail.recipe_info.sha256 ?? "").slice(0, 12) }}</code>
              <span :class="detail.recipe_info.approved ? 'text-positive' : 'text-warning'">
                {{ detail.recipe_info.approved ? "approved" : "not approved" }}
              </span>
            </span>
          </div>
          <div v-if="detail.recipe_info.steps" class="text-caption text-muted q-mt-xs steps">{{ detail.recipe_info.steps }}</div>

          <div class="text-subtitle2 q-mt-lg">History</div>
          <q-list dense separator class="q-mt-xs">
            <q-item v-for="e in detail.events" :key="e.id">
              <q-item-section>
                <q-item-label>{{ e.text }}</q-item-label>
                <q-item-label caption>{{ eventLine(e) }} · <span :title="fullTime(e.created_at)">{{ relativeTime(e.created_at) }}</span></q-item-label>
              </q-item-section>
              <q-item-section v-if="e.kind === 'edited'" side>
                <q-btn
                  dense
                  flat
                  no-caps
                  size="sm"
                  icon="undo"
                  :label="e.data.undone ? 'Undone' : 'Undo'"
                  :disable="!!e.data.undone"
                  @click="pulses.undo(e.id, detail.id)"
                />
              </q-item-section>
            </q-item>
            <q-item v-if="!detail.events.length"><q-item-section class="text-muted">Nothing yet.</q-item-section></q-item>
          </q-list>

          </q-expansion-item>
        </template>
      </section>
    </div>
  </div>
</template>

<style scoped>
.body {
  min-height: 0;
}
.list {
  width: 320px;
  border-right: 1px solid var(--pawn-border);
}
.entry {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  text-align: left;
  border: 0;
  border-bottom: 1px solid var(--pawn-border);
  background: transparent;
  color: inherit;
  padding: 10px 8px;
  cursor: pointer;
}
.entry:hover {
  background: var(--pawn-hover);
}
.entry.picked {
  background: var(--pawn-active);
}
.meta {
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.detail {
  min-width: 0;
}
.facts {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 4px 16px;
  align-items: center;
}
.steps {
  white-space: pre-wrap;
}
.unread-count {
  font-size: 10px;
  font-family: var(--pawn-mono, monospace);
  color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 4px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 50%, transparent);
  white-space: nowrap;
}
.feed-head {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 12px;
  color: var(--pawn-muted);
}
.config {
  border-top: 1px solid var(--pawn-border);
}
@media (max-width: 700px) {
  .body {
    flex-direction: column;
  }
  .list {
    width: 100%;
    max-height: 40%;
    border-right: 0;
    border-bottom: 1px solid var(--pawn-border);
  }
}
</style>
