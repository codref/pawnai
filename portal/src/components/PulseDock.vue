<script setup lang="ts">
// The pulse dock: a strip under a chat's header with one chip per pulse this
// chat runs (status, unread count, next run). A chip opens the pulse's feed
// as an overlay over the thread: read, sort, filter, discuss entries here,
// run / pause it. Runs show up here instead of as chat messages; only alerts
// and things that need you post a card in the thread.
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { PulseRow } from "@/api";
import { relativeTime } from "@/lib/time";
import { openPulses } from "@/router";
import { usePulsesStore } from "@/stores/pulses";
import { Notify } from "quasar";
import PulseBlock from "./blocks/PulseBlock.vue";

const props = defineProps<{ chatId: string; conversationKey: string }>();
const pulses = usePulsesStore();
const open = ref<string>("");
const flash = ref<Record<string, boolean>>({});
let timer: ReturnType<typeof setInterval> | null = null;
let lastRuns: Record<string, string | null> = {};
let wasRequested: Record<string, boolean> = {};

const mine = computed<PulseRow[]>(() =>
  pulses.rows.filter(
    (r) =>
      r.status !== "rejected" &&
      (r.origin_conversation === props.conversationKey ||
        (r.subscribers ?? []).some((s) => s.conversation === props.conversationKey)),
  ),
);
const openRow = computed(() => mine.value.find((r) => r.id === open.value) ?? null);
/** This chat's own subscription to the open pulse (react here). */
const hereSub = computed(() => (openRow.value?.subscribers ?? []).find((s) => s.conversation === props.conversationKey) ?? null);

async function toggleReactHere(): Promise<void> {
  const r = openRow.value;
  if (!r) return;
  await pulses.subscribe(r.id, {
    target_kind: "chat",
    target_ref: props.chatId,
    mode: hereSub.value?.mode ?? "alert",
    cron: hereSub.value?.cron_expression ?? null,
    react: !hereSub.value?.react,
  });
  await pulses.loadList();
}

function dot(r: PulseRow): string {
  if (r.status === "proposed" || r.pending_sha256) return "info";
  if (r.status === "active") return r.last_error ? "warn" : "ok";
  if (r.status === "paused") return "warn";
  return "neutral";
}

async function poll(first = false): Promise<void> {
  if (!first && document.visibilityState !== "visible") return;
  await pulses.loadList();
  for (const r of mine.value) {
    const before = lastRuns[r.id];
    if (!first && before !== undefined && r.last_run_at && r.last_run_at !== before) {
      flash.value = { ...flash.value, [r.id]: true };
      setTimeout(() => (flash.value = { ...flash.value, [r.id]: false }), 2400);
      if (wasRequested[r.id] && open.value !== r.id) {
        Notify.create({ message: `${r.name} ran`, caption: (pulses.unread[r.id] ?? 0) + " unread", timeout: 2000 });
      }
      void pulses.load(r.id, true);
    }
    lastRuns[r.id] = r.last_run_at;
    wasRequested[r.id] = !!r.run_requested;
  }
}

onMounted(() => {
  void poll(true);
  timer = setInterval(() => void poll(), 20_000);
});
onBeforeUnmount(() => {
  if (timer) clearInterval(timer);
});
watch(
  () => props.conversationKey,
  () => {
    open.value = "";
    lastRuns = {};
    wasRequested = {};
    void poll(true);
  },
);

function toggle(id: string): void {
  open.value = open.value === id ? "" : id;
  if (open.value) void pulses.load(id, true);
}

async function act(r: PulseRow, action: "run" | "pause" | "resume"): Promise<void> {
  await pulses.act(r.id, action);
  await pulses.loadList();
  if (action === "run") wasRequested[r.id] = true;
}

defineExpose({ toggle });
</script>

<template>
  <div v-if="mine.length" class="pulse-dock">
    <div class="strip row items-center no-wrap q-px-md q-gutter-x-xs">
      <q-icon name="monitor_heart" size="16px" class="text-muted" />
      <span class="text-caption text-muted q-mr-xs gt-xs">Pulses</span>
      <button
        v-for="r in mine"
        :key="r.id"
        type="button"
        class="chip"
        :class="[dot(r), { on: open === r.id, flash: flash[r.id] }]"
        :aria-expanded="open === r.id"
        @click="toggle(r.id)"
      >
        <span class="led" />
        <span class="name ellipsis">{{ r.name }}</span>
        <span v-if="pulses.unread[r.id]" class="unread">{{ pulses.unread[r.id] }}</span>
        <q-spinner v-if="r.run_requested" size="10px" />
        <q-tooltip>
          {{ r.status }} · {{ r.schedule }}
          <template v-if="r.last_run_at"> · ran {{ relativeTime(r.last_run_at) }}</template>
          <template v-if="r.status === 'active' && r.next_run_at"> · next {{ relativeTime(r.next_run_at) }}</template>
        </q-tooltip>
      </button>
    </div>

    <transition name="drop">
      <div v-if="openRow" class="overlay q-pa-sm">
        <div class="row items-center no-wrap q-gutter-x-xs q-mb-xs">
          <span class="text-weight-medium ellipsis">{{ openRow.name }}</span>
          <span class="text-caption text-muted ellipsis">{{ openRow.schedule }} · alert on {{ openRow.condition_kind }}</span>
          <q-space />
          <q-btn
            v-if="openRow.status === 'active'"
            flat
            dense
            no-caps
            size="sm"
            icon="bolt"
            label="Run now"
            :loading="pulses.busy[openRow.id] || !!openRow.run_requested"
            @click="act(openRow, 'run')"
          />
          <q-btn v-if="openRow.status === 'active'" flat dense round size="sm" icon="pause" aria-label="Pause" @click="act(openRow, 'pause')">
            <q-tooltip>Pause</q-tooltip>
          </q-btn>
          <q-btn
            v-if="openRow.status === 'paused' && !openRow.pending_sha256"
            flat
            dense
            round
            size="sm"
            icon="play_arrow"
            aria-label="Resume"
            @click="act(openRow, 'resume')"
          />
          <q-toggle
            dense
            size="sm"
            :model-value="!!hereSub?.react"
            label="Pawn reacts here"
            left-label
            class="text-caption"
            @update:model-value="toggleReactHere"
          >
            <q-tooltip>On each alert Pawn reads the entries and tells you in this chat what matters</q-tooltip>
          </q-toggle>
          <q-btn flat dense round size="sm" icon="open_in_new" aria-label="Open in Pulses" @click="openPulses(openRow.id)">
            <q-tooltip>Open in Pulses</q-tooltip>
          </q-btn>
          <q-btn flat dense round size="sm" icon="close" aria-label="Close" @click="open = ''" />
        </div>
        <PulseBlock :pulse-id="openRow.id" mode="compact" :chat-id="chatId" max-height="calc(55vh - 120px)" />
      </div>
    </transition>
  </div>
</template>

<style scoped>
.pulse-dock {
  position: relative;
  border-bottom: 1px solid var(--pawn-border);
  z-index: 3;
}
.strip {
  min-height: 30px;
  overflow-x: auto;
}
.chip {
  --led: var(--pawn-muted);
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 220px;
  padding: 1px 8px;
  border: 1px solid var(--pawn-border);
  background: transparent;
  color: inherit;
  font-size: 12px;
  cursor: pointer;
  clip-path: polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 0 100%);
  transition: background 0.15s, border-color 0.15s;
}
.chip:hover {
  background: var(--pawn-hover);
}
.chip.on {
  border-color: var(--pawn-neon, var(--q-primary));
  background: var(--pawn-active);
}
.chip.ok {
  --led: var(--pawn-ok, var(--q-positive));
}
.chip.warn {
  --led: var(--pawn-warn, var(--q-warning));
}
.chip.info {
  --led: var(--pawn-info, var(--q-info));
}
.led {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--led);
  box-shadow: 0 0 6px var(--led);
  flex: none;
}
.chip.flash .led {
  animation: pulse 0.6s ease-in-out 4;
}
.name {
  min-width: 0;
}
.unread {
  font-family: var(--pawn-mono, monospace);
  font-size: 10px;
  padding: 0 4px;
  color: var(--pawn-bg, #000);
  background: var(--pawn-neon, var(--q-primary));
  box-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 60%, transparent);
}
.overlay {
  position: absolute;
  left: 0;
  right: 0;
  top: 100%;
  max-height: 60vh;
  overflow: hidden;
  background: var(--pawn-bg, var(--q-dark-page));
  border-bottom: 1px solid var(--pawn-neon, var(--q-primary));
  box-shadow: 0 12px 24px var(--pawn-shadow, rgba(0, 0, 0, 0.45));
}
.drop-enter-active,
.drop-leave-active {
  transition: opacity 0.12s, transform 0.12s;
}
.drop-enter-from,
.drop-leave-to {
  opacity: 0;
  transform: translateY(-6px);
}
@keyframes pulse {
  50% {
    transform: scale(1.8);
  }
}
</style>
