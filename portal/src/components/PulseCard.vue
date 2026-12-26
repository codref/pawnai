<script setup lang="ts">
// One pulse event in a chat: an alert, a repair, the agent's change, a run.
// It reads the pulse's live state (shared with every other card about it) so
// an old card still offers only what makes sense now.
import { computed, onMounted, ref } from "vue";
import { api, type ItemAction, type PulseEntry, type PulseEvent, type PulseEventRef } from "@/api";
import { notifyError } from "@/lib/errors";
import { openPreview } from "@/lib/linkPreview";
import { discussDraft } from "@/lib/pulseDisplay";
import { openPulses } from "@/router";
import { useComposerStore } from "@/stores/composer";
import { usePulsesStore } from "@/stores/pulses";
import EntryCard from "./blocks/EntryCard.vue";

const props = withDefaults(
  defineProps<{
    event: PulseEventRef;
    /** The chat this card is in: Discuss drafts there. */
    chatId?: string;
    /** Earlier cards of the same pulse folded into this one. */
    folded?: number;
  }>(),
  { chatId: "", folded: 0 },
);
const emit = defineEmits<{ (e: "unfold"): void }>();
const pulses = usePulsesStore();
const composer = useComposerStore();
const triaged = ref("");
const fetched = ref<PulseEvent | null>(null);
const SHOWN = 5;

onMounted(async () => {
  await pulses.load(props.event.pulse_id);
  // A deleted pulse took its events with it: don't ask for each one.
  if (props.event.kind === "alert" && !logged.value && props.event.id && !gone.value) {
    try {
      fetched.value = await api().pulseEvent(props.event.id);
    } catch {
      /* pruned: the card shows its text */
    }
  }
});

const detail = computed(() => pulses.details[props.event.pulse_id] ?? null);
const gone = computed(() => !!pulses.missing[props.event.pulse_id]);
const busy = computed(() => !!pulses.busy[props.event.pulse_id]);
const name = computed(() => detail.value?.name ?? props.event.name ?? "Pulse");
const logged = computed(() => detail.value?.events.find((e) => e.id === props.event.id) ?? fetched.value);
const idField = computed(() => detail.value?.recipe_info?.id_field || "id");
/** The entries the alert matched, as feed entries (read state from the loaded feed, if any). */
const matched = computed<PulseEntry[]>(() => {
  const raw = (logged.value?.data?.entries as Record<string, unknown>[] | undefined) ?? [];
  const feed = pulses.feeds[props.event.pulse_id]?.entries ?? [];
  return raw.map((data) => {
    const key = String(data[idField.value] ?? JSON.stringify(data));
    const known = feed.find((e) => e.key === key);
    return (
      known ?? {
        key,
        data,
        first_seen_at: logged.value?.created_at ?? null,
        last_seen_at: null,
        changed_at: null,
        gone_at: null,
        alerted_at: logged.value?.created_at ?? null,
        read: false,
        saved: false,
        fresh: false,
        updated: false,
        history: [],
      }
    );
  });
});
const total = computed(() => Number(logged.value?.data?.matches ?? matched.value.length));
const display = computed(() => pulses.feeds[props.event.pulse_id]?.display ?? detail.value?.display ?? null);

function openEntry(e: PulseEntry, url: string): void {
  openPreview(url);
  void pulses.mark(props.event.pulse_id, "read", [e.key]);
}

function discuss(): void {
  const draft = discussDraft(name.value, matched.value, display.value);
  if (props.chatId) composer.setDraft(props.chatId, draft);
  else void pulses.openPulseChat(props.event.pulse_id, draft);
}
const undone = computed(() => !!logged.value?.data?.undone);
const waiting = computed(
  () => !!detail.value && (detail.value.status === "proposed" || !!detail.value.pending_sha256),
);

const KIND_WORDS: Record<string, string> = {
  proposed: "proposed",
  approved: "approved",
  edited: "changed",
  undone: "undone",
  paused: "paused",
  resumed: "resumed",
  deleted: "deleted",
  alert: "alert",
  repaired: "repaired",
  repair_pending: "repair waits for you",
  recipe_changed: "recipe changed",
  offline: "browser offline",
  run: "ran",
};
const kindWord = computed(() => KIND_WORDS[props.event.kind] ?? props.event.kind);
const statusColor = computed(() => {
  const s = detail.value?.status;
  if (s === "active") return "positive";
  if (s === "paused") return "warning";
  if (s === "proposed") return "info";
  return "grey";
});

async function triage(action: ItemAction, word: string): Promise<void> {
  if (!props.event.item_id) return;
  try {
    await api().itemAction(props.event.item_id, action);
    triaged.value = word;
  } catch (e) {
    notifyError(e, "Could not triage the alert");
  }
}
</script>

<template>
  <div class="pulse-card q-mt-sm" :class="`kind-${event.kind}`">
    <div class="row items-center no-wrap q-gutter-x-sm">
      <q-icon name="monitor_heart" size="18px" class="text-primary" />
      <span class="text-weight-medium ellipsis">{{ name }}</span>
      <q-chip v-if="detail" dense size="sm" :color="statusColor" text-color="white" class="q-ml-xs">
        {{ detail.status }}
      </q-chip>
      <q-chip v-else-if="gone" dense size="sm" color="grey" text-color="white">deleted</q-chip>
      <span class="text-caption text-muted ellipsis">{{ kindWord }}</span>
      <q-space />
      <span v-if="detail" class="text-caption text-muted ellipsis gt-xs">{{ detail.schedule }}</span>
    </div>
    <div v-if="folded" class="text-caption text-muted q-mt-xs">
      <a href="#" @click.prevent="emit('unfold')">+{{ folded }} earlier from this pulse</a>
    </div>
    <div v-if="event.kind !== 'alert' && (event.text || logged?.text)" class="text-caption q-mt-xs pulse-text">
      {{ logged?.text || event.text }}
    </div>
    <div v-if="event.kind === 'alert' && matched.length" class="matched q-mt-xs">
      <EntryCard
        v-for="e in matched.slice(0, SHOWN)"
        :key="e.key"
        :entry="e"
        :display="display"
        compact
        @open="(url) => openEntry(e, url)"
        @visit="() => pulses.mark(event.pulse_id, 'read', [e.key])"
      />
      <div v-if="total > SHOWN" class="text-caption q-px-sm q-py-xs">
        <a href="#" @click.prevent="openPulses(event.pulse_id)">+{{ total - SHOWN }} more in the feed</a>
      </div>
    </div>
    <div v-else-if="event.kind === 'alert' && (event.text || logged?.text)" class="text-caption q-mt-xs pulse-text">
      {{ logged?.text || event.text }}
    </div>
    <div v-if="detail?.paused_reason && detail.status === 'paused'" class="text-caption text-warning q-mt-xs">
      {{ detail.paused_reason }}
    </div>

    <div v-if="detail && !gone" class="row items-center q-gutter-xs q-mt-xs">
      <template v-if="waiting">
        <q-btn dense unelevated size="sm" color="primary" label="Approve" :loading="busy" @click="pulses.act(event.pulse_id, 'approve')" />
        <q-btn dense flat size="sm" label="Reject" :disable="busy" @click="pulses.act(event.pulse_id, 'reject')" />
      </template>
      <q-btn v-if="event.kind === 'alert' && matched.length" dense flat size="sm" icon="forum" label="Discuss" @click="discuss">
        <q-tooltip>Put these entries in the message box</q-tooltip>
      </q-btn>
      <template v-if="event.kind === 'alert' && event.item_id">
        <span v-if="triaged" class="text-caption text-muted">{{ triaged }}</span>
        <template v-else>
          <q-btn dense flat size="sm" icon="check" label="Keep" @click="triage('check', 'Kept')">
            <q-tooltip>Wanted: keep it on today's checks (teaches the pulse)</q-tooltip>
          </q-btn>
          <q-btn dense flat size="sm" icon="close" label="Drop" @click="triage('delete', 'Dropped')">
            <q-tooltip>Should not have alerted (teaches the pulse)</q-tooltip>
          </q-btn>
          <q-btn dense flat size="sm" icon="notifications_off" label="Mute" @click="triage('mute', 'Muted')" />
        </template>
      </template>
      <q-btn
        v-if="event.kind === 'edited'"
        dense
        flat
        size="sm"
        icon="undo"
        :label="undone ? 'Undone' : 'Undo'"
        :disable="undone"
        @click="pulses.undo(event.id, event.pulse_id)"
      />
      <q-btn
        v-if="detail.status === 'paused' && !detail.pending_sha256"
        dense
        flat
        size="sm"
        icon="play_arrow"
        label="Resume"
        :loading="busy"
        @click="pulses.act(event.pulse_id, 'resume')"
      />
      <q-btn
        v-if="detail.status === 'active'"
        dense
        flat
        size="sm"
        icon="bolt"
        label="Run now"
        :loading="busy || !!detail.run_requested"
        @click="pulses.act(event.pulse_id, 'run')"
      />
      <q-space />
      <q-btn dense flat round size="sm" icon="open_in_new" aria-label="Open in Pulses" @click="openPulses(event.pulse_id)">
        <q-tooltip>Open in Pulses</q-tooltip>
      </q-btn>
    </div>
  </div>
</template>

<style scoped>
.pulse-card {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.3));
  border-left: 3px solid var(--q-primary);
  border-radius: 6px;
  padding: 6px 10px;
  max-width: 720px;
}
.pulse-card.kind-alert {
  border-left-color: var(--q-accent, #e91e63);
}
.pulse-card.kind-paused,
.pulse-card.kind-offline,
.pulse-card.kind-recipe_changed,
.pulse-card.kind-repair_pending {
  border-left-color: var(--q-warning);
}
.matched {
  border: 1px solid color-mix(in srgb, var(--pawn-border) 70%, transparent);
}
.pulse-text {
  white-space: pre-wrap;
  word-break: break-word;
}
</style>
