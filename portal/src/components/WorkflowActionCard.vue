<script setup lang="ts">
// A browser workflow action from a chat turn: what Pawn wants to send (or
// sent), with Send / Don't send while it waits for your OK. The same action
// is an Inbox item; whichever you answer first wins (docs/SKILLS.md).
import { computed, onMounted, ref } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type WorkflowAction, type WorkflowActionRef } from "@/api";
import { errorText, notifyError } from "@/lib/errors";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";

const props = defineProps<{ action: WorkflowActionRef }>();
// Approved and done: Pawn carries on in this chat (a follow-up turn).
const emit = defineEmits<{ approved: [runId: string] }>();

const live = ref<WorkflowAction | null>(null);
const busy = ref(false);
const showResult = ref(false);

const status = computed(() => live.value?.status ?? props.action.status);
const summary = computed(() => live.value?.summary ?? props.action.summary);

const BADGE: Record<string, { kind: StatusKind; label: string }> = {
  awaiting_approval: { kind: "warn", label: "waiting for you" },
  running: { kind: "neutral", label: "running" },
  ok: { kind: "ok", label: "done" },
  error: { kind: "danger", label: "failed" },
  rejected: { kind: "neutral", label: "not sent" },
  expired: { kind: "neutral", label: "expired" },
};

onMounted(async () => {
  try {
    live.value = await api().getWorkflowAction(props.action.id);
  } catch {
    // The ref from the answer is enough to show the card.
  }
});

const params = computed(() => {
  const p = (live.value?.args?.params ?? {}) as Record<string, string>;
  const out = Object.entries(p);
  // page_agent_ask: the question that would be sent to the other assistant.
  const q = live.value?.op === "ask" ? live.value?.args?.text : undefined;
  if (typeof q === "string" && q) out.unshift(["question", q]);
  return out;
});

const readText = computed(() => {
  const r = live.value?.result as { steps?: { read?: string; text?: string }[]; read?: { text?: string } } | null;
  if (!r) return "";
  if (r.read?.text) return r.read.text;
  return (r.steps ?? []).filter((s) => s.read && s.text).map((s) => s.text).join("\n\n");
});

async function resolve(verb: "approve" | "reject"): Promise<void> {
  busy.value = true;
  try {
    live.value = await api().resolveWorkflowAction(props.action.id, verb);
    if (verb === "approve" && (live.value.status === "ok" || live.value.status === "error")) {
      emit("approved", props.action.id);
    }
    if (verb === "approve" && live.value.status === "error") {
      Notify.create({ message: `Failed: ${live.value.error ?? "unknown error"}`, position: "bottom-right" });
    }
  } catch (e) {
    if (e instanceof HttpError && e.status === 409) {
      Notify.create({ message: errorText(e), position: "bottom-right" });
      try {
        live.value = await api().getWorkflowAction(props.action.id);
      } catch {
        /* keep the old state */
      }
    } else notifyError(e, "Could not answer the workflow action");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div class="wf-action">
    <div class="row items-center no-wrap q-gutter-sm">
      <q-icon name="smart_button" size="18px" />
      <div class="col">
        <div class="text-weight-medium">{{ summary }}</div>
        <div class="text-caption text-muted">
          <span class="mono">{{ action.workflow }}</span>
          <span v-if="live?.device"> · on {{ live.device }}</span>
        </div>
      </div>
      <StatusBadge :kind="(BADGE[status] ?? BADGE.running).kind" :label="(BADGE[status] ?? BADGE.running).label" />
      <template v-if="status === 'awaiting_approval'">
        <q-btn flat dense no-caps size="sm" label="Don't send" :disable="busy" @click="resolve('reject')" />
        <q-btn unelevated dense no-caps size="sm" color="primary" label="Send" :loading="busy" @click="resolve('approve')" />
      </template>
      <q-btn v-else-if="readText || live?.error" flat dense no-caps size="sm" :label="showResult ? 'Hide' : 'Result'" @click="showResult = !showResult" />
    </div>
    <div v-if="status === 'awaiting_approval' && params.length" class="params q-mt-xs">
      <div v-for="[k, v] in params" :key="k" class="text-caption">
        <span class="mono text-muted">{{ k }}</span>
        <div class="value">{{ v }}</div>
      </div>
    </div>
    <div v-if="showResult" class="q-mt-xs">
      <div v-if="live?.error" class="text-negative text-caption">{{ live.error }}</div>
      <pre v-if="readText" class="read">{{ readText }}</pre>
    </div>
  </div>
</template>

<style scoped>
.wf-action {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.3));
  border-radius: 8px;
  padding: 6px 10px;
  margin-top: 8px;
}
.params .value {
  white-space: pre-wrap;
  padding: 2px 6px;
  margin: 2px 0 4px;
  border-left: 2px solid var(--pawn-border, rgba(128, 128, 128, 0.4));
}
.read {
  font-size: 12px;
  max-height: 260px;
  overflow: auto;
  margin: 0;
  padding: 6px;
  border-radius: 6px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.08));
  white-space: pre-wrap;
}
</style>
