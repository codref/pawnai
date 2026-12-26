<script setup lang="ts">
// Flag an answer as bad. The first click saves the flag and opens a small
// panel for an optional reason and note (docs/QUALITY.md#flags).
import { ref } from "vue";
import { api, type AnswerFlag, type FlagReason } from "@/api";
import { FLAG_REASONS } from "@/lib/flag";
import { notifyError } from "@/lib/errors";
import { useQualityStore } from "@/stores/quality";

const props = defineProps<{ messageId: string; flag: AnswerFlag | null }>();
const emit = defineEmits<{ change: [flag: AnswerFlag | null] }>();
const quality = useQualityStore();
const open = ref(false);
const note = ref("");

async function save(reason: FlagReason | null): Promise<void> {
  try {
    emit("change", await api().flagAnswer(props.messageId, { reason, note: note.value }));
    void quality.refresh();
  } catch (e) {
    notifyError(e, "Could not flag the answer");
  }
}

async function onOpen(): Promise<void> {
  note.value = props.flag?.note ?? "";
  if (!props.flag?.by_user) await save(null);
}

/** The note is kept when the panel closes, however it closes. */
function onClose(): void {
  if (props.flag?.by_user && note.value.trim() !== (props.flag.note ?? "")) void save(props.flag.reason);
}

async function remove(): Promise<void> {
  try {
    const left = await api().unflagAnswer(props.messageId);
    note.value = "";
    emit("change", left);
    open.value = false;
    void quality.refresh();
  } catch (e) {
    notifyError(e, "Could not remove the flag");
  }
}

function toIssue(): void {
  const id = props.flag?.issue_id;
  open.value = false;
  if (id) void quality.openIssue(id);
}
</script>

<template>
  <q-btn
    flat
    dense
    round
    size="xs"
    :icon="flag?.by_user ? 'flag' : 'outlined_flag'"
    :aria-label="flag?.by_user ? 'Change flag' : 'Flag bad answer'"
    class="flag-btn"
    :class="{ 'flag-btn--on': flag }"
  >
    <q-tooltip>
      {{ flag?.by_user ? "Flagged as a bad answer" : flag ? "Pawn noticed a problem here. Click to flag it too." : "Flag as a bad answer" }}
    </q-tooltip>
    <q-menu v-model="open" anchor="top left" self="bottom left" class="flag-panel" @show="onOpen" @before-hide="onClose">
      <div class="q-pa-sm">
        <div class="section-label q-px-none">Flagged. What went wrong?</div>
        <div class="row q-gutter-xs q-mb-sm">
          <button
            v-for="r in FLAG_REASONS"
            :key="r.value"
            type="button"
            class="flag-reason"
            :class="{ on: flag?.reason === r.value }"
            :aria-pressed="flag?.reason === r.value"
            @click="save(flag?.reason === r.value ? null : r.value)"
          >
            {{ r.label }}
          </button>
        </div>
        <q-input
          v-model="note"
          dense
          outlined
          placeholder="Note (optional)"
          aria-label="Note"
          maxlength="2000"
          @keyup.enter="open = false"
        />
        <div class="row items-center q-mt-xs">
          <q-btn flat dense no-caps size="sm" label="Remove flag" @click="remove" />
          <q-space />
          <q-btn flat dense no-caps size="sm" color="primary" label="Open issue" @click="toIssue" />
        </div>
      </div>
    </q-menu>
  </q-btn>
</template>

<style>
.flag-btn--on {
  color: var(--pawn-hot, var(--pawn-fault));
}
.flag-panel {
  width: 300px;
}
.flag-reason {
  padding: 2px 9px;
  border: 1px solid var(--pawn-border);
  border-radius: 10px;
  background: transparent;
  color: inherit;
  font-size: 12px;
  cursor: pointer;
}
.flag-reason:hover {
  background: var(--pawn-hover);
}
.flag-reason.on {
  border-color: var(--pawn-hot, var(--pawn-fault));
  color: var(--pawn-hot, var(--pawn-fault));
}
body.pawn-skin-cyberpunk .flag-reason {
  border-radius: 0;
  font-family: var(--pawn-mono);
}
body.pawn-skin-cyberpunk.body--dark .flag-btn--on .q-icon {
  filter: drop-shadow(0 0 5px var(--pawn-hot));
}
</style>
