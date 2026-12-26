<script setup lang="ts">
// Global quick drop: press `q` anywhere (not while typing) to drop a thought
// without leaving the current tab. Enter saves, Shift+Enter adds a line.
import { nextTick, ref, watch } from "vue";
import { Notify } from "quasar";
import { dueLabel, remindPresets } from "@/lib/drops";
import { quickDropOpen, submitDrop } from "@/lib/quickDrop";
import type { Drop } from "@/api";

const text = ref("");
const extract = ref(false);
const remindAt = ref("");
const presets = ref(remindPresets());
const busy = ref(false);
const field = ref<{ focus: () => void } | null>(null);

watch(quickDropOpen, async (open) => {
  if (!open) return;
  presets.value = remindPresets();
  await nextTick();
  field.value?.focus();
});

async function save(): Promise<void> {
  if (busy.value || !text.value.trim()) return;
  busy.value = true;
  const receipt = await submitDrop(text.value, extract.value, remindAt.value);
  busy.value = false;
  if (!receipt) return;
  const due = receipt.remind_at ? dueLabel({ remind_at: receipt.remind_at } as Drop)?.text : "";
  text.value = "";
  extract.value = false;
  remindAt.value = "";
  quickDropOpen.value = false;
  Notify.create({ message: due ? `Reminder set: ${due}` : "Dropped", icon: due ? "alarm" : "bolt", timeout: 1500 });
}

function onEnter(ev: KeyboardEvent): void {
  if (ev.shiftKey || ev.isComposing) return;
  ev.preventDefault();
  void save();
}
</script>

<template>
  <q-dialog v-model="quickDropOpen" position="top">
    <q-card class="qd-card">
      <div class="qd-head">
        <span class="qd-tag">DROP</span>
        <span class="qd-hint">Enter to save · Shift+Enter newline · Esc to close</span>
      </div>
      <q-input
        ref="field"
        v-model="text"
        type="textarea"
        autogrow
        borderless
        dense
        class="qd-input"
        placeholder="Drop a thought, comment or reminder…"
        @keydown.enter="onEnter"
      />
      <div class="qd-foot">
        <q-checkbox v-model="extract" dense size="xs" label="also extract tasks" />
        <q-btn flat dense no-caps size="sm" icon="alarm" :label="remindAt ? presets.find((p) => p.at === remindAt)?.label : 'remind me'">
          <q-menu>
            <q-list dense style="min-width: 170px">
              <q-item v-for="p in presets" :key="p.label" v-close-popup clickable @click="remindAt = p.at">
                <q-item-section>{{ p.label }}</q-item-section>
              </q-item>
              <q-item v-if="remindAt" v-close-popup clickable @click="remindAt = ''"><q-item-section>No reminder</q-item-section></q-item>
            </q-list>
          </q-menu>
        </q-btn>
        <q-space />
        <q-btn flat dense no-caps label="Cancel" @click="quickDropOpen = false" />
        <q-btn dense no-caps unelevated label="Drop" class="qd-go" :loading="busy" :disable="!text.trim()" @click="save" />
      </div>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.qd-card {
  width: min(640px, 94vw);
  margin-top: 12vh;
  background: #0b0f1a;
  color: #dff6ff;
  border: 1px solid #5ce1ff;
  box-shadow: 0 0 24px rgba(92, 225, 255, 0.25);
  padding: 10px 14px 12px;
}
.qd-head {
  display: flex;
  align-items: baseline;
  gap: 10px;
  font-family: var(--pawn-mono, ui-monospace, monospace);
  font-size: 11px;
  letter-spacing: 0.12em;
}
.qd-tag {
  color: #ff4d9a;
}
.qd-hint {
  color: #7f93a8;
  letter-spacing: 0;
}
.qd-input {
  min-height: 64px;
  font-size: 15px;
}
.qd-input :deep(textarea) {
  color: #dff6ff;
}
.qd-foot {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}
.qd-go {
  background: #5ce1ff;
  color: #04121a;
}
</style>
