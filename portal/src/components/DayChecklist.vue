<script setup lang="ts">
// The Day checklist: things to make sure happen on this day (Inbox "Check",
// "+ Add a check", or the planning chat). Unresolved checks from earlier days
// are carried onto today until ticked, moved or dropped.
import { computed, ref } from "vue";
import { api, type InboxItem, type ItemAction, type PlannerCheck } from "@/api";
import { startTask } from "@/lib/actions";
import { notifyError } from "@/lib/errors";
import { dayFromNow, nextMonday, nextWorkingDay, sourceLabel } from "@/lib/inbox";
import { vTarget, type Target } from "@/lib/targets";
import { openFile, openSession } from "@/router";
import { useInboxStore } from "@/stores/inbox";
import WebSourceLink from "@/components/WebSourceLink.vue";

const props = defineProps<{ date: string; checks: PlannerCheck[] }>();
const emit = defineEmits<{ changed: [] }>();

const inbox = useInboxStore();
const draft = ref("");
const adding = ref(false);

const open = computed(() => props.checks.filter((c) => c.status === "planned"));
const carried = computed(() => open.value.filter((c) => c.carried).length);

function dayOf(c: InboxItem): string {
  return String(c.payload?.check_day ?? "");
}

function shortDay(day: string): string {
  const [y, m, d] = day.split("-").map(Number);
  if (!y || !m || !d) return day;
  return new Date(y, m - 1, d).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

async function act(c: PlannerCheck, action: ItemAction, arg?: string): Promise<void> {
  if (await inbox.act(c, action, arg)) emit("changed");
}

function toggle(c: PlannerCheck, on: boolean): void {
  // Unticking reopens it on the day it was ticked for.
  void act(c, on ? "done" : "check", on ? undefined : dayOf(c) || props.date);
}

async function add(): Promise<void> {
  const text = draft.value.trim();
  if (!text || adding.value) return;
  adding.value = true;
  try {
    await api().createCheck(text, props.date);
    draft.value = "";
    emit("changed");
  } catch (e) {
    notifyError(e, "Could not add the check");
  } finally {
    adding.value = false;
  }
}

function target(c: PlannerCheck): Target {
  return { kind: "item", ref: c.id, label: c.text.slice(0, 40), text: c.text };
}
</script>

<template>
  <div class="checklist">
    <div class="rail-head">
      Checks ({{ open.length }})
      <span v-if="carried" class="carried-count">{{ carried }} carried over</span>
    </div>
    <div
      v-for="c in checks"
      :key="c.id"
      v-target="target(c)"
      class="check-row row no-wrap items-start"
      :class="{ done: c.status === 'done', carried: c.carried }"
    >
      <q-checkbox
        dense
        size="sm"
        class="q-mr-xs"
        :model-value="c.status === 'done'"
        :disable="inbox.busy.has(c.id)"
        :aria-label="c.status === 'done' ? 'Reopen' : 'Done'"
        @update:model-value="(v: boolean) => toggle(c, v)"
      />
      <div class="col" style="min-width: 0">
        <div class="check-text">{{ c.text }}</div>
        <div class="text-caption text-muted row items-center q-gutter-x-xs">
          <span v-if="c.carried" class="carried-tag">from {{ shortDay(dayOf(c)) }}</span>
          <button
            v-if="c.source_kind === 'session' && c.source_ref"
            type="button"
            class="link"
            @click="openSession(c.source_ref, {}, 'items')"
          >
            {{ sourceLabel(c) }}
          </button>
          <WebSourceLink :item="c" />
        </div>
      </div>
      <q-btn flat dense round size="sm" icon="more_horiz" aria-label="Check options">
        <q-menu anchor="bottom right" self="top right">
          <q-list dense style="min-width: 190px">
            <template v-if="c.status === 'planned'">
              <q-item v-close-popup clickable @click="act(c, 'check', nextWorkingDay())">
                <q-item-section>Move to next working day</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="act(c, 'check', nextMonday())">
                <q-item-section>Move to next Monday</q-item-section>
              </q-item>
              <q-item clickable>
                <q-item-section>Move to…</q-item-section>
                <q-item-section side><q-icon name="chevron_right" /></q-item-section>
                <q-menu anchor="top end" self="top start">
                  <q-date
                    minimal
                    flat
                    mask="YYYY-MM-DD"
                    :model-value="nextWorkingDay()"
                    :options="(d: string) => d >= dayFromNow(0).replace(/-/g, '/')"
                    @update:model-value="(d: string) => act(c, 'check', d)"
                  />
                </q-menu>
              </q-item>
              <q-item v-close-popup clickable @click="startTask(c)">
                <q-item-section>Make it a task…</q-item-section>
              </q-item>
              <q-separator />
              <q-item v-close-popup clickable @click="act(c, 'mute')">
                <q-item-section>Drop (mute)</q-item-section>
              </q-item>
            </template>
            <q-item v-if="c.note_key" v-close-popup clickable @click="openFile(c.note_key!, { pin: true })">
              <q-item-section>Open item note</q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
    </div>
    <div v-if="!checks.length" class="text-caption text-muted q-mb-xs">Nothing to check.</div>
    <q-input
      v-model="draft"
      dense
      borderless
      class="add-check"
      placeholder="+ Add a check…"
      aria-label="Add a check"
      :loading="adding"
      @keydown.enter.prevent="add"
    />
  </div>
</template>

<style scoped>
.checklist {
  margin-bottom: 12px;
}
.rail-head {
  display: flex;
  gap: 8px;
  align-items: baseline;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--pawn-muted);
  padding: 10px 0 4px;
}
.carried-count {
  color: var(--pawn-warn, var(--q-warning));
  text-transform: none;
  letter-spacing: 0;
  font-weight: 400;
}
.check-row {
  padding: 3px 0;
}
.check-row.done .check-text {
  text-decoration: line-through;
  opacity: 0.6;
}
.check-text {
  white-space: pre-wrap;
  word-break: break-word;
}
.carried-tag {
  color: var(--pawn-warn, var(--q-warning));
}
.link {
  border: 0;
  background: transparent;
  color: inherit;
  font: inherit;
  padding: 0;
  cursor: pointer;
  text-decoration: underline dotted;
}
.add-check :deep(.q-field__control) {
  min-height: 28px;
}
</style>
