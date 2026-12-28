<script setup lang="ts">
// System chats in the chat sidebar: one row per quality issue. Faults the
// automatic checks found and answers the user flagged (docs/QUALITY.md).
import { computed, ref } from "vue";
import type { QualityIssue } from "@/api";
import { loadJson, saveJson } from "@/lib/storage";
import { fullTime, relativeTime } from "@/lib/time";
import { useQualityStore } from "@/stores/quality";
import { useTabsStore } from "@/stores/tabs";

const quality = useQualityStore();
const tabs = useTabsStore();
const KEY = "chat.systemOpen";
const open = ref(loadJson<boolean>(KEY, false));
const showClosed = ref(false);
const rows = computed(() => (showClosed.value ? [...quality.open, ...quality.closed] : quality.open));

function toggle(value: boolean): void {
  open.value = value;
  saveJson(KEY, value);
  if (value) void quality.refresh();
}
function active(i: QualityIssue): boolean {
  return tabs.active?.kind === "chat" && tabs.active.ref === i.chat_id;
}
</script>

<template>
  <q-expansion-item :model-value="open" dense header-class="drawer-section" @update:model-value="toggle">
    <template #header>
      <q-item-section avatar><q-icon name="bug_report" /></q-item-section>
      <q-item-section>System</q-item-section>
      <q-item-section v-if="quality.unseen" side>
        <span class="sys-new" :aria-label="`${quality.unseen} new`">{{ quality.unseen }}</span>
      </q-item-section>
    </template>
    <div class="q-pa-xs">
      <button
        v-for="i in rows"
        :key="i.id"
        type="button"
        class="sys-row"
        :class="[`sys-row--${i.status}`, { active: active(i), 'sys-row--new': i.unseen }]"
        @click="quality.openIssue(i.id)"
        @dblclick="quality.openIssue(i.id, { pin: true })"
      >
        <span class="sys-led" />
        <span class="sys-code">{{ i.code }}</span>
        <span class="col ellipsis-1">{{ i.title }}</span>
        <span class="count">{{ i.count }}×</span>
        <span class="age">
          {{ relativeTime(i.last_seen) }}
          <q-tooltip :delay="600">Last seen {{ fullTime(i.last_seen) }}</q-tooltip>
        </span>
      </button>
      <div v-if="!rows.length" class="text-caption text-muted q-pa-sm">
        No open faults. Flag a bad answer with the flag under it, or type /flag.
      </div>
      <q-btn
        v-if="quality.closed.length"
        flat
        dense
        no-caps
        size="sm"
        class="text-muted"
        :label="showClosed ? 'Hide closed' : `Show closed (${quality.closed.length})`"
        @click="showClosed = !showClosed"
      />
    </div>
  </q-expansion-item>
</template>

<style>
.sys-row {
  display: flex;
  gap: 8px;
  width: 100%;
  padding: 5px 8px;
  align-items: center;
  border: 0;
  border-radius: 4px;
  background: transparent;
  cursor: pointer;
  color: inherit;
  font: inherit;
  text-align: left;
}
.sys-row:hover {
  background: var(--pawn-hover);
}
.sys-row.active {
  background: var(--pawn-active);
}
.sys-row .count,
.sys-row .age {
  flex: none;
  font-size: 0.72rem;
  font-weight: 400;
  color: var(--pawn-muted);
}
.sys-row--fixed,
.sys-row--dismissed {
  opacity: 0.6;
}
.sys-row--new {
  font-weight: 600;
}
.sys-led {
  flex: none;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--pawn-hot, var(--pawn-fault));
}
.sys-row--fixed .sys-led {
  background: var(--q-positive);
}
.sys-row--dismissed .sys-led {
  background: var(--pawn-muted);
}
.sys-code {
  flex: none;
  font-family: var(--pawn-mono);
  font-size: 0.72rem;
  color: var(--pawn-muted);
}
.sys-new {
  min-width: 18px;
  padding: 0 5px;
  border-radius: 9px;
  background: var(--pawn-hot, var(--pawn-fault));
  color: #fff;
  font-size: 0.7rem;
  line-height: 18px;
  text-align: center;
}
body.pawn-skin-cyberpunk .sys-new {
  border-radius: 0;
  font-family: var(--pawn-mono);
  clip-path: polygon(0 0, calc(100% - 4px) 0, 100% 4px, 100% 100%, 4px 100%, 0 calc(100% - 4px));
}
body.pawn-skin-cyberpunk.body--dark .sys-new {
  color: #14030b;
}
body.pawn-skin-cyberpunk .sys-code {
  color: var(--pawn-neon);
}
body.pawn-skin-cyberpunk .sys-led {
  border-radius: 0;
}
body.pawn-skin-cyberpunk.body--dark .sys-row--new .sys-led {
  box-shadow: 0 0 6px var(--pawn-hot);
  animation: sys-blink 1.6s steps(2, jump-none) infinite;
}
@keyframes sys-blink {
  50% {
    opacity: 0.25;
  }
}
@media (prefers-reduced-motion: reduce) {
  body.pawn-skin-cyberpunk.body--dark .sys-row--new .sys-led {
    animation: none;
  }
}
</style>
