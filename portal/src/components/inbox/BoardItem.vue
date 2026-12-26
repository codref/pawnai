<script setup lang="ts">
// One compact item on the Inbox board. Draggable between columns (and onto a
// brainmap board); right-click has every item action. Watch items show why
// they affect you and the impact actions (Remind me / Track / Not my concern).
import { computed } from "vue";
import type { InboxItem, ItemAction } from "@/api";
import { expiryLabel, kindLabel, kindTone, mentionsOf, webSourceOf } from "@/lib/inbox";
import WebSourceLink from "@/components/WebSourceLink.vue";
import { relativeTime, fullTime } from "@/lib/time";
import { vTarget, type Target } from "@/lib/targets";
import { DND_INBOX_ITEMS, DND_NODES, setDragLabel } from "@/lib/dnd";
import { loginUrl, needsHuman } from "@/lib/browserLive";
import { openBrowser } from "@/router";

const props = withDefaults(
  defineProps<{
    item: InboxItem;
    target: Target;
    focused?: boolean;
    /** Why a Watch item affects you (shown under the text). */
    reason?: string | null;
    /** Show the impact actions (Watch column). */
    impact?: boolean;
    /** Approve / Reject buttons (Approvals strip). */
    proposal?: boolean;
    /** Hide the owner (grouped by person already). */
    hideOwner?: boolean;
    note?: string | null;
  }>(),
  { focused: false, reason: null, impact: false, proposal: false, hideOwner: false, note: null },
);

const emit = defineEmits<{ action: [action: ItemAction, arg?: string]; focus: [] }>();

const mentions = computed(() => mentionsOf(props.item));
const draggable = computed(() => !props.proposal);

function onDragStart(ev: DragEvent): void {
  ev.dataTransfer?.setData(DND_INBOX_ITEMS, JSON.stringify([props.item.id]));
  ev.dataTransfer?.setData(DND_NODES, JSON.stringify({ ids: [`item:${props.item.id}`] }));
  ev.dataTransfer?.setData("text/plain", props.item.text);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
  setDragLabel(ev, props.item.text);
}
</script>

<template>
  <div
    v-target="target"
    class="board-item pawn-tile"
    :class="{ focused, interrupt: item.interrupt }"
    :style="{ '--tile-tone': item.interrupt ? 'var(--pawn-danger)' : kindTone(item.kind) }"
    :data-item="item.id"
    :draggable="draggable"
    tabindex="-1"
    @dragstart="onDragStart"
    @click="emit('focus')"
  >
    <div class="row items-center no-wrap q-gutter-x-xs text-caption meta">
      <span class="pawn-status" :style="{ '--pawn-status': kindTone(item.kind) }">{{ kindLabel(item.kind) }}</span>
      <span v-if="mentions > 1" class="text-warning" :title="`Came back ${mentions} times`">×{{ mentions }}</span>
      <span v-if="item.owner && !hideOwner" class="text-muted ellipsis">· {{ item.owner }}</span>
      <span v-if="item.due" class="text-muted">· due {{ item.due }}</span>
      <q-space />
      <span class="text-muted age" :title="fullTime(item.created_at)">{{ relativeTime(item.created_at) }}</span>
    </div>
    <div class="text q-mt-xs">{{ item.text }}</div>
    <div v-if="webSourceOf(item)" class="text-caption text-muted q-mt-xs ellipsis"><WebSourceLink :item="item" /></div>
    <div v-if="reason" class="text-caption text-muted q-mt-xs">
      <q-icon name="link" size="12px" /> {{ reason }}
    </div>
    <div v-if="note || expiryLabel(item)" class="text-caption text-muted q-mt-xs">
      {{ note || expiryLabel(item) }}
    </div>
    <div v-if="impact" class="row q-gutter-x-xs q-mt-xs actions">
      <q-btn flat dense no-caps size="sm" icon="alarm" label="Remind me" @click.stop="emit('action', 'remind')">
        <q-tooltip>A check on its due date (or the next working day)</q-tooltip>
      </q-btn>
      <q-btn flat dense no-caps size="sm" icon="track_changes" label="Track" @click.stop="emit('action', 'track')">
        <q-tooltip>Follow it as a subject (ledger, night jobs, People note)</q-tooltip>
      </q-btn>
      <q-btn flat dense no-caps size="sm" icon="do_not_disturb_on" label="Not my concern" @click.stop="emit('action', 'not_mine')">
        <q-tooltip>Move it to the ledger; after two from the same person, theirs stop showing here</q-tooltip>
      </q-btn>
    </div>
    <div v-if="needsHuman(item)" class="row q-gutter-x-xs q-mt-xs actions">
      <q-btn flat dense no-caps size="sm" color="primary" icon="login" label="Log in" @click.stop="openBrowser(loginUrl(item))">
        <q-tooltip>Open the page in the server browser (Browser tab) and sign in there</q-tooltip>
      </q-btn>
    </div>
    <div v-if="proposal" class="row q-gutter-x-xs q-mt-xs actions">
      <q-btn flat dense no-caps size="sm" color="positive" icon="check" :label="item.kind === 'voice_unknown' ? 'Name it' : 'Approve'" @click.stop="emit('action', 'approve')" />
      <q-btn flat dense no-caps size="sm" icon="block" :label="item.kind === 'voice_unknown' ? 'Don\'t ask again' : 'Reject'" @click.stop="emit('action', 'reject')" />
    </div>
  </div>
</template>

<style scoped>
.board-item {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 6px 8px;
  background: var(--pawn-bg);
  margin-bottom: 6px;
  cursor: grab;
  outline: none;
}
.board-item.focused {
  outline: 2px solid var(--q-primary);
  outline-offset: 1px;
}
.board-item.interrupt {
  border-left: 3px solid var(--q-negative);
}
.text {
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 13px;
  display: -webkit-box;
  -webkit-line-clamp: 4;
  line-clamp: 4;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.meta .ellipsis {
  max-width: 120px;
}
.age {
  white-space: nowrap;
}
.actions :deep(.q-btn) {
  min-height: 22px;
}
</style>
