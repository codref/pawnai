<script setup lang="ts">
// Coworker item card shared by the Inbox and, later, the session and Day agenda.
import type { InboxItem, ItemAction } from "@/api";
import { openBrainmap, openBrowser, openFile, openPulses, openSession } from "@/router";
import { loginUrl, needsHuman } from "@/lib/browserLive";
import { usePulsesStore } from "@/stores/pulses";
import { relativeTime, fullTime } from "@/lib/time";
import { vTarget, type Target } from "@/lib/targets";
import {
  dayFromNow,
  expiryLabel,
  isMuted,
  isOpen,
  isProposal,
  kindLabel,
  kindTone,
  mentionsOf,
  nextMonday,
  nextWorkingDay,
  sourceLabel,
  verbsFor,
  webSourceOf,
  type Verb,
} from "@/lib/inbox";
import WebSourceLink from "@/components/WebSourceLink.vue";
import StatusBadge from "@/components/StatusBadge.vue";
import { computed } from "vue";
import { useBoardsStore } from "@/stores/boards";
import { DND_NODES, setDragLabel } from "@/lib/dnd";

const props = withDefaults(
  defineProps<{
    item: InboxItem;
    selected?: boolean;
    checkbox?: boolean;
    sourceLink?: boolean;
    /** Hide "Open session" when the card is already inside that session. */
    sessionLink?: boolean;
    busy?: boolean;
    /** Keyboard cursor (Inbox j/k). */
    focused?: boolean;
    target?: Target | null;
    /** Item ids a drag carries (the whole selection when this card is in it). */
    dragIds?: string[] | null;
  }>(),
  {
    selected: false,
    checkbox: true,
    sourceLink: false,
    sessionLink: true,
    busy: false,
    focused: false,
    target: null,
    dragIds: null,
  },
);

const boards = useBoardsStore();
const onBoards = computed(() => boards.pinnedIn.get(`item:${props.item.id}`) ?? []);

function nodeIds(): string[] {
  const ids = props.dragIds?.length ? props.dragIds : [props.item.id];
  return ids.map((i) => `item:${i}`);
}

function onDragStart(ev: DragEvent): void {
  const ids = nodeIds();
  ev.dataTransfer?.setData(DND_NODES, JSON.stringify({ ids }));
  ev.dataTransfer?.setData("text/plain", props.item.text);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "link";
  setDragLabel(ev, ids.length > 1 ? `${ids.length} items → board` : props.item.text);
}

function sendToBoard(): void {
  boards.openPicker({ ids: nodeIds() });
}

const emit = defineEmits<{
  toggle: [on: boolean];
  action: [action: ItemAction, arg?: string];
  filterSource: [];
}>();

function isoDay(offsetDays: number): string {
  const d = new Date();
  d.setDate(d.getDate() + offsetDays);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

function inlineVerbs(item: InboxItem): Verb[] {
  return verbsFor(item).filter((v) => !["delete", "later", "ignore", "check"].includes(v.action));
}

function act(action: ItemAction, arg?: string): void {
  emit("action", action, arg);
}
</script>

<template>
  <div
    v-target="target"
    :data-item="item.id"
    class="item-card pawn-tile row no-wrap q-mb-sm"
    :class="{ closed: !isOpen(item), muted: isMuted(item), interrupt: item.interrupt, focused }"
    :style="{ '--tile-tone': item.interrupt ? 'var(--pawn-danger)' : kindTone(item.kind) }"
  >
    <q-checkbox
      v-if="checkbox"
      dense
      size="sm"
      class="q-mr-sm self-start"
      :model-value="selected"
      @update:model-value="(v: boolean) => emit('toggle', v)"
    />
    <div class="col" style="min-width: 0">
      <div class="row items-center q-gutter-x-xs text-caption">
        <span class="pawn-status" :style="{ '--pawn-status': kindTone(item.kind) }">{{ kindLabel(item.kind) }}</span>
        <StatusBadge v-if="item.interrupt" kind="danger" label="interrupt" />
        <StatusBadge
          v-if="mentionsOf(item) > 1"
          kind="warn"
          :label="`mentioned again (${mentionsOf(item)}×)`"
        />
        <span v-if="item.lane === 'fold'" class="text-muted" title="Today's inbox budget was used">· below the fold</span>
        <span v-if="expiryLabel(item)" class="text-muted" :title="item.expires_at ?? ''">· {{ expiryLabel(item) }}</span>
        <span v-if="item.status !== 'new'" class="text-muted">
          {{ item.status }}<template v-if="item.snooze_until"> until {{ item.snooze_until.slice(0, 10) }}</template>
        </span>
        <span v-if="item.owner" class="text-muted">· {{ item.owner }}</span>
        <span v-if="item.due" class="text-muted">· due {{ item.due }}</span>
        <q-space />
        <span class="age text-muted" :title="fullTime(item.created_at)">{{ relativeTime(item.created_at) }}</span>
      </div>
      <div class="item-text q-mt-xs" data-pawn-anchor-root>{{ item.text }}</div>
      <div v-if="item.quote" class="item-quote text-caption q-mt-xs">“{{ item.quote }}”</div>
      <div v-if="item.reason" class="text-caption text-muted q-mt-xs">{{ item.reason }}</div>
      <div v-if="webSourceOf(item)" class="text-caption text-muted q-mt-xs ellipsis"><WebSourceLink :item="item" /></div>
      <div class="row items-center q-mt-xs q-gutter-x-xs actions">
        <q-btn
          v-if="needsHuman(item)"
          flat
          dense
          no-caps
          size="sm"
          color="primary"
          icon="login"
          label="Log in"
          @click="openBrowser(loginUrl(item))"
        >
          <q-tooltip>Open the page in the server browser (Browser tab) and sign in there</q-tooltip>
        </q-btn>
        <q-btn
          v-if="sessionLink && item.source_kind === 'session' && item.source_ref"
          flat
          dense
          no-caps
          size="sm"
          icon="graphic_eq"
          label="Open session"
          @click="openSession(item.source_ref, {}, 'items')"
        />
        <template v-if="item.source_kind === 'pulse' && item.source_ref">
          <q-btn
            flat
            dense
            no-caps
            size="sm"
            icon="forum"
            label="Open chat"
            @click="usePulsesStore().openPulseChat(item.source_ref)"
          >
            <q-tooltip>The pulse's chat: change it by talking to Pawn there</q-tooltip>
          </q-btn>
          <q-btn flat dense round size="sm" icon="monitor_heart" aria-label="Open in Pulses" @click="openPulses(item.source_ref)">
            <q-tooltip>Open in Pulses</q-tooltip>
          </q-btn>
        </template>
        <q-btn
          v-if="sourceLink && item.source_ref"
          flat
          dense
          no-caps
          size="sm"
          icon="link"
          class="text-muted"
          :label="sourceLabel(item)"
          @click="emit('filterSource')"
        >
          <q-tooltip>Show every item from this source</q-tooltip>
        </q-btn>
        <q-btn
          v-for="b in onBoards"
          :key="b.name"
          flat
          dense
          no-caps
          size="sm"
          icon="dashboard"
          class="text-muted"
          :label="b.title"
          @click="openBrainmap(b.name, `item:${item.id}`)"
        >
          <q-tooltip>On this board (filed off the Items board)</q-tooltip>
        </q-btn>
        <q-space />
        <q-btn
          flat
          dense
          round
          size="sm"
          icon="move_to_inbox"
          class="board-handle"
          aria-label="Send to a board"
          draggable="true"
          @dragstart="onDragStart"
          @click="sendToBoard"
        >
          <q-tooltip>Send to a board · or drag this onto a board in the sidebar</q-tooltip>
        </q-btn>
        <template v-if="isOpen(item)">
          <q-btn-dropdown
            v-if="!isProposal(item)"
            split
            flat
            dense
            no-caps
            size="sm"
            icon="event_available"
            label="Check"
            :loading="busy"
            @click="act('check', nextWorkingDay())"
          >
            <q-list dense style="min-width: 180px">
              <q-item-label header class="q-py-xs">Make sure it happens — on the Day checklist of…</q-item-label>
              <q-item v-close-popup clickable @click="act('check', dayFromNow(0))">
                <q-item-section>Today</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="act('check', nextWorkingDay())">
                <q-item-section>Next working day</q-item-section>
                <q-item-section side class="text-caption">{{ nextWorkingDay() }}</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="act('check', nextMonday())">
                <q-item-section>Next Monday</q-item-section>
              </q-item>
              <q-separator />
              <q-date
                minimal
                flat
                mask="YYYY-MM-DD"
                :model-value="nextWorkingDay()"
                :options="(d: string) => d >= dayFromNow(0).replace(/-/g, '/')"
                @update:model-value="(d: string) => act('check', d)"
              />
            </q-list>
            <q-tooltip>Check on {{ nextWorkingDay() }} (arrow: pick a day)</q-tooltip>
          </q-btn-dropdown>
          <q-btn
            v-for="v in inlineVerbs(item)"
            :key="v.action"
            flat
            dense
            no-caps
            size="sm"
            :icon="v.icon"
            :label="v.label"
            :loading="busy"
            @click="act(v.action)"
          />
          <q-btn v-if="!isProposal(item)" flat dense no-caps size="sm" icon="snooze" label="Later">
            <q-menu anchor="bottom right" self="top right">
              <q-list dense style="min-width: 160px">
                <q-item v-close-popup clickable @click="act('later', isoDay(1))">
                  <q-item-section>Tomorrow</q-item-section>
                </q-item>
                <q-item v-close-popup clickable @click="act('later', isoDay(7))">
                  <q-item-section>Next week</q-item-section>
                </q-item>
                <q-separator />
                <q-date
                  minimal
                  flat
                  mask="YYYY-MM-DD"
                  :model-value="isoDay(1)"
                  :options="(d: string) => d >= isoDay(1).replace(/-/g, '/')"
                  @update:model-value="(d: string) => act('later', d)"
                />
              </q-list>
            </q-menu>
          </q-btn>
        </template>
        <span v-else-if="item.status === 'planned'" class="text-caption text-muted">
          check on {{ String(item.payload?.check_day ?? "") }}
        </span>
        <q-btn
          v-else-if="isMuted(item)"
          flat
          dense
          no-caps
          size="sm"
          icon="volume_up"
          label="Unmute"
          :loading="busy"
          @click="act('unmute')"
        />
        <q-btn
          v-else-if="item.status === 'expired'"
          flat
          dense
          no-caps
          size="sm"
          icon="restore"
          label="Reopen"
          :loading="busy"
          @click="act('reopen')"
        />
        <q-btn
          v-if="isOpen(item) && item.lane && !['inbox', 'approvals'].includes(item.lane)"
          flat
          dense
          no-caps
          size="sm"
          icon="move_up"
          label="To my inbox"
          :loading="busy"
          @click="act('promote')"
        >
          <q-tooltip>Move this into For you</q-tooltip>
        </q-btn>
        <q-btn
          flat
          dense
          round
          size="sm"
          icon="hub"
          aria-label="Show web"
          @click="openBrainmap('items', `item:${item.id}`)"
        >
          <q-tooltip>Show web: what this item is tied to, two strings out</q-tooltip>
        </q-btn>
        <q-btn
          v-if="item.note_key"
          flat
          dense
          round
          size="sm"
          icon="description"
          aria-label="Open note"
          @click="openFile(item.note_key, { pin: true })"
        >
          <q-tooltip>Open {{ item.note_key }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="delete" aria-label="Delete" @click="act('delete')" />
      </div>
    </div>
  </div>
</template>

<style scoped>
.board-handle {
  cursor: grab;
}
.item-card {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 8px 10px;
  background: var(--pawn-bg);
}
.item-card.closed {
  opacity: 0.7;
}
.item-card.muted {
  opacity: 0.55;
}
.item-card.focused {
  outline: 2px solid var(--q-primary);
  outline-offset: 1px;
}
.item-card.interrupt {
  border-left: 3px solid var(--q-negative);
}
.item-text {
  white-space: pre-wrap;
  word-break: break-word;
}
.item-quote {
  font-style: italic;
  border-left: 2px solid var(--pawn-border);
  padding-left: 8px;
}
.actions :deep(.q-btn) {
  min-height: 24px;
}
</style>
