<script setup lang="ts">
// Who else gets a pulse's news: other chats and boards, each on every alert
// or as a daily digest, optionally with Pawn reacting (a short take in a
// chat; ghost proposals on a board). The chat that started the pulse always
// gets its alert cards.
import { computed, onMounted, ref } from "vue";
import type { PulseRow, PulseSubscription } from "@/api";
import { relativeTime } from "@/lib/time";
import { openBrainmap, openChat } from "@/router";
import { useBoardsStore } from "@/stores/boards";
import { useChatsStore } from "@/stores/chats";
import { usePulsesStore } from "@/stores/pulses";

const props = defineProps<{ pulse: PulseRow }>();
const pulses = usePulsesStore();
const boards = useBoardsStore();
const chats = useChatsStore();

const adding = ref<"" | "chat" | "board">("");
const target = ref<string | null>(null);
const digest = ref(false);
const react = ref(false);
const filter = ref("");

const subs = computed<PulseSubscription[]>(() => props.pulse.subscribers ?? []);
const chatOptions = computed(() =>
  chats.chats
    .filter((c) => c.conversation_key !== props.pulse.origin_conversation)
    .filter((c) => !filter.value || (c.title || "").toLowerCase().includes(filter.value.toLowerCase()))
    .slice(0, 50)
    .map((c) => ({ label: c.title || "Untitled chat", value: c.id })),
);
const boardOptions = computed(() =>
  boards.dropTargets
    .filter((b) => b.kind !== "items")
    .filter((b) => !filter.value || b.title.toLowerCase().includes(filter.value.toLowerCase()))
    .map((b) => ({ label: b.title, value: b.name })),
);

onMounted(() => {
  if (!boards.loaded) void boards.refresh();
});

function start(kind: "chat" | "board"): void {
  adding.value = kind;
  target.value = null;
  digest.value = false;
  react.value = kind === "board";
  filter.value = "";
}

async function add(): Promise<void> {
  if (!adding.value || !target.value) return;
  const ok = await pulses.subscribe(props.pulse.id, {
    target_kind: adding.value,
    target_ref: target.value,
    mode: digest.value ? "digest" : "alert",
    react: react.value,
  });
  if (ok) adding.value = "";
}

async function toggleReact(s: PulseSubscription): Promise<void> {
  await pulses.subscribe(props.pulse.id, {
    target_kind: s.target_kind,
    target_ref: s.target_ref,
    mode: s.mode,
    cron: s.cron_expression,
    react: !s.react,
  });
}

function openTarget(s: PulseSubscription): void {
  if (s.target_kind === "board") openBrainmap(s.target_ref);
  else if (s.chat_id) openChat(s.chat_id, { pin: true });
}

function filterFn(val: string, update: (fn: () => void) => void): void {
  update(() => (filter.value = val));
}
</script>

<template>
  <div class="pulse-subs">
    <div class="row items-center q-gutter-xs">
      <div class="text-subtitle2 head">Subscribers</div>
      <q-space />
      <q-btn flat dense no-caps size="sm" icon="forum" label="Send to a chat" @click="start('chat')" />
      <q-btn flat dense no-caps size="sm" icon="hub" label="Feed a board" @click="start('board')" />
    </div>
    <div class="text-caption text-muted q-mb-xs">
      The chat that started it gets every alert. Add other chats or boards; with “Pawn reacts”, Pawn reads the
      entries and says what matters (on a board: proposes strings and notes).
    </div>

    <q-list dense separator class="subs">
      <q-item v-for="s in subs" :key="s.id">
        <q-item-section avatar>
          <q-icon :name="s.target_kind === 'board' ? 'hub' : 'forum'" size="18px" />
        </q-item-section>
        <q-item-section>
          <q-item-label>
            <a href="#" @click.prevent="openTarget(s)">{{ s.label || s.target_ref }}</a>
          </q-item-label>
          <q-item-label caption>
            {{ s.mode === "digest" ? `digest · ${s.cron_expression}` : "every alert" }}
            <template v-if="s.last_delivered_at"> · last {{ relativeTime(s.last_delivered_at) }}</template>
          </q-item-label>
        </q-item-section>
        <q-item-section side>
          <q-toggle dense size="sm" :model-value="s.react" label="Pawn reacts" left-label @update:model-value="toggleReact(s)" />
        </q-item-section>
        <q-item-section side>
          <q-btn flat dense round size="sm" icon="close" aria-label="Remove" @click="pulses.unsubscribe(pulse.id, s.id)" />
        </q-item-section>
      </q-item>
      <q-item v-if="!subs.length">
        <q-item-section class="text-muted text-caption">Nobody else yet.</q-item-section>
      </q-item>
    </q-list>

    <div v-if="adding" class="adder row items-center q-gutter-sm q-mt-sm">
      <q-select
        v-model="target"
        dense
        outlined
        emit-value
        map-options
        use-input
        input-debounce="0"
        class="col"
        :label="adding === 'chat' ? 'Chat' : 'Board'"
        :options="adding === 'chat' ? chatOptions : boardOptions"
        @filter="filterFn"
      />
      <q-toggle v-model="digest" dense label="Daily digest" />
      <q-toggle v-model="react" dense label="Pawn reacts" />
      <q-btn unelevated dense no-caps color="primary" label="Add" :disable="!target" @click="add" />
      <q-btn flat dense no-caps label="Cancel" @click="adding = ''" />
    </div>
  </div>
</template>

<style scoped>
.head {
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 12px;
  color: var(--pawn-muted);
}
.subs {
  border: 1px solid var(--pawn-border);
}
.adder {
  padding: 8px;
  border: 1px dashed var(--pawn-border);
}
</style>
