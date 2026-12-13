<script setup lang="ts">
// Results of the header search, grouped by kind, with a keyboard cursor
// that GlobalSearch drives (move / activate). Emits `picked` after a hit opens.
import { computed, nextTick, ref, watch } from "vue";
import type { SearchResults } from "@/api";
import { openChat, openClip, openSession } from "@/router";
import { colorOf } from "@/lib/highlights";
import { annotationWhere, clipTarget, dirOf, fileHitIcon, openAnnotation, openFileHit } from "@/lib/searchHits";
import { vTarget } from "@/lib/targets";
import { fullTime, relativeTime } from "@/lib/time";
import { useTabsStore } from "@/stores/tabs";
import { useChatsStore } from "@/stores/chats";
import ChatRow from "./ChatRow.vue";

const props = defineProps<{ results: SearchResults }>();
const emit = defineEmits<{ (e: "picked"): void }>();
const tabs = useTabsStore();

interface Entry {
  id: string;
  run: (pin: boolean) => void;
}

/** Every hit in display order, for the keyboard cursor. */
const entries = computed<Entry[]>(() => {
  const r = props.results;
  return [
    ...r.chats.map((c) => ({ id: `chat:${c.id}`, run: (pin: boolean) => openChat(c.id, { pin }) })),
    ...(r.files ?? []).map((f) => ({ id: `file:${f.key}`, run: (pin: boolean) => openFileHit(f, pin) })),
    ...(r.sessions ?? []).map((s) => ({
      id: `session:${s.session_id}`,
      run: (pin: boolean) => openSession(s.session_id, { pin }),
    })),
    ...r.messages.map((m) => ({
      id: `message:${m.id}`,
      // Scroll to the message (an archived one is revealed first).
      run: (pin: boolean) => {
        openChat(m.chat_id, { pin });
        useChatsStore().requestFocus(m.chat_id, m.id);
      },
    })),
    ...r.clips.map((c) => ({ id: `clip:${c.id}`, run: (pin: boolean) => openClip(c.id, { pin }) })),
    ...r.annotations.map((a) => ({ id: `annotation:${a.id}`, run: () => openAnnotation(a) })),
  ];
});

const cursor = ref(-1);
const root = ref<HTMLElement | null>(null);
watch(
  () => props.results,
  () => (cursor.value = -1),
);
const cursorId = computed(() => entries.value[cursor.value]?.id ?? "");

function pick(id: string, pin = false): void {
  entries.value.find((e) => e.id === id)?.run(pin);
  emit("picked");
}

function move(delta: number): void {
  const n = entries.value.length;
  if (!n) return;
  cursor.value = cursor.value < 0 ? (delta > 0 ? 0 : n - 1) : (cursor.value + delta + n) % n;
  void nextTick(() => root.value?.querySelector(".cursor")?.scrollIntoView({ block: "nearest" }));
}

/** Enter: open the hit under the cursor, else the first one. */
function activate(pin = false): boolean {
  const e = entries.value[cursor.value < 0 ? 0 : cursor.value];
  if (!e) return false;
  pick(e.id, pin);
  return true;
}

defineExpose({ move, activate });

const total = computed(() => entries.value.length);
</script>

<template>
  <div ref="root" class="search-results">
    <div v-if="results.tags?.length" class="q-px-sm q-py-xs">
      <span v-for="t in results.tags" :key="t" class="tag-chip">#{{ t }}</span>
    </div>
    <div v-if="!total" class="text-caption text-muted q-pa-md text-center">Nothing matches.</div>

    <template v-if="results.chats.length">
      <div class="section-label">Chats</div>
      <div
        v-for="c in results.chats"
        :key="c.id"
        :class="{ cursor: cursorId === `chat:${c.id}` }"
        class="chat-hit"
        @click="emit('picked')"
      >
        <ChatRow :chat="c" dense />
      </div>
    </template>

    <template v-if="results.files?.length">
      <div class="section-label">Files</div>
      <div
        v-for="f in results.files"
        :key="f.key"
        class="hit"
        :class="{
          active: tabs.active?.kind === 'file' && tabs.active.ref === f.key,
          cursor: cursorId === `file:${f.key}`,
        }"
        @click="pick(`file:${f.key}`, $event.ctrlKey || $event.metaKey)"
      >
        <q-icon :name="fileHitIcon(f.kind)" class="text-muted hit-icon" />
        <div class="col" style="min-width: 0">
          <div class="row no-wrap items-center">
            <span class="col ellipsis-1">{{ f.title }}</span>
            <span v-if="f.modified" class="age">
              {{ relativeTime(f.modified) }}
              <q-tooltip :delay="600">{{ fullTime(f.modified) }}</q-tooltip>
            </span>
          </div>
          <div class="text-caption text-muted ellipsis-1">{{ dirOf(f.key) || "/" }}</div>
          <div v-if="f.snippet" class="text-caption snippet">{{ f.snippet }}</div>
          <div v-if="f.tags.length">
            <span v-for="t in f.tags" :key="t" class="tag-chip">#{{ t }}</span>
          </div>
        </div>
      </div>
    </template>

    <template v-if="results.sessions?.length">
      <div class="section-label">Sessions</div>
      <div
        v-for="s in results.sessions"
        :key="s.session_id"
        class="hit"
        :class="{ cursor: cursorId === `session:${s.session_id}` }"
        @click="pick(`session:${s.session_id}`, $event.ctrlKey || $event.metaKey)"
      >
        <q-icon name="graphic_eq" class="text-muted hit-icon" />
        <div class="col" style="min-width: 0">
          <div class="row no-wrap items-center">
            <span class="col ellipsis-1">{{ s.title }}</span>
            <span v-if="s.created_at" class="age">{{ relativeTime(s.created_at) }}</span>
          </div>
          <div v-if="s.snippet" class="text-caption snippet">{{ s.snippet }}</div>
        </div>
      </div>
    </template>

    <template v-if="results.messages.length">
      <div class="section-label">Messages</div>
      <div
        v-for="m in results.messages"
        :key="m.id"
        class="hit"
        :class="{ cursor: cursorId === `message:${m.id}` }"
        @click="pick(`message:${m.id}`, $event.ctrlKey || $event.metaKey)"
      >
        <q-icon :name="m.role === 'user' ? 'person' : 'smart_toy'" class="text-muted hit-icon" />
        <div class="col" style="min-width: 0">
          <div class="row no-wrap items-center">
            <span class="col ellipsis-1">{{ m.chat_title || "Untitled chat" }}</span>
            <q-badge v-if="m.archived" outline color="grey" label="archived" class="q-mr-xs" />
            <span v-if="m.created_at" class="age">{{ relativeTime(m.created_at) }}</span>
          </div>
          <div class="text-caption snippet">{{ m.snippet }}</div>
        </div>
      </div>
    </template>

    <template v-if="results.clips.length">
      <div class="section-label">Clips</div>
      <div
        v-for="c in results.clips"
        :key="c.id"
        v-target="clipTarget(c)"
        class="hit"
        :class="{ cursor: cursorId === `clip:${c.id}` }"
        @click="pick(`clip:${c.id}`, $event.ctrlKey || $event.metaKey)"
      >
        <q-icon name="content_cut" class="text-muted hit-icon" />
        <span class="col ellipsis-1">{{ c.title || "Clip" }}</span>
        <span v-if="c.created_at" class="age">{{ relativeTime(c.created_at) }}</span>
      </div>
    </template>

    <template v-if="results.annotations.length">
      <div class="section-label">Annotations</div>
      <div
        v-for="a in results.annotations"
        :key="a.id"
        class="hit"
        :class="{ cursor: cursorId === `annotation:${a.id}` }"
        @click="pick(`annotation:${a.id}`, $event.ctrlKey || $event.metaKey)"
      >
        <span class="ann-swatch hit-icon ann-hit-swatch" :class="`ann-c-${colorOf(a.color)}`" />
        <div class="col" style="min-width: 0">
          <div v-if="a.anchor?.exact" class="text-caption ellipsis-1 ann-hit-quote">“{{ a.anchor.exact }}”</div>
          <div v-if="a.body_md" class="text-caption snippet ellipsis-1">{{ a.body_md }}</div>
          <div class="text-caption text-muted ellipsis-1">
            <q-icon v-if="a.side_chat_id" name="forum" size="12px" />
            {{ annotationWhere(a) }}
          </div>
        </div>
      </div>
    </template>
  </div>
</template>

<style scoped>
.search-results {
  padding: 4px;
}
.hit {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 6px 8px;
  border-radius: 6px;
  cursor: pointer;
}
.hit:hover {
  background: var(--pawn-hover);
}
.hit.active {
  background: var(--pawn-active);
}
.hit.cursor,
.chat-hit.cursor {
  background: var(--pawn-active);
  box-shadow: inset 2px 0 0 var(--q-primary);
  border-radius: 6px;
}
.hit-icon {
  margin-top: 1px;
  flex: none;
  width: 18px;
  font-size: var(--pawn-row-icon);
}
.hit-icon.ann-hit-swatch {
  width: 12px;
  height: 12px;
  margin: 3px 3px 0;
}
.ann-hit-quote {
  font-style: italic;
}
.snippet {
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  overflow-wrap: anywhere;
}
</style>
