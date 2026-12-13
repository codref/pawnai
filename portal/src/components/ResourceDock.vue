<script setup lang="ts">
// The resources dock: a strip under a chat's header listing the vault files
// this chat's turns wrote (any tool, moves followed), newest first. A chip
// opens the file; "All" drops a list over the thread with paths, how often
// the chat wrote each one, and a jump to the answer that wrote it.
// Data: GET /v1/portal/chats/{id}/resources (docs/PORTAL.md#chat-resources).
import { computed, ref } from "vue";
import type { ChatResource } from "@/api";
import { relativeTime } from "@/lib/time";
import { openFile } from "@/router";
import { useFilesStore } from "@/stores/files";

const props = defineProps<{ resources: ChatResource[] }>();
const emit = defineEmits<{ jump: [messageId: string] }>();
const files = useFilesStore();
const open = ref(false);

const CHIPS = 6;
const live = computed(() => props.resources.filter((r) => !r.deleted));
const chips = computed(() => live.value.slice(0, CHIPS));
const more = computed(() => props.resources.length - chips.value.length);

const ICONS: Record<string, string> = {
  note: "description",
  pdf: "picture_as_pdf",
  image: "image",
  audio: "audiotrack",
  base: "table_chart",
  canvas: "dashboard",
  data: "data_object",
  doc: "article",
};
function icon(r: ChatResource): string {
  return ICONS[r.kind] ?? "insert_drive_file";
}

function openRes(r: ChatResource): void {
  if (r.deleted) return;
  files.markSeen(r.key);
  openFile(r.key);
}

function jump(r: ChatResource): void {
  if (!r.message_id) return;
  open.value = false;
  emit("jump", r.message_id);
}
</script>

<template>
  <div v-if="resources.length" class="resource-dock">
    <div class="strip row items-center no-wrap q-px-md q-gutter-x-xs">
      <q-icon name="folder_special" size="16px" class="text-muted" />
      <span class="text-caption text-muted q-mr-xs gt-xs">Resources</span>
      <button
        v-for="r in chips"
        :key="r.key"
        type="button"
        class="chip"
        @click="openRes(r)"
      >
        <q-icon :name="icon(r)" size="13px" />
        <span class="name ellipsis">{{ r.title }}</span>
        <span v-if="files.isUnseen(r.key)" class="unseen" />
        <q-tooltip>
          {{ r.key }}<br />
          written {{ r.count }}× · {{ relativeTime(r.last_at) }}
        </q-tooltip>
      </button>
      <button
        type="button"
        class="chip all"
        :class="{ on: open }"
        :aria-expanded="open"
        @click="open = !open"
      >
        <q-icon name="list" size="13px" />
        <span>{{ more > 0 ? `+${more}` : "All" }}</span>
        <q-tooltip>All files this chat wrote</q-tooltip>
      </button>
    </div>

    <transition name="drop">
      <div v-if="open" class="overlay q-pa-sm">
        <div class="row items-center no-wrap q-mb-xs">
          <span class="text-weight-medium">Resources</span>
          <span class="text-caption text-muted q-ml-sm">{{ live.length }} file{{ live.length === 1 ? "" : "s" }} written by this chat</span>
          <q-space />
          <q-btn flat dense round size="sm" icon="close" aria-label="Close" @click="open = false" />
        </div>
        <div class="list scroll">
          <div v-for="r in resources" :key="r.key" class="res row items-center no-wrap q-py-xs" :class="{ gone: r.deleted }">
            <q-icon :name="icon(r)" size="16px" class="q-mr-sm text-muted" />
            <div class="col" style="min-width: 0">
              <div class="ellipsis" :class="{ link: !r.deleted }" @click="openRes(r)">
                {{ r.title }}
                <span v-if="files.isUnseen(r.key)" class="unseen q-ml-xs" />
              </div>
              <div class="text-caption text-muted ellipsis">{{ r.key }}</div>
            </div>
            <span class="text-caption text-muted q-mx-sm nowrap">
              <template v-if="r.deleted">deleted · </template>
              <template v-else-if="r.count > 1">{{ r.count }}× · </template>
              {{ relativeTime(r.last_at) }}
            </span>
            <q-btn v-if="r.message_id" flat dense round size="sm" icon="move_down" aria-label="Jump to the answer" @click="jump(r)">
              <q-tooltip>Jump to the answer that wrote it</q-tooltip>
            </q-btn>
          </div>
        </div>
      </div>
    </transition>
  </div>
</template>

<style scoped>
.resource-dock {
  position: relative;
  border-bottom: 1px solid var(--pawn-border);
  z-index: 2;
}
.strip {
  min-height: 30px;
  overflow-x: auto;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 220px;
  padding: 1px 8px;
  border: 1px solid var(--pawn-border);
  background: transparent;
  color: inherit;
  font-size: 12px;
  cursor: pointer;
  flex: none;
  transition: background 0.15s, border-color 0.15s;
}
.chip:hover {
  background: var(--pawn-hover);
}
.chip.on {
  border-color: var(--pawn-neon, var(--q-primary));
  background: var(--pawn-active);
}
.chip.all {
  color: var(--pawn-muted);
}
.name {
  min-width: 0;
}
.unseen {
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--q-primary);
  flex: none;
}
.overlay {
  position: absolute;
  left: 0;
  right: 0;
  top: 100%;
  background: var(--pawn-bg, var(--q-dark-page));
  border-bottom: 1px solid var(--pawn-neon, var(--q-primary));
  box-shadow: 0 12px 24px var(--pawn-shadow, rgba(0, 0, 0, 0.45));
}
.list {
  max-height: calc(55vh - 60px);
}
.res + .res {
  border-top: 1px solid var(--pawn-border);
}
.link {
  cursor: pointer;
}
.link:hover {
  color: var(--q-primary);
  text-decoration: underline;
}
.gone {
  opacity: 0.55;
}
.gone .ellipsis:first-child {
  text-decoration: line-through;
}
.nowrap {
  white-space: nowrap;
}
.drop-enter-active,
.drop-leave-active {
  transition: opacity 0.12s, transform 0.12s;
}
.drop-enter-from,
.drop-leave-to {
  opacity: 0;
  transform: translateY(-4px);
}
</style>
