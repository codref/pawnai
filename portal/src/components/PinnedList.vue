<script setup lang="ts">
// What the sidebar keeps at hand: the built-in Items board first, then pinned
// boards and pinned chats. Shown in the pinned chip's flyout or docked inline.
import { computed } from "vue";
import { useBoardsStore } from "@/stores/boards";
import { useChatsStore } from "@/stores/chats";
import BoardRow from "./BoardRow.vue";
import ChatRow from "./ChatRow.vue";

const boards = useBoardsStore();
const chats = useChatsStore();
const items = computed(() => boards.boards.find((b) => b.kind === "items") ?? null);
const pinnedChats = computed(() => chats.pinned.filter((c) => !chats.nested(c)));
</script>

<template>
  <div class="pinned-list">
    <BoardRow v-if="items" :board="items" dense />
    <BoardRow v-for="b in boards.pinned" :key="b.name" :board="b" dense />
    <ChatRow v-for="c in pinnedChats" :key="c.id" :chat="c" dense />
    <div v-if="!boards.pinned.length && !pinnedChats.length" class="text-caption text-muted q-px-sm q-py-xs">
      Right-click a chat or board → Pin to keep it here.
    </div>
  </div>
</template>

<style scoped>
/* BoardRow's root is a `.hit` row; ChatSidebar styles it the same way. */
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
.hit :deep(.hit-icon) {
  margin-top: 1px;
  flex: none;
  width: 18px;
  font-size: var(--pawn-row-icon);
}
</style>
