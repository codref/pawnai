<script setup lang="ts">
// One user board in the sidebar: open it, rename, tag, pin, file, archive, delete.
import { computed, ref } from "vue";
import type { Board, FolderNode } from "@/api";
import { useBoardsStore } from "@/stores/boards";
import { useChatsStore } from "@/stores/chats";
import { useTabsStore } from "@/stores/tabs";
import { closeRef, openBrainmap } from "@/router";
import { confirmAction, promptTags, promptText } from "@/lib/dialogs";
import { relativeTime } from "@/lib/time";
import { DND_BOARD, DND_NODES, draggedNodes, hasType, leftElement, setDragLabel } from "@/lib/dnd";
import { useStylesStore } from "@/stores/styles";
import { useEntryDecor } from "@/components/style/useEntryDecor";
import TagDots from "@/components/style/TagDots.vue";
import { vPeek, type PeekData } from "@/lib/peek";
import { boardPeek } from "@/lib/peekData";

/** `compact`: a tree row (TreeList owns padding, hover and selection). */
const props = defineProps<{ board: Board; dense?: boolean; compact?: boolean }>();
const boards = useBoardsStore();
const chats = useChatsStore();
const tabs = useTabsStore();

const ICON: Record<string, string> = { manual: "dashboard", lens: "filter_alt", question: "bedtime", items: "hub" };
const styles = useStylesStore();
const decor = useEntryDecor("board", () => props.board.name, () => ICON[props.board.kind] ?? "dashboard");
const flatFolders = computed(() => {
  const out: FolderNode[] = [];
  const walk = (list: FolderNode[]) => list.forEach((f) => (out.push(f), walk(f.children)));
  walk(chats.folders);
  return out;
});
function peekData(): PeekData {
  return boardPeek(props.board, {
    folders: chats.folders,
    icon: decor.icon.value,
    iconStyle: decor.iconStyle.value ?? null,
  });
}
const active = computed(() => tabs.active?.kind === "brainmap" && tabs.active.ref === props.board.name);

// Drop target: Inbox items (HTML5 drag) and brainmap cards (pointer drag reads data-board-drop).
const dropHot = ref(false);
const droppable = computed(() => props.board.kind !== "items");
/** The built-in Items board can't be filed, pinned, archived or deleted. */
const builtin = computed(() => props.board.kind === "items");

function onDragStart(ev: DragEvent): void {
  if (builtin.value) return;
  ev.dataTransfer?.setData(DND_BOARD, props.board.name);
  ev.dataTransfer?.setData("text/plain", props.board.title);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
  setDragLabel(ev, props.board.title);
}

function onDragOver(ev: DragEvent): void {
  if (!droppable.value || !hasType(ev, DND_NODES)) return;
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "link";
  dropHot.value = true;
}

function onDragLeave(ev: DragEvent): void {
  if (leftElement(ev)) dropHot.value = false;
}

async function onDrop(ev: DragEvent): Promise<void> {
  dropHot.value = false;
  const nodes = draggedNodes(ev);
  if (!droppable.value || !nodes) return;
  ev.preventDefault();
  ev.stopPropagation();
  await boards.sendToBoard({ name: props.board.name }, nodes.ids, nodes.from);
}

async function rename(): Promise<void> {
  const title = await promptText("Rename board", props.board.title);
  if (title?.trim()) await boards.patch(props.board.name, { title: title.trim() });
}

async function editTags(): Promise<void> {
  const tags = await promptTags(props.board.tags);
  if (tags) await boards.patch(props.board.name, { tags });
}

async function remove(): Promise<void> {
  const ok = await confirmAction(
    "Delete board",
    `Delete “${props.board.title}”? Its cards stay where they came from; its chat becomes an ordinary chat.`,
    "Delete",
  );
  if (ok && (await boards.remove(props.board.name))) closeRef("brainmap", props.board.name);
}
</script>

<template>
  <div
    v-peek="peekData"
    class="board-row"
    :class="[compact ? 'row items-center no-wrap full-width board-compact' : ['hit', { active, dense }], decor.stripeClass.value]"
    :style="decor.stripeStyle.value"
    :data-board-drop="droppable ? board.name : undefined"
    :draggable="!builtin"
    :data-drop-hot="dropHot || undefined"
    @dragstart="onDragStart"
    @click="openBrainmap(board.name)"
    @dragover="onDragOver"
    @dragleave="onDragLeave"
    @drop="onDrop"
  >
    <q-icon
      :name="decor.icon.value"
      class="type-board"
      :class="[compact ? 'row-icon' : 'hit-icon', { tinted: decor.iconStyle.value }]"
      :style="decor.iconStyle.value"
    />
    <span class="col ellipsis-1">{{ board.title }}</span>
    <TagDots :tags="board.tags" />
    <q-icon v-if="board.pinned" name="push_pin" size="12px" class="text-muted q-mr-xs" />
    <span v-if="board.updated_at" class="age">{{ relativeTime(board.updated_at) }}</span>
    <q-menu context-menu touch-position auto-close>
      <q-list dense style="min-width: 180px">
        <q-item clickable @click="openBrainmap(board.name)"><q-item-section>Open</q-item-section></q-item>
        <template v-if="!builtin">
        <q-item clickable @click="rename"><q-item-section>Rename…</q-item-section></q-item>
        <q-item clickable @click="editTags"><q-item-section>Edit tags…</q-item-section></q-item>
        <q-item
          clickable
          @click="styles.openEditor({ kind: 'board', ref: board.name, title: board.title, defaultIcon: ICON[board.kind] ?? 'dashboard' })"
        >
          <q-item-section>Appearance…</q-item-section>
        </q-item>
        <q-item clickable @click="boards.patch(board.name, { pinned: !board.pinned })">
          <q-item-section>{{ board.pinned ? "Unpin" : "Pin" }}</q-item-section>
        </q-item>
        <q-item clickable>
          <q-item-section>Move to folder</q-item-section>
          <q-item-section side><q-icon name="chevron_right" /></q-item-section>
          <q-menu anchor="top end" self="top start" auto-close>
            <q-list dense style="min-width: 160px">
              <q-item v-if="board.folder_id" clickable @click="boards.patch(board.name, { unfile: true })">
                <q-item-section>Unfiled</q-item-section>
              </q-item>
              <q-item
                v-for="f in flatFolders"
                :key="f.id"
                clickable
                @click="boards.patch(board.name, { folder_id: f.id })"
              >
                <q-item-section>{{ f.name }}</q-item-section>
              </q-item>
            </q-list>
          </q-menu>
        </q-item>
        <q-item clickable @click="boards.patch(board.name, { archived: !board.archived })">
          <q-item-section>{{ board.archived ? "Unarchive" : "Archive" }}</q-item-section>
        </q-item>
        <q-separator />
        <q-item clickable class="text-negative" @click="remove"><q-item-section>Delete…</q-item-section></q-item>
        </template>
      </q-list>
    </q-menu>
  </div>
</template>

<style scoped>
.board-compact {
  min-height: 28px;
}
.type-board {
  color: var(--q-accent);
  opacity: 0.85;
}
.type-board.tinted {
  opacity: 1;
}
.board-row[data-drop-hot] {
  outline: 2px dashed var(--q-primary);
  outline-offset: -2px;
}
.board-row.active {
  background: var(--pawn-selected, rgba(0, 0, 0, 0.06));
}
</style>
