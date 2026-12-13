<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import type { Annotation, Board, Chat, ChatSort, Clip, FileHit, FolderNode, SearchResults, TagNode } from "@/api";
import { api } from "@/api";
import { useAnnotationsStore } from "@/stores/annotations";
import { useChatsStore, type ChatView } from "@/stores/chats";
import { useFilesStore } from "@/stores/files";
import { useTabsStore } from "@/stores/tabs";
import { closeRef, openChat, openClip, openFile, openSession } from "@/router";
import { confirmAction, promptText } from "@/lib/dialogs";
import { DND_BOARD, DND_CHAT, DND_FILE, DND_FOLDER, draggedKeys, hasType, leftElement } from "@/lib/dnd";
import { SIDEBAR_TYPES, kindShown, mergeItems, type SidebarKind } from "@/lib/sidebarTypes";
import { ICONS } from "@/lib/icons";
import type { SegmentOption } from "@/lib/segment";
import { useComposerStore } from "@/stores/composer";
import { notifyError } from "@/lib/errors";
import { loadJson, saveJson } from "@/lib/storage";
import { fullTime, relativeTime } from "@/lib/time";
import { colorOf } from "@/lib/highlights";
import { openPreview } from "@/lib/linkPreview";
import type { TreeItem } from "@/lib/tree";
import { vTarget, type Target } from "@/lib/targets";
import { useBoardsStore } from "@/stores/boards";
import { useStylesStore } from "@/stores/styles";
import { headerAccent, headerBackground, swatchVar } from "@/lib/palette";
import BoardRow from "./BoardRow.vue";
import NewBoardDialog from "./NewBoardDialog.vue";
import ChatRow from "./ChatRow.vue";
import PinnedChip from "./PinnedChip.vue";
import PinnedList from "./PinnedList.vue";
import SegmentedControl from "./SegmentedControl.vue";
import SelectionBar from "./SelectionBar.vue";
import TreeList from "./TreeList.vue";

const chats = useChatsStore();
const files = useFilesStore();
const tabs = useTabsStore();
const boards = useBoardsStore();
const styles = useStylesStore();

/** Folder rows: custom icon, tint (or header colour), and header stripe. */
function folderIcon(id: string | undefined, open: boolean): string {
  const custom = id ? styles.entry("folder", id)?.icon : null;
  return custom || (open ? ICONS.folderOpen : ICONS.folder);
}
function folderIconStyle(id: string | undefined): Record<string, string> | undefined {
  const s = id ? styles.entry("folder", id) : null;
  const color = swatchVar(s?.icon_tint) ?? headerAccent(s?.header);
  return color ? { color } : undefined;
}
function folderStripe(id: string | undefined): Record<string, string> | undefined {
  const s = id ? styles.entry("folder", id) : null;
  const bg = headerBackground(s?.header, "180deg");
  return bg ? { "--pawn-stripe": bg, "--pawn-stripe-accent": headerAccent(s?.header) ?? "transparent" } : undefined;
}

// ── pinned chip / dock ───────────────────────────────────────────────────
const pinsDocked = ref(loadJson<boolean>("chat.pinsDocked", false));
watch(pinsDocked, (v) => saveJson("chat.pinsDocked", v));
const pinsOpen = ref(loadJson<boolean>("chat.pinsOpen", true));
watch(pinsOpen, (v) => saveJson("chat.pinsOpen", v));

// ── type filter (chats, boards, …) ───────────────────────────────────────
const typeFilter = ref<SidebarKind[]>(loadJson<SidebarKind[]>("chat.typeFilter", []));
watch(typeFilter, (v) => saveJson("chat.typeFilter", v));
function toggleType(kind: SidebarKind): void {
  // No filter means every type is shown (every box ticked).
  const cur = typeFilter.value.length ? typeFilter.value : SIDEBAR_TYPES.map((t) => t.kind);
  const next = cur.includes(kind) ? cur.filter((k) => k !== kind) : [...cur, kind];
  // Unticking the last type, or ticking them all, goes back to everything.
  typeFilter.value = !next.length || next.length === SIDEBAR_TYPES.length ? [] : next;
}
const showChats = computed(() => kindShown(typeFilter.value, "chat"));
const showBoards = computed(() => kindShown(typeFilter.value, "board"));

// ── boards ───────────────────────────────────────────────────────────────
const newBoard = ref<{ folderId: string | null; tags: string[] } | null>(null);
function openNewBoard(folderId: string | null = null, tags: string[] = []): void {
  newBoard.value = { folderId, tags };
}
onMounted(() => void boards.refresh());

// ── search ───────────────────────────────────────────────────────────────
const query = ref("");
const results = ref<SearchResults | null>(null);
const searching = ref(false);
let searchTimer: ReturnType<typeof setTimeout> | undefined;
let searchSeq = 0;

watch(query, (raw) => {
  // Quasar's `clearable` sets the model to null, not "".
  const q = raw ?? "";
  clearTimeout(searchTimer);
  if (!q.trim()) {
    searchSeq++; // drop any in-flight search so it can't repopulate results
    results.value = null;
    searching.value = false;
    return;
  }
  searchTimer = setTimeout(async () => {
    const seq = ++searchSeq;
    searching.value = true;
    try {
      const res = await api().search(q.trim());
      if (seq === searchSeq) results.value = res;
    } catch (e) {
      notifyError(e, "Search failed");
    } finally {
      if (seq === searchSeq) searching.value = false;
    }
  }, 250);
});
// Ctrl/Cmd+K focuses search from anywhere.
const searchInput = ref<{ focus: () => void; select?: () => void } | null>(null);
function onGlobalKey(ev: KeyboardEvent): void {
  if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    searchInput.value?.focus();
    searchInput.value?.select?.();
  }
}
onMounted(() => window.addEventListener("keydown", onGlobalKey));
onBeforeUnmount(() => {
  clearTimeout(searchTimer);
  window.removeEventListener("keydown", onGlobalKey);
});

function searchTag(path: string): void {
  query.value = `#${path} `;
  searchInput.value?.focus();
}

const FILE_ICONS: Record<string, string> = {
  markdown: ICONS.markdown,
  pdf: ICONS.pdf,
  docx: ICONS.doc,
  image: ICONS.image,
  audio: "audiotrack",
};
function fileHitIcon(kind: string): string {
  return FILE_ICONS[kind] ?? "insert_drive_file";
}

function dirOf(key: string): string {
  const i = key.lastIndexOf("/");
  return i > 0 ? key.slice(0, i) : "";
}

function openHit(hit: FileHit, pin = false): void {
  files.markSeen(hit.key);
  openFile(hit.key, { pin });
}

/** Open what an annotation is on and scroll to its highlight. */
function openAnnotation(a: Annotation): void {
  const annotations = useAnnotationsStore();
  if (a.target_kind === "file") openFile(a.target_ref);
  else if (a.target_kind === "clip") openClip(a.target_ref);
  else if (a.target_kind === "web") {
    // A note dropped from the browser companion: open the page in the reader,
    // which paints its notes; the focus request below scrolls to this one.
    openPreview(a.target_ref);
  } else if (a.target_kind === "message" && a.context?.chat_id) {
    openChat(a.context.chat_id);
    chats.requestFocus(a.context.chat_id, a.target_ref);
  } else if (a.side_chat_id) {
    openChat(a.side_chat_id);
    return;
  } else {
    notifyError(new Error("Its target is gone"), "Cannot open annotation");
    return;
  }
  annotations.requestFocus(a.id);
}

function annotationWhere(a: Annotation): string {
  const label = a.context?.label || a.target_ref.split("/").pop() || a.target_ref;
  const kind = a.target_kind === "message" ? "chat" : a.target_kind;
  return `${kind} · ${label}`;
}

const resultCount = computed(() =>
  results.value
    ? results.value.chats.length +
      results.value.messages.length +
      (results.value.files?.length ?? 0) +
      results.value.clips.length +
      results.value.annotations.length +
      (results.value.sessions?.length ?? 0)
    : 0,
);

// ── create ───────────────────────────────────────────────────────────────
async function newChat(opts: { folder_id?: string | null; tags?: string[] } = {}): Promise<void> {
  const chat = await chats.createChat(opts);
  if (chat) openChat(chat.id, { pin: true });
}

/** The "New" menu: one entry per sidebar type, in `folderId` (null = Unfiled). */
function createKind(kind: SidebarKind, folderId: string | null = null): void {
  if (kind === "board") openNewBoard(folderId);
  else void newChat({ folder_id: folderId });
}

async function newFolder(parentId: string | null = null): Promise<void> {
  const name = await promptText(parentId ? "New subfolder" : "New folder");
  if (name) await chats.createFolder(name, parentId);
  if (parentId) expandKey(`f:${parentId}`);
}

// ── view + sort ──────────────────────────────────────────────────────────
const views: SegmentOption<ChatView>[] = [
  { value: "folders", label: "Folders", icon: ICONS.folder },
  { value: "tags", label: "Tags", icon: ICONS.tag },
  { value: "all", label: "All", icon: ICONS.list },
];
const sortOptions: { value: ChatSort; label: string }[] = [
  { value: "updated", label: "Last updated" },
  { value: "created", label: "Created" },
  { value: "name", label: "Name" },
  { value: "tag", label: "Tag" },
];
const sortLabel = computed(
  () => sortOptions.find((o) => o.value === chats.sort.sort)?.label ?? chats.sort.sort,
);

// Side chats nest under their parent row, so the flat lists skip them.
const topChats = computed(() => chats.chats.filter((c) => !chats.nested(c)));
/** The All view: chats and boards in one list, filtered by type. */
const allItems = computed(() =>
  mergeItems(showBoards.value ? boards.userBoards : [], showChats.value ? topChats.value : [], chats.sort),
);

// ── folders view (QTree) ─────────────────────────────────────────────────
interface TreeNode extends TreeItem {
  kind: "folder" | "chat" | "unfiled" | "board";
  label: string;
  folder?: FolderNode;
  chat?: Chat;
  board?: Board;
  count?: number;
  children?: TreeNode[];
}

const expanded = ref<string[]>(loadJson<string[]>("chat.expanded", ["unfiled"]));
watch(expanded, (v) => saveJson("chat.expanded", v));
function expandKey(key: string): void {
  if (!expanded.value.includes(key)) expanded.value = [...expanded.value, key];
}

const folderNodes = computed<TreeNode[]>(() => {
  // Pinned chats also stay in their folder, so folder counts match.
  const byFolder = new Map<string | null, Chat[]>();
  for (const c of chats.chats) {
    if (chats.nested(c)) continue;
    const k = c.folder_id ?? null;
    byFolder.set(k, [...(byFolder.get(k) ?? []), c]);
  }
  const chatNode = (c: Chat, depth = 0): TreeNode => {
    const kids = depth < 4 ? (chats.sideChildren.get(c.id) ?? []) : [];
    return {
      key: `c:${c.id}`,
      kind: "chat",
      label: c.title,
      chat: c,
      expandable: kids.length > 0,
      children: kids.map((k) => chatNode(k, depth + 1)),
    };
  };
  // Boards sit in folders next to chats (pinned ones too, like chats).
  const boardsIn = new Map<string | null, Board[]>();
  for (const b of boards.userBoards) {
    const k = b.folder_id ?? null;
    boardsIn.set(k, [...(boardsIn.get(k) ?? []), b]);
  }
  const boardNode = (b: Board): TreeNode => ({ key: `b:${b.name}`, kind: "board", label: b.title, board: b });
  // One list per folder, chats and boards interleaved by the active sort.
  const itemsIn = (id: string | null): TreeNode[] =>
    mergeItems(
      showBoards.value ? (boardsIn.get(id) ?? []) : [],
      showChats.value ? (byFolder.get(id) ?? []) : [],
      chats.sort,
    ).map((it) => (it.kind === "board" ? boardNode(it.board) : chatNode(it.chat)));
  const build = (f: FolderNode): TreeNode => {
    const subfolders = f.children.map(build);
    const items = itemsIn(f.id);
    return {
      key: `f:${f.id}`,
      kind: "folder",
      label: f.name,
      folder: f,
      // Filtered counts follow what the row would show when opened.
      count:
        (showChats.value ? f.chat_count : 0) + (showBoards.value ? (boardsIn.get(f.id)?.length ?? 0) : 0),
      expandable: true,
      children: [...subfolders, ...items],
    };
  };
  const unfiled = itemsIn(null);
  return [
    ...chats.folders.map(build),
    {
      key: "unfiled",
      kind: "unfiled",
      label: "Unfiled",
      count: unfiled.length,
      expandable: true,
      children: unfiled,
    },
  ];
});

function folderContains(root: FolderNode, id: string): boolean {
  return root.id === id || root.children.some((c) => folderContains(c, id));
}
function findFolder(nodes: FolderNode[], id: string): FolderNode | null {
  for (const n of nodes) {
    if (n.id === id) return n;
    const hit = findFolder(n.children, id);
    if (hit) return hit;
  }
  return null;
}

// ── multi-select (Ctrl/Shift-click in the folders tree) ──────────────────
const picked = ref<string[]>([]);
const pickable = (node: TreeNode): boolean => node.kind === "chat" || node.kind === "folder" || node.kind === "board";
watch(
  () => [chats.view, results.value] as const,
  () => (picked.value = []),
);

async function deletePicked(keys: string[] = picked.value): Promise<void> {
  const chatIds = keys.filter((k) => k.startsWith("c:")).map((k) => k.slice(2));
  const folderIds = keys.filter((k) => k.startsWith("f:")).map((k) => k.slice(2));
  const boardNames = keys.filter((k) => k.startsWith("b:")).map((k) => k.slice(2));
  if (!chatIds.length && !folderIds.length && !boardNames.length) return;
  const parts = [
    chatIds.length ? `${chatIds.length} chat${chatIds.length > 1 ? "s" : ""} and their messages (this also resets Pawn's memory of them)` : "",
    boardNames.length
      ? `${boardNames.length} board${boardNames.length > 1 ? "s" : ""} (their cards stay where they came from)`
      : "",
    folderIds.length
      ? `${folderIds.length} folder${folderIds.length > 1 ? "s" : ""} (their contents move to the parent folder)`
      : "",
  ].filter(Boolean);
  const ok = await confirmAction("Delete selection", `Delete ${parts.join(" and ")}?`);
  if (!ok) return;
  for (const id of chatIds) {
    if (await chats.deleteChat(id)) closeRef("chat", id);
  }
  for (const name of boardNames) {
    if (await boards.remove(name)) closeRef("brainmap", name);
  }
  for (const id of folderIds) await chats.deleteFolder(id);
  picked.value = [];
}

function onFolderDragStart(ev: DragEvent, f: FolderNode): void {
  ev.dataTransfer?.setData(DND_FOLDER, f.id);
  ev.dataTransfer?.setData("text/plain", f.name);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
}

/** The folder a tree row stands for when something is dropped on it. */
function folderOfNode(node: TreeNode): string | null {
  if (node.kind === "folder") return node.folder?.id ?? null;
  if (node.kind === "chat") return node.chat?.folder_id ?? null;
  if (node.kind === "board") return node.board?.folder_id ?? null;
  return null;
}

function acceptsChatDrag(ev: DragEvent): boolean {
  return hasType(ev, DND_CHAT) || hasType(ev, DND_BOARD) || hasType(ev, DND_FOLDER) || hasType(ev, DND_FILE);
}

function onRowDragOver(ev: DragEvent, node: TreeNode): void {
  if (!acceptsChatDrag(ev)) return;
  // A file only lands on a folder (or Unfiled): it starts a chat there.
  if (hasType(ev, DND_FILE) && (node.kind === "chat" || node.kind === "board")) return;  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = hasType(ev, DND_FILE) ? "copy" : "move";
}

function onRowDrop(ev: DragEvent, node: TreeNode): void {
  void dropInto(ev, folderOfNode(node));
}

/** Drop chats, folders or a vault file into a folder (targetId) or Unfiled/root (null). */
async function dropInto(ev: DragEvent, targetId: string | null): Promise<void> {
  ev.preventDefault();
  ev.stopPropagation();
  rootOver.value = false;
  const multi = draggedKeys(ev);
  const chatIds: string[] = [];
  const folderIds: string[] = [];
  const boardNames: string[] = [];
  if (multi.length) {
    for (const k of multi) {
      if (k.startsWith("c:")) chatIds.push(k.slice(2));
      else if (k.startsWith("f:")) folderIds.push(k.slice(2));
      else if (k.startsWith("b:")) boardNames.push(k.slice(2));
    }
  } else {
    const chatId = ev.dataTransfer?.getData(DND_CHAT);
    const folderId = ev.dataTransfer?.getData(DND_FOLDER);
    const boardName = ev.dataTransfer?.getData(DND_BOARD);
    if (chatId) chatIds.push(chatId);
    if (folderId) folderIds.push(folderId);
    if (boardName) boardNames.push(boardName);
  }
  const filePath = ev.dataTransfer?.getData(DND_FILE);
  if (chatIds.length || folderIds.length || boardNames.length) {
    let moved = false;
    for (const id of folderIds) {
      if (id === targetId) continue;
      const moving = findFolder(chats.folders, id);
      if (moving && targetId && folderContains(moving, targetId)) {
        notifyError(new Error("A folder can't move into itself"));
        continue;
      }
      if (moving && (moving.parent_id ?? null) === targetId) continue;
      await chats.moveFolder(id, targetId);
      moved = true;
    }
    for (const id of chatIds) {
      const chat = chats.byId.get(id);
      if (chat && (chat.folder_id ?? null) === targetId) continue;
      await chats.moveChat(id, targetId);
      moved = true;
    }
    for (const name of boardNames) {
      const board = boards.byName.get(name);
      if (!board || board.kind === "items" || (board.folder_id ?? null) === targetId) continue;
      await boards.patch(name, targetId ? { folder_id: targetId } : { unfile: true });
      moved = true;
    }
    if (moved) {
      expandKey(targetId ? `f:${targetId}` : "unfiled");
      picked.value = [];
    }
  } else if (filePath) {
    const chat = await chats.createChat({ folder_id: targetId });
    if (!chat) return;
    useComposerStore().addNote(chat.id, filePath);
    openChat(chat.id, { pin: true });
  }
}

// Empty space below the folder tree is the top level: chats go to Unfiled,
// folders to the root.
const rootOver = ref(false);
function onRootDragOver(ev: DragEvent): void {
  if (ev.defaultPrevented || chats.view !== "folders" || results.value || !acceptsChatDrag(ev)) {
    rootOver.value = false;
    return;
  }
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = hasType(ev, DND_FILE) ? "copy" : "move";
  rootOver.value = true;
}
function onRootDragLeave(ev: DragEvent): void {
  if (leftElement(ev)) rootOver.value = false;
}
function onRootDrop(ev: DragEvent): void {
  if (!rootOver.value) return;
  void dropInto(ev, null);
}

async function renameFolder(f: FolderNode): Promise<void> {
  const name = await promptText("Rename folder", f.name);
  if (name) await chats.renameFolder(f.id, name);
}

async function deleteFolder(f: FolderNode): Promise<void> {
  const ok = await confirmAction(
    "Delete folder",
    `Delete “${f.name}”? Its chats and subfolders move to the parent folder; no chat is deleted.`,
  );
  if (ok) await chats.deleteFolder(f.id);
}

// ── tags view ────────────────────────────────────────────────────────────
const selectedChatKey = computed(() =>
  tabs.active?.kind === "chat"
    ? `c:${tabs.active.ref}`
    : tabs.active?.kind === "brainmap"
      ? `b:${tabs.active.ref}`
      : null,
);

interface TagTreeNode extends TreeItem {
  label: string;
  path: string;
  count: number;
  children: TagTreeNode[];
}
const tagNodes = computed<TagTreeNode[]>(() => {
  const map = (n: TagNode): TagTreeNode => ({
    key: n.path,
    label: n.name,
    path: n.path,
    count: n.count,
    children: n.children.map(map),
  });
  return chats.allTags.map(map);
});
const selectedTag = ref<string>("");
function selectTag(node: TagTreeNode): void {
  selectedTag.value = selectedTag.value === node.path ? "" : node.path;
}

// Files carrying the selected tag (frontmatter or stored), via search.
const tagFiles = ref<FileHit[]>([]);
watch([selectedTag, () => chats.allTags], async ([tag]) => {
  tagFiles.value = [];
  if (!tag) return;
  try {
    const res = await api().search(`#${tag}`, 100);
    if (selectedTag.value === tag) tagFiles.value = res.files ?? [];
  } catch (e) {
    notifyError(e, "Could not load tagged files");
  }
});
function onTagDragOver(ev: DragEvent): void {
  if (!hasType(ev, DND_CHAT)) return;
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "link";
}
async function onTagDrop(ev: DragEvent, node: TagTreeNode): Promise<void> {
  const chatId = ev.dataTransfer?.getData(DND_CHAT);
  if (!chatId) return;
  ev.preventDefault();
  const chat = chats.byId.get(chatId);
  if (!chat || chat.tags.includes(node.path)) return;
  await chats.patchChat(chatId, { tags: [...chat.tags, node.path] });
}

const tagExpanded = ref<string[]>(loadJson<string[]>("chat.tagExpanded", []));
watch(tagExpanded, (v) => saveJson("chat.tagExpanded", v));

function tagMatches(tags: string[], prefix: string): boolean {
  return tags.some((t) => t === prefix || t.startsWith(prefix + "/"));
}
const tagBoards = computed(() =>
  selectedTag.value && showBoards.value
    ? boards.userBoards.filter((b) => tagMatches(b.tags, selectedTag.value))
    : [],
);
const tagChats = computed(() =>
  !showChats.value
    ? []
    : selectedTag.value
      ? topChats.value.filter((c) => tagMatches(c.tags, selectedTag.value))
      : topChats.value.filter((c) => !c.tags.length),
);

async function renameTag(path: string): Promise<void> {
  const to = await promptText("Rename tag", path, {
    message: "Renames this tag and every tag under it, on chats, clips and annotations.",
  });
  if (to && to !== path) {
    await chats.renameTag(path, to);
    if (selectedTag.value === path || selectedTag.value.startsWith(path + "/"))
      selectedTag.value = to + selectedTag.value.slice(path.length);
  }
}

// ── archived + clips ─────────────────────────────────────────────────────
const archivedOpen = ref(false);
watch(archivedOpen, (open) => {
  if (open) chats.loadArchived().catch((e) => notifyError(e, "Could not load archived chats"));
});

function openClipRow(clip: Clip, pin = false): void {
  openClip(clip.id, { pin });
}

function clipTarget(c: Clip): Target {
  return {
    kind: "clip",
    ref: c.id,
    label: c.title || "Clip",
    text: c.content_md,
    local: [
      ...(c.vault_key
        ? [{ label: "Open saved note", icon: "description", run: () => openFile(c.vault_key!, { pin: true }) }]
        : []),
      ...(c.chat_id ? [{ label: "Open source chat", icon: "forum", run: () => openChat(c.chat_id!) }] : []),
      { label: "Delete clip…", icon: "delete", danger: true, run: () => deleteClip(c) },
    ],
  };
}

async function deleteClip(c: Clip): Promise<void> {
  const ok = await confirmAction("Delete clip", `Delete “${c.title || "Clip"}”? A note saved to the scratchpad stays.`);
  if (!ok) return;
  try {
    await api().deleteClip(c.id);
    closeRef("clip", c.id);
    await chats.refreshClips();
  } catch (e) {
    notifyError(e, "Could not delete clip");
  }
}
</script>

<template>
  <div class="column no-wrap full-height chat-sidebar sidebar-root">
    <div class="q-pa-sm border-b">
      <q-input
        ref="searchInput"
        v-model="query"
        dense
        outlined
        clearable
        placeholder="Search everything"
        debounce="0"
        class="search-box"
      >
        <template #prepend><q-icon name="search" /></template>
        <template #append>
          <q-spinner v-if="searching" size="16px" />
          <span v-else-if="!query" class="kbd">Ctrl K</span>
        </template>
      </q-input>
      <div v-if="query" class="text-caption text-muted q-mt-xs q-px-xs">
        Chats, messages, files (incl. PDFs, docs, images), clips. Filter with <code>#tag</code>.
      </div>
      <div v-else class="row no-wrap items-center q-gutter-x-xs q-mt-xs">
        <q-btn-dropdown
          split
          class="col new-btn"
          unelevated
          dense
          color="primary"
          icon="add"
          label="New chat"
          no-caps
          auto-close
          dropdown-icon="expand_more"
          @click="newChat()"
        >
          <q-list dense style="min-width: 180px">
            <q-item v-for="t in SIDEBAR_TYPES" :key="t.kind" clickable @click="createKind(t.kind)">
              <q-item-section avatar><q-icon :name="t.icon" size="18px" /></q-item-section>
              <q-item-section>New {{ t.label.toLowerCase() }}</q-item-section>
            </q-item>
            <q-separator />
            <q-item clickable @click="newFolder()">
              <q-item-section avatar><q-icon :name="ICONS.newFolder" size="18px" /></q-item-section>
              <q-item-section>New folder…</q-item-section>
            </q-item>
          </q-list>
        </q-btn-dropdown>
        <PinnedChip v-if="!pinsDocked" v-model:docked="pinsDocked" />
      </div>
    </div>

    <!-- Docked pins: the chip's flyout kept open, above the scrolling tree. -->
    <div v-if="pinsDocked && !query" class="border-b pinned-dock">
      <div class="row items-center no-wrap q-px-sm">
        <div class="section-label col q-px-none pinned-dock-head" @click="pinsOpen = !pinsOpen">
          <q-icon :name="pinsOpen ? 'expand_more' : 'chevron_right'" size="14px" />
          <q-icon name="push_pin" size="13px" />Pinned
        </div>
        <q-btn flat dense round size="sm" icon="vertical_align_bottom" aria-label="Undock pinned" @click="pinsDocked = false">
          <q-tooltip>Back to the chip</q-tooltip>
        </q-btn>
      </div>
      <PinnedList v-if="pinsOpen" class="q-px-xs q-pb-xs pawn-scroll pinned-dock-list" />
    </div>

    <div
      class="col pawn-scroll relative-position"
      :class="{ 'root-over': rootOver }"
      @dragover="onRootDragOver"
      @dragleave="onRootDragLeave"
      @drop="onRootDrop"
    >
      <!-- Search results replace the views while a query is typed. -->
      <div v-if="results" class="q-pa-xs search-results">
        <div v-if="results.tags?.length" class="q-px-sm q-py-xs">
          <span v-for="t in results.tags" :key="t" class="tag-chip">#{{ t }}</span>
        </div>
        <div v-if="!resultCount" class="text-caption text-muted q-pa-md text-center">Nothing matches.</div>

        <template v-if="results.chats.length">
          <div class="section-label">Chats</div>
          <ChatRow v-for="c in results.chats" :key="c.id" :chat="c" dense />
        </template>

        <template v-if="results.files?.length">
          <div class="section-label">Files</div>
          <div
            v-for="f in results.files"
            :key="f.key"
            class="hit"
            :class="{ active: tabs.active?.kind === 'file' && tabs.active.ref === f.key }"
            @click="openHit(f)"
            @dblclick="openHit(f, true)"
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
          <div v-for="s in results.sessions" :key="s.session_id" class="hit" @click="openSession(s.session_id)">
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
          <div v-for="m in results.messages" :key="m.id" class="hit" @click="openChat(m.chat_id)">
            <q-icon :name="m.role === 'user' ? 'person' : 'smart_toy'" class="text-muted hit-icon" />
            <div class="col" style="min-width: 0">
              <div class="row no-wrap items-center">
                <span class="col ellipsis-1">{{ m.chat_title || "Untitled chat" }}</span>
                <span v-if="m.created_at" class="age">{{ relativeTime(m.created_at) }}</span>
              </div>
              <div class="text-caption snippet">{{ m.snippet }}</div>
            </div>
          </div>
        </template>

        <template v-if="results.clips.length">
          <div class="section-label">Clips</div>
          <div v-for="c in results.clips" :key="c.id" v-target="clipTarget(c)" class="hit" @click="openClipRow(c)">
            <q-icon name="content_cut" class="text-muted hit-icon" />
            <span class="col ellipsis-1">{{ c.title || "Clip" }}</span>
            <span v-if="c.created_at" class="age">{{ relativeTime(c.created_at) }}</span>
          </div>
        </template>

        <template v-if="results.annotations.length">
          <div class="section-label">Annotations</div>
          <div v-for="a in results.annotations" :key="a.id" class="hit" @click="openAnnotation(a)">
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

      <template v-else>
        <div class="row items-center no-wrap q-px-sm q-py-xs">
          <SegmentedControl
            :model-value="chats.view"
            :options="views"
            size="sm"
            stretch
            aria-label="Chat view"
            class="col"
            @update:model-value="chats.setView"
          />
          <q-btn
            flat
            dense
            round
            size="sm"
            icon="filter_list"
            class="q-ml-xs"
            :color="typeFilter.length ? 'primary' : undefined"
            aria-label="Filter by type"
          >
            <q-badge v-if="typeFilter.length" floating rounded color="primary" class="filter-dot" />
            <q-tooltip>Show: {{ typeFilter.length ? typeFilter.join(", ") + "s" : "everything" }}</q-tooltip>
            <q-menu>
              <q-list dense style="min-width: 160px">
                <q-item v-for="t in SIDEBAR_TYPES" :key="t.kind" clickable @click="toggleType(t.kind)">
                  <q-item-section avatar>
                    <q-icon :name="typeFilter.includes(t.kind) || !typeFilter.length ? 'check_box' : 'check_box_outline_blank'" size="18px" />
                  </q-item-section>
                  <q-item-section avatar><q-icon :name="t.icon" size="16px" /></q-item-section>
                  <q-item-section>{{ t.label }}s</q-item-section>
                </q-item>
                <template v-if="typeFilter.length">
                  <q-separator />
                  <q-item v-close-popup clickable @click="typeFilter = []">
                    <q-item-section>Show everything</q-item-section>
                  </q-item>
                </template>
              </q-list>
            </q-menu>
          </q-btn>
          <q-btn flat dense round size="sm" :icon="ICONS.sort" aria-label="Sort">
            <q-tooltip>Sort: {{ sortLabel }} ({{ chats.sort.order }})</q-tooltip>
            <q-menu auto-close>
              <q-list dense style="min-width: 160px">
                <q-item
                  v-for="o in sortOptions"
                  :key="o.value"
                  clickable
                  :active="chats.sort.sort === o.value"
                  @click="chats.setSort({ sort: o.value })"
                >
                  <q-item-section>{{ o.label }}</q-item-section>
                </q-item>
                <q-separator />
                <q-item clickable :active="chats.sort.order === 'asc'" @click="chats.setSort({ order: 'asc' })">
                  <q-item-section avatar><q-icon name="arrow_upward" size="16px" /></q-item-section>
                  <q-item-section>Ascending</q-item-section>
                </q-item>
                <q-item clickable :active="chats.sort.order === 'desc'" @click="chats.setSort({ order: 'desc' })">
                  <q-item-section avatar><q-icon name="arrow_downward" size="16px" /></q-item-section>
                  <q-item-section>Descending</q-item-section>
                </q-item>
              </q-list>
            </q-menu>
          </q-btn>
        </div>

        <SelectionBar
          v-if="chats.view === 'folders'"
          :count="picked.length"
          @delete="deletePicked()"
          @clear="picked = []"
        />

        <!-- Folders -->
        <TreeList
          v-if="chats.view === 'folders'"
          v-model:expanded="expanded"
          :nodes="folderNodes"
          v-model:picked="picked"
          :selected="selectedChatKey"
          :pickable="pickable"
          empty-label="No folders yet"
          @delete="deletePicked"
          @row-dragover="onRowDragOver"
          @row-drop="onRowDrop"
        >
          <template #default="{ node, open: isOpen }">
            <ChatRow v-if="node.kind === 'chat' && node.chat" :chat="node.chat" compact />
            <BoardRow v-else-if="node.kind === 'board' && node.board" :board="node.board" compact />
            <div
              v-else
              class="row items-center no-wrap full-width folder-header"
              :class="{ 'pawn-stripe': folderStripe(node.folder?.id) }"
              :style="folderStripe(node.folder?.id)"
              :draggable="node.kind === 'folder'"
              @dragstart="node.folder && onFolderDragStart($event, node.folder)"
            >
              <q-icon
                :name="node.kind === 'unfiled' ? ICONS.inbox : folderIcon(node.folder?.id, isOpen)"
                class="row-icon"
                :class="{ 'folder-icon': node.kind !== 'unfiled' }"
                :style="folderIconStyle(node.folder?.id)"
              />
              <span class="col ellipsis-1">{{ node.label }}</span>
              <span class="count">{{ node.count || "" }}</span>

              <q-menu context-menu touch-position auto-close>
                <q-list dense style="min-width: 170px">
                  <q-item
                    v-for="t in SIDEBAR_TYPES"
                    :key="t.kind"
                    clickable
                    @click="createKind(t.kind, node.folder?.id ?? null)"
                  >
                    <q-item-section>New {{ t.label.toLowerCase() }} here</q-item-section>
                  </q-item>
                  <template v-if="node.folder">
                    <q-item clickable @click="newFolder(node.folder.id)">
                      <q-item-section>New subfolder…</q-item-section>
                    </q-item>
                    <q-item clickable @click="renameFolder(node.folder)">
                      <q-item-section>Rename…</q-item-section>
                    </q-item>
                    <q-item
                      clickable
                      @click="styles.openEditor({ kind: 'folder', ref: node.folder.id, title: node.folder.name, defaultIcon: ICONS.folder })"
                    >
                      <q-item-section>Appearance…</q-item-section>
                    </q-item>
                    <q-item v-if="node.folder.parent_id" clickable @click="chats.moveFolder(node.folder.id, null)">
                      <q-item-section>Move to top level</q-item-section>
                    </q-item>
                    <q-separator />
                    <q-item clickable class="text-negative" @click="deleteFolder(node.folder)">
                      <q-item-section>Delete…</q-item-section>
                    </q-item>
                  </template>
                </q-list>
              </q-menu>
            </div>
          </template>
        </TreeList>

        <!-- Tags: chats and vault files share one tag space -->
        <template v-else-if="chats.view === 'tags'">
          <TreeList
            v-model:expanded="tagExpanded"
            :nodes="tagNodes"
            :selected="selectedTag || null"
            empty-label="No tags yet. Right-click a chat or file → Edit tags."
            @select="selectTag"
            @row-dragover="onTagDragOver"
            @row-drop="onTagDrop"
          >
            <template #default="{ node }">
              <div class="row items-center no-wrap full-width">
                <q-icon :name="ICONS.tag" class="row-icon" />
                <span class="col ellipsis-1">{{ node.label }}</span>
                <span
                  v-if="styles.tagColor(node.path)"
                  class="tag-swatch"
                  :class="{ inherited: styles.tagColor(node.path)?.inherited }"
                  :style="{ '--tag-color': swatchVar(styles.tagColor(node.path)?.key) ?? undefined }"
                />
                <span class="count">{{ node.count }}</span>
                <q-menu context-menu touch-position auto-close>
                  <q-list dense style="min-width: 170px">
                    <q-item clickable @click="newChat({ tags: [node.path] })">
                      <q-item-section>New chat with #{{ node.path }}</q-item-section>
                    </q-item>
                    <q-item clickable @click="searchTag(node.path)">
                      <q-item-section>Search #{{ node.path }}</q-item-section>
                    </q-item>
                    <q-item clickable @click="renameTag(node.path)">
                      <q-item-section>Rename tag…</q-item-section>
                    </q-item>
                    <q-item clickable @click="styles.openEditor({ kind: 'tag', tag: node.path })">
                      <q-item-section>Colour…</q-item-section>
                    </q-item>
                  </q-list>
                </q-menu>
              </div>
            </template>
          </TreeList>
          <div class="q-pa-xs border-t q-mt-xs">
            <div class="section-label">{{ selectedTag ? `#${selectedTag}` : "Untagged chats" }}</div>
            <ChatRow v-for="c in tagChats" :key="c.id" :chat="c" dense />
            <div v-if="!tagChats.length" class="text-caption text-muted q-px-sm q-py-xs">No chats.</div>
            <template v-if="selectedTag && tagBoards.length">
              <div class="section-label">Boards</div>
              <BoardRow v-for="b in tagBoards" :key="b.name" :board="b" dense />
            </template>
            <template v-if="selectedTag">
              <div class="section-label">Files</div>
              <div
                v-for="f in tagFiles"
                :key="f.key"
                class="hit"
                @click="openHit(f)"
                @dblclick="openHit(f, true)"
              >
                <q-icon :name="fileHitIcon(f.kind)" class="text-muted hit-icon" />
                <span class="col ellipsis-1">{{ f.title }}</span>
                <span v-if="f.modified" class="age">{{ relativeTime(f.modified) }}</span>
              </div>
              <div v-if="!tagFiles.length" class="text-caption text-muted q-px-sm q-py-xs">No files.</div>
            </template>
          </div>
        </template>

        <!-- All -->
        <div v-else class="q-pa-xs">
          <template v-for="it in allItems" :key="it.kind === 'chat' ? `c:${it.chat.id}` : `b:${it.board.name}`">
            <ChatRow v-if="it.kind === 'chat'" :chat="it.chat" dense />
            <BoardRow v-else :board="it.board" dense />
          </template>
          <div v-if="!allItems.length" class="text-caption text-muted q-pa-sm">Nothing here yet.</div>
        </div>

        <q-separator class="q-mt-sm" />
        <q-expansion-item v-model="archivedOpen" dense :icon="ICONS.archive" label="Archived" header-class="drawer-section">
          <div class="q-pa-xs">
            <ChatRow v-for="c in chats.archived" :key="c.id" :chat="c" dense />
            <div v-if="chats.archivedLoaded && !chats.archived.length" class="text-caption text-muted q-pa-sm">
              Nothing archived.
            </div>
          </div>
        </q-expansion-item>
        <q-expansion-item
          dense
          :icon="ICONS.clip"
          :label="`Saved clips${chats.clips.length ? ` (${chats.clips.length})` : ''}`"
          header-class="drawer-section"
        >
          <div class="q-pa-xs">
            <div
              v-for="c in chats.clips"
              :key="c.id"
              v-target="clipTarget(c)"
              class="hit"
              @click="openClipRow(c)"
              @dblclick="openClipRow(c, true)"
            >
              <q-icon :name="c.vault_key ? 'description' : 'content_cut'" class="text-muted hit-icon" />
              <div class="col" style="min-width: 0">
                <div class="row no-wrap items-center">
                  <span class="col ellipsis-1">{{ c.title || "Clip" }}</span>
                  <span v-if="c.created_at" class="age">{{ relativeTime(c.created_at) }}</span>
                </div>
                <div v-if="c.tags.length">
                  <span v-for="t in c.tags" :key="t" class="tag-chip">#{{ t }}</span>
                </div>
              </div>
            </div>
            <div v-if="!chats.clips.length" class="text-caption text-muted q-pa-sm">No clips yet.</div>
          </div>
        </q-expansion-item>
        <div class="root-drop-pad" />
      </template>
      <div v-if="rootOver" class="drop-overlay root-drop-hint">
        <q-icon :name="ICONS.inbox" size="18px" />Drop to move to the top level
      </div>
    </div>

    <NewBoardDialog
      :model-value="!!newBoard"
      :folder-id="newBoard?.folderId ?? null"
      :tags="newBoard?.tags ?? []"
      @update:model-value="(v: boolean) => !v && (newBoard = null)"
    />
  </div>
</template>

<style scoped>
.folder-header {
  min-height: 28px;
}
/* Tag view: a filled dot for a tag's own colour, a ring when inherited. */
.tag-swatch {
  flex: none;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-left: 6px;
  background: var(--tag-color);
}
.tag-swatch.inherited {
  background: transparent;
  box-shadow: inset 0 0 0 1.5px var(--tag-color);
  opacity: 0.8;
}
.count {
  flex: none;
  font-size: 0.72rem;
  color: var(--pawn-muted);
  margin-left: 6px;
}
.hit-icon.ann-hit-swatch {
  width: 12px;
  height: 12px;
  margin: 3px 3px 0;
}
.ann-hit-quote {
  font-style: italic;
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
.hit-icon {
  margin-top: 1px;
  flex: none;
  width: 18px;
  font-size: var(--pawn-row-icon);
}
.snippet {
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
  overflow-wrap: anywhere;
}
.kbd {
  font-size: 0.68rem;
  color: var(--pawn-muted);
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  padding: 0 4px;
}
.new-btn :deep(.q-btn-dropdown__arrow-container) {
  padding: 0 6px;
}
.filter-dot {
  min-height: 6px;
  min-width: 6px;
  padding: 0;
  top: 2px;
  right: 2px;
}
.pinned-dock-head {
  cursor: pointer;
  user-select: none;
}
.pinned-dock-list {
  max-height: 30vh;
}
.root-drop-pad {
  min-height: 48px;
}
.root-drop-hint {
  position: sticky;
  inset: auto;
  bottom: 6px;
  margin: 0 6px;
  height: 44px;
}
:deep(.drawer-section) {
  color: var(--pawn-muted);
  min-height: 34px;
  font-size: 0.8rem;
}
:deep(.drawer-section .q-item__section--avatar) {
  min-width: 28px;
  padding-right: 6px;
}
:deep(.drawer-section .q-icon) {
  font-size: 18px;
}
</style>
