<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { api } from "@/api";
import { useFilesStore } from "@/stores/files";
import { useTabsStore } from "@/stores/tabs";
import { closeRef, openFile, retargetFile } from "@/router";
import { confirmAction, promptFolder, promptTags, promptText, promptZipUpload } from "@/lib/dialogs";
import { droppedItems, pickedItems, type UploadItem } from "@/lib/osFiles";
import { DND_FILE, DND_VAULT_FOLDER, draggedKeys, hasOsFiles, hasType, leftElement, moveDestination, setDragLabel } from "@/lib/dnd";
import { fileIcon, ICONS } from "@/lib/icons";
import type { SegmentOption } from "@/lib/segment";
import { notifyError } from "@/lib/errors";
import { loadJson, loadString, saveJson, saveString } from "@/lib/storage";
import { fullTime, relativeTime } from "@/lib/time";
import type { TreeItem } from "@/lib/tree";
import SegmentedControl from "./SegmentedControl.vue";
import SelectionBar from "./SelectionBar.vue";
import TreeList from "./TreeList.vue";
import { vTarget, type Target } from "@/lib/targets";
import { headerAccent, headerBackground, swatchVar } from "@/lib/palette";
import { useStylesStore } from "@/stores/styles";
import TagDots from "./style/TagDots.vue";
import { filePeek } from "@/lib/peekData";
import { vPeek } from "@/lib/peek";
import {
  VAULT_PLACES,
  hideVault,
  pinVault,
  setVaultPlace,
  unpinVault,
  vaultMode,
  vaultPlace,
  type VaultPlace,
} from "@/lib/sidebarLayout";

const files = useFilesStore();
const styles = useStylesStore();

/** File rows: custom icon / tint and header stripe (docs/PORTAL.md#appearance). */
function fileStyle(path: string) {
  return styles.entry("file", path);
}
function fileIconStyle(path: string): Record<string, string> | undefined {
  const color = swatchVar(fileStyle(path)?.icon_tint);
  return color ? { color } : undefined;
}
function peekFile(node: { path: string; label: string; modified?: string | null; size?: number | null; tags?: string[] }) {
  return filePeek(node, {
    unseen: files.isUnseen(node.path),
    icon: fileStyle(node.path)?.icon || fileIcon(node.path),
    iconStyle: fileIconStyle(node.path) ?? null,
  });
}
function fileStripe(path: string): Record<string, string> | undefined {
  const h = fileStyle(path)?.header;
  const bg = headerBackground(h, "180deg");
  return bg ? { "--pawn-stripe": bg, "--pawn-stripe-accent": headerAccent(h) ?? "transparent" } : undefined;
}
const tabs = useTabsStore();

// ── where the vault sits (lib/sidebarLayout.ts) ──────────────────────────
const pinned = computed(() => vaultMode.value === "docked");
const inTab = computed(() => vaultPlace.value === "left-tab");
function togglePin(): void {
  if (pinned.value) unpinVault();
  else pinVault();
}
function placeIcon(p: VaultPlace): string {
  return p === "right" ? ICONS.rightPanel : p === "left-column" ? ICONS.leftPanel : "tab";
}

type FilesView = "tree" | "recent";
const view = ref<FilesView>((loadString("files.view") as FilesView) || "tree");
watch(view, (v) => saveString("files.view", v));

const unseenCount = computed(() => files.unseen.length);
const viewOptions = computed<SegmentOption<FilesView>[]>(() => [
  { value: "tree", label: "Vault", icon: ICONS.tree, tooltip: "Browse the vault" },
  {
    value: "recent",
    label: "Recent",
    icon: ICONS.recent,
    count: unseenCount.value,
    tooltip: "Files Pawn and you changed lately",
  },
]);

/** Folder that Upload / New note target: the last folder clicked, "" = the scratchpad, "/" = the vault root. */
const targetFolder = ref(loadString("files.target", ""));
watch(targetFolder, (v) => saveString("files.target", v));
const folderForWrites = computed(() => (targetFolder.value === "/" ? "" : targetFolder.value || files.scratchDir));
const targetIsScratch = computed(() => folderForWrites.value === files.scratchDir);
const targetLabel = computed(() => (targetIsScratch.value ? "Scratchpad" : baseName(folderForWrites.value) || "Vault root"));

/** Recently used target folders, newest first (this browser). */
const recentTargets = ref<string[]>(loadJson<string[]>("files.recentTargets", []));
function setTarget(path: string): void {
  targetFolder.value = path === files.scratchDir ? "" : path;
  if (!path || path === "/" || path === files.scratchDir) return;
  recentTargets.value = [path, ...recentTargets.value.filter((p) => p !== path)].slice(0, 5);
  saveJson("files.recentTargets", recentTargets.value);
}

interface FileNode extends TreeItem {
  label: string;
  path: string;
  kind: "folder" | "file";
  scratch?: boolean;
  modified?: string | null;
  size?: number | null;
  tags?: string[];
  children?: FileNode[];
}

/** Branch prefix keeps keys unique: the scratchpad also appears under Pawn/. */
function nodesFor(branch: string, prefix: string): FileNode[] | undefined {
  const listing = files.listings[prefix];
  if (!listing) return undefined;
  return [
    ...listing.folders.map((f) => folderNode(branch, f.path, f.name, false, f.modified)),
    ...listing.files.map(
      (f): FileNode => ({
        key: `${branch}|${f.path}`,
        label: f.name,
        path: f.path,
        kind: "file",
        modified: f.modified,
        size: f.size,
        tags: f.tags ?? [],
      }),
    ),
  ];
}

function folderNode(
  branch: string,
  path: string,
  label: string,
  scratch = false,
  modified: string | null = null,
): FileNode {
  const children = nodesFor(branch, path);
  return {
    key: `${branch}|${path}/`,
    label,
    path,
    kind: "folder",
    scratch,
    modified,
    lazy: children === undefined,
    expandable: true,
    children: children ?? [],
  };
}

const treeNodes = computed<FileNode[]>(() => {
  const root = nodesFor("V", "") ?? [];
  return [folderNode("S", files.scratchDir, "Scratchpad", true), ...root];
});

const expanded = ref<string[]>(loadJson<string[]>("files.expanded", []));
watch(expanded, (v) => saveJson("files.expanded", v));

// Keys of expanded folders load on start (the tree only lazy-loads on click).
for (const key of expanded.value) {
  const [, path] = key.split("|");
  if (path?.endsWith("/")) void files.load(path.slice(0, -1));
}

function onLazyLoad(node: FileNode): void {
  void files.load(node.path);
}

const activeKey = computed(() => (tabs.active?.kind === "file" ? tabs.active.ref : ""));
const selected = computed(() => {
  const key = activeKey.value;
  if (!key) return null;
  return key.startsWith(files.scratchDir + "/") ? `S|${key}` : `V|${key}`;
});
const markedKey = computed(() =>
  targetIsScratch.value ? `S|${files.scratchDir}/` : folderForWrites.value ? `V|${folderForWrites.value}/` : null,
);

function onSelect(node: FileNode): void {
  if (node.kind === "folder") setTarget(node.path);
  else open(node.path);
}

function open(path: string, pin = false): void {
  files.markSeen(path);
  openFile(path, { pin });
}


async function editTags(path: string): Promise<void> {
  try {
    const current = await api().getFileTags(path);
    const next = await promptTags(current.tags);
    if (next === null) return;
    await api().setFileTags(path, next);
    await files.refreshFor([path]);
  } catch (e) {
    notifyError(e, "Could not save tags");
  }
}

function onDragStart(ev: DragEvent, path: string): void {
  ev.dataTransfer?.setData(DND_FILE, path);
  ev.dataTransfer?.setData("text/plain", path);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "copyMove";
  setDragLabel(ev, baseName(path));
}

/** Folders the user may rename, move or delete. */
function isMovable(node: FileNode): boolean {
  return node.kind === "folder" && !node.scratch && node.path !== files.agentRoot;
}

function onFolderDragStart(ev: DragEvent, node: FileNode): void {
  ev.dataTransfer?.setData(DND_VAULT_FOLDER, node.path);
  if (ev.dataTransfer) ev.dataTransfer.effectAllowed = "move";
  setDragLabel(ev, `${baseName(node.path)}/`);
}

// ── drop: vault files and folders move into a folder, OS files upload ────
function onRowDragOver(ev: DragEvent, node: FileNode): void {
  if (node.kind !== "folder") return;
  if (hasType(ev, DND_FILE) || hasType(ev, DND_VAULT_FOLDER)) {
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
  } else if (hasOsFiles(ev)) {
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
  }
}

function onRowDrop(ev: DragEvent, node: FileNode): void {
  if (node.kind !== "folder") return;
  ev.preventDefault();
  ev.stopPropagation();
  osOver.value = false;
  const multi = draggedKeys(ev);
  const path = ev.dataTransfer?.getData(DND_FILE);
  const folder = ev.dataTransfer?.getData(DND_VAULT_FOLDER);
  if (folder) void dropFolder(folder, node.path);
  else if (multi.length) void moveAllInto(pathsOf(multi), node.path);
  else if (path) void moveInto(path, node.path);
  else if (hasOsFiles(ev)) void droppedItems(ev.dataTransfer).then((items) => uploadFiles(items, node.path));
}

// ── multi-select (Ctrl/Shift-click): files only ─────────────────────────
const picked = ref<string[]>([]);
const pickable = (node: FileNode): boolean => node.kind === "file";
watch(view, () => (picked.value = []));

/** Vault paths for tree keys ("V|a/b.md"), without folders or duplicates. */
function pathsOf(keys: string[]): string[] {
  const out = keys
    .map((k) => k.slice(k.indexOf("|") + 1))
    .filter((p) => p && !p.endsWith("/"));
  return [...new Set(out)];
}

async function moveAllInto(paths: string[], folder: string): Promise<void> {
  for (const p of paths) await moveInto(p, folder);
  picked.value = [];
}

async function movePicked(): Promise<void> {
  const paths = pathsOf(picked.value);
  const folder = await promptFolder("Move files", {
    value: folderForWrites.value,
    message: paths.length === 1 ? paths[0] : `${paths.length} files`,
  });
  if (folder !== null) await moveAllInto(paths, folder);
}

async function deletePicked(keys: string[] = picked.value): Promise<void> {
  const paths = pathsOf(keys);
  if (!paths.length) return;
  const what = paths.length === 1 ? paths[0] : `${paths.length} files`;
  if (!(await confirmAction("Delete files", `Delete ${what}? This can't be undone.`))) return;
  for (const p of paths) {
    if (await files.remove(p)) closeRef("file", p);
  }
  picked.value = [];
}

async function moveInto(src: string, folder: string): Promise<void> {
  const dst = moveDestination(src, folder);
  if (!dst) return;
  const exists = await files.exists(dst);
  if (exists && !(await confirmAction("Replace file", `${dst} already exists. Replace it?`))) return;
  const key = await files.move(src, dst, exists);
  if (key) retargetFile(src, key);
}

// OS files dragged anywhere over the sidebar upload into the target folder,
// unless they land on a folder row.
const osOver = ref(false);
function onPaneDragOver(ev: DragEvent): void {
  if (!hasOsFiles(ev)) return;
  // A folder row took it: that row shows the highlight instead.
  if (ev.defaultPrevented) {
    osOver.value = false;
    return;
  }
  ev.preventDefault();
  if (ev.dataTransfer) ev.dataTransfer.dropEffect = "copy";
  osOver.value = true;
}
function onPaneDragLeave(ev: DragEvent): void {
  if (leftElement(ev)) osOver.value = false;
}
function onPaneDrop(ev: DragEvent): void {
  osOver.value = false;
  if (!hasOsFiles(ev) || ev.defaultPrevented) return;
  ev.preventDefault();
  const folder = folderForWrites.value;
  void droppedItems(ev.dataTransfer).then((items) => uploadFiles(items, folder));
}

// ── actions ─────────────────────────────────────────────────────────────
const uploader = ref<HTMLInputElement | null>(null);
const folderUploader = ref<HTMLInputElement | null>(null);
const uploadFolder = ref("");
const uploading = ref(false);
const progress = ref("");

function pickUpload(folder = folderForWrites.value, whole = false): void {
  uploadFolder.value = folder;
  (whole ? folderUploader : uploader).value?.click();
}

async function onUploadPicked(ev: Event): Promise<void> {
  const input = ev.target as HTMLInputElement;
  const picked = pickedItems(input);
  input.value = "";
  await uploadFiles(picked, uploadFolder.value);
}

const isZip = (name: string): boolean => /\.zip$/i.test(name);

/** Open *folder* and its parents in the tree. */
function reveal(folder: string | null): void {
  if (!folder) return;
  const parts = folder.split("/");
  const paths = parts.map((_, i) => parts.slice(0, i + 1).join("/"));
  const scratch = folder.startsWith(files.scratchDir + "/");
  const shown = scratch ? paths.filter((p) => `${p}/`.startsWith(files.scratchDir + "/")) : paths;
  for (const p of shown) if (!files.listings[p]) void files.load(p);
  expanded.value = [...new Set([...expanded.value, ...shown.map((p) => `${scratch ? "S" : "V"}|${p}/`)])];
}

async function uploadFiles(items: UploadItem[], folder: string): Promise<void> {
  if (!items.length) return;
  const plain: UploadItem[] = [];
  const zips: File[] = [];
  for (const item of items) {
    const mode = !item.path && isZip(item.file.name) ? await promptZipUpload(item.file.name, folder) : "keep";
    if (mode === "keep") plain.push(item);
    else if (mode === "extract") zips.push(item.file);
  }
  uploading.value = true;
  try {
    for (const zip of zips) {
      progress.value = `Extracting ${zip.name}`;
      reveal(await files.uploadUnzip(zip, folder));
    }
    if (!plain.length) return;
    const show = (done: number, total: number) => (progress.value = `Uploading ${done} / ${total}`);
    show(0, plain.length);
    const keys = await files.upload(plain, folder, show);
    if (keys.length) reveal(folder);
    if (keys.length === 1) open(keys[0]);
  } finally {
    uploading.value = false;
    progress.value = "";
  }
}

// ── folders ─────────────────────────────────────────────────────────────
async function newFolder(parent = folderForWrites.value): Promise<void> {
  const name = await promptText("New folder", "", { message: `In ${parent || "the vault root"}`, label: "Name" });
  const clean = name?.replace(/^\/+|\/+$/g, "");
  if (!clean) return;
  const folder = await files.createFolder(parent ? `${parent}/${clean}` : clean);
  if (!folder) return;
  reveal(folder);
  setTarget(folder);
}

/** Paths kept by this sidebar and by open tabs follow a moved folder. */
async function relocate(src: string, dst: string): Promise<void> {
  const moved = await files.moveFolder(src, dst);
  if (!moved) return;
  for (const f of moved.files) if (tabs.tabs.some((t) => t.kind === "file" && t.ref === f.src)) retargetFile(f.src, f.key);
  const follow = (p: string) => (`${p}/`.startsWith(`${src}/`) ? moved.path + p.slice(src.length) : p);
  targetFolder.value = follow(targetFolder.value);
  recentTargets.value = recentTargets.value.map(follow);
  saveJson("files.recentTargets", recentTargets.value);
  const wasOpen = expanded.value
    .filter((k) => `${k.slice(2)}`.startsWith(`${src}/`))
    .map((k) => k.slice(2).replace(/\/$/, ""));
  expanded.value = expanded.value.filter((k) => !k.slice(2).startsWith(`${src}/`));
  reveal(moved.path);
  for (const p of wasOpen) reveal(follow(p));
}

async function renameFolder(path: string): Promise<void> {
  const name = await promptText("Rename folder", baseName(path), { label: "Name" });
  const clean = name?.replace(/\/+/g, "").trim();
  if (!clean || clean === baseName(path)) return;
  const dir = dirName(path);
  await relocate(path, dir ? `${dir}/${clean}` : clean);
}

async function moveFolderTo(path: string): Promise<void> {
  const into = await promptFolder("Move folder", { value: dirName(path), message: path, exclude: path });
  const dst = into === null ? null : moveDestination(path, into);
  if (dst) await relocate(path, dst);
}

async function dropFolder(src: string, into: string): Promise<void> {
  const dst = moveDestination(src, into);
  if (!dst || `${into}/`.startsWith(`${src}/`)) return;
  if (await confirmAction("Move folder", `Move ${src}/ into ${into}/?`, "Move")) await relocate(src, dst);
}

async function deleteFolder(path: string): Promise<void> {
  let count: number;
  try {
    count = (await api().listAllFiles(`${path}/`)).length;
  } catch (e) {
    notifyError(e, "Could not check the folder");
    return;
  }
  const what = count ? `${path}/ and the ${count} file${count === 1 ? "" : "s"} in it` : `the empty folder ${path}/`;
  const own = dirName(path) === files.agentRoot ? " Pawn may use this folder and create it again." : "";
  if (!(await confirmAction("Delete folder", `Delete ${what}? This can't be undone.${own}`))) return;
  const gone = await files.removeFolder(path);
  if (!gone) return;
  for (const key of gone) closeRef("file", key);
  if (`${targetFolder.value}/`.startsWith(`${path}/`)) targetFolder.value = "";
  recentTargets.value = recentTargets.value.filter((p) => !`${p}/`.startsWith(`${path}/`));
  saveJson("files.recentTargets", recentTargets.value);
  expanded.value = expanded.value.filter((k) => !k.slice(2).startsWith(`${path}/`));
}

async function newNote(folder = folderForWrites.value): Promise<void> {
  const name = await promptText("New note", "", { message: `In ${folder || "the vault root"}`, label: "Name" });
  if (!name) return;
  const file = /\.[a-z0-9]+$/i.test(name) ? name : `${name}.md`;
  const key = `${folder}/${file}`.replace(/\/+/g, "/").replace(/^\//, "");
  const title = file.replace(/\.md$/i, "");
  if (await files.createNote(key, `# ${title}\n\n`)) openFile(key, { pin: true, edit: true });
}

function fileTarget(path: string): Target {
  return {
    kind: "file",
    ref: path,
    label: path.split("/").pop() ?? path,
    local: [
      { label: "Edit tags…", icon: "sell", run: () => editTags(path) },
      {
        label: "Appearance…",
        icon: "palette",
        run: () =>
          styles.openEditor({
            kind: "file",
            ref: path,
            title: path.split("/").pop() ?? path,
            defaultIcon: fileIcon(path),
          }),
      },
      ...(isZip(path)
        ? [{ label: "Extract to folder…", icon: "folder_zip", run: async () => reveal(await files.unzip(path)) }]
        : []),
      { label: "Rename…", icon: "edit", run: () => renameFile(path) },
      { label: "Move to…", icon: "drive_file_move", run: () => moveFile(path) },
      { label: "Delete…", icon: "delete", danger: true, run: () => deleteFile(path) },
    ],
  };
}

async function renameFile(path: string): Promise<void> {
  const name = await promptText("Rename", baseName(path), { label: "Name" });
  const clean = name?.replace(/\/+/g, "").trim();
  if (!clean || clean === baseName(path)) return;
  const dir = dirName(path);
  const key = await files.move(path, dir ? `${dir}/${clean}` : clean);
  if (key) retargetFile(path, key);
}

async function moveFile(path: string): Promise<void> {
  const into = await promptFolder("Move file", { value: dirName(path), message: path });
  if (into !== null) await moveInto(path, into);
}

async function deleteFile(path: string): Promise<void> {
  if (!(await confirmAction("Delete file", `Delete ${path}? This can't be undone.`))) return;
  if (await files.remove(path)) closeRef("file", path);
}

function copyPath(path: string): void {
  void navigator.clipboard?.writeText(path).catch(() => {});
}

function refresh(): void {
  for (const prefix of Object.keys(files.listings)) void files.load(prefix);
}

const recentVisible = computed(() => files.recent.slice(0, 60));
function baseName(path: string): string {
  return path.split("/").pop() ?? path;
}
function dirName(path: string): string {
  const i = path.lastIndexOf("/");
  return i > 0 ? path.slice(0, i) : "";
}
</script>

<template>
  <div
    class="column no-wrap full-height sidebar-root relative-position"
    @dragover="onPaneDragOver"
    @dragleave="onPaneDragLeave"
    @drop="onPaneDrop"
  >
    <div class="q-pa-sm border-b files-head">
      <div class="row items-center no-wrap q-gutter-x-xs">
        <SegmentedControl v-model="view" :options="viewOptions" size="sm" stretch aria-label="Files view" class="col" />
        <q-btn flat dense round size="sm" :icon="ICONS.noteAdd" aria-label="New note" @click="newNote()">
          <q-tooltip>New note in {{ targetLabel }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" icon="create_new_folder" aria-label="New folder" @click="newFolder()">
          <q-tooltip>New folder in {{ targetLabel }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" :icon="ICONS.upload" aria-label="Upload" :loading="uploading">
          <q-tooltip>Upload to {{ targetLabel }} (or drop files and folders here)</q-tooltip>
          <q-menu auto-close>
            <q-list dense style="min-width: 170px">
              <q-item clickable @click="pickUpload()"><q-item-section>Upload files…</q-item-section></q-item>
              <q-item clickable @click="pickUpload(folderForWrites, true)">
                <q-item-section>Upload a folder…</q-item-section>
              </q-item>
            </q-list>
          </q-menu>
        </q-btn>
        <q-btn flat dense round size="sm" :icon="ICONS.refresh" aria-label="Refresh" @click="refresh">
          <q-tooltip>Refresh</q-tooltip>
        </q-btn>
        <q-btn
          v-if="!inTab"
          flat
          dense
          round
          size="sm"
          icon="push_pin"
          :class="pinned ? 'text-primary' : 'unpinned-pin'"
          :aria-label="pinned ? 'Unpin the vault' : 'Pin the vault'"
          @click="togglePin"
        >
          <q-tooltip>{{ pinned ? "Unpin: slide it over the page from a handle" : "Pin: keep it docked" }}</q-tooltip>
        </q-btn>
        <q-btn flat dense round size="sm" :icon="ICONS.more" aria-label="Vault layout">
          <q-tooltip>Layout</q-tooltip>
          <q-menu auto-close anchor="bottom right" self="top right">
            <q-list dense style="min-width: 200px">
              <q-item-label header class="q-py-xs">Dock the vault</q-item-label>
              <q-item
                v-for="p in VAULT_PLACES"
                :key="p.value"
                clickable
                :active="vaultPlace === p.value"
                @click="setVaultPlace(p.value)"
              >
                <q-item-section avatar class="menu-icon"><q-icon :name="placeIcon(p.value)" /></q-item-section>
                <q-item-section>{{ p.label }}</q-item-section>
              </q-item>
              <template v-if="!inTab">
                <q-separator />
                <q-item clickable @click="togglePin">
                  <q-item-section avatar class="menu-icon"><q-icon name="push_pin" /></q-item-section>
                  <q-item-section>{{ pinned ? "Unpin (overlay)" : "Pin (docked)" }}</q-item-section>
                </q-item>
                <q-item clickable @click="hideVault">
                  <q-item-section avatar class="menu-icon"><q-icon name="visibility_off" /></q-item-section>
                  <q-item-section>Hide</q-item-section>
                  <q-item-section side class="text-caption text-muted">g f</q-item-section>
                </q-item>
              </template>
            </q-list>
          </q-menu>
        </q-btn>
      </div>
      <div class="row items-center no-wrap q-mt-xs target-row">
        <span class="target-caption">Save to</span>
        <button type="button" class="target-chip" :title="folderForWrites || 'Vault root'">
          <q-icon
            :name="targetIsScratch ? ICONS.scratch : folderForWrites ? ICONS.folder : 'home'"
            class="target-icon"
          />
          <span class="ellipsis-1">{{ targetLabel }}</span>
          <q-icon name="expand_more" size="14px" class="text-muted" />
          <q-menu auto-close anchor="bottom left" self="top left">
            <q-list dense style="min-width: 220px">
              <q-item-label header class="q-py-xs">New notes and uploads go here</q-item-label>
              <q-item clickable :active="targetIsScratch" @click="setTarget(files.scratchDir)">
                <q-item-section avatar class="menu-icon"><q-icon :name="ICONS.scratch" /></q-item-section>
                <q-item-section>Scratchpad</q-item-section>
              </q-item>
              <q-item clickable :active="targetFolder === '/'" @click="setTarget('/')">
                <q-item-section avatar class="menu-icon"><q-icon name="home" /></q-item-section>
                <q-item-section>Vault root</q-item-section>
              </q-item>
              <q-item
                v-for="p in recentTargets"
                :key="p"
                clickable
                :active="p === folderForWrites"
                @click="setTarget(p)"
              >
                <q-item-section avatar class="menu-icon"><q-icon :name="ICONS.folder" /></q-item-section>
                <q-item-section>
                  <q-item-label class="ellipsis-1">{{ baseName(p) }}</q-item-label>
                  <q-item-label caption class="ellipsis-1">{{ p }}</q-item-label>
                </q-item-section>
              </q-item>
              <q-separator />
              <q-item-label caption class="q-px-md q-py-sm">Click a folder in the tree to target it.</q-item-label>
            </q-list>
          </q-menu>
        </button>
        <span v-if="progress" class="text-caption text-muted ellipsis-1" role="status">{{ progress }}</span>
      </div>
      <input ref="uploader" type="file" multiple hidden @change="onUploadPicked" />
      <input ref="folderUploader" type="file" webkitdirectory hidden @change="onUploadPicked" />
    </div>

    <div class="col pawn-scroll">
      <SelectionBar v-if="view === 'tree'" :count="picked.length" movable @move="movePicked" @delete="deletePicked()" @clear="picked = []" />
      <TreeList
        v-if="view === 'tree'"
        v-model:expanded="expanded"
        :nodes="treeNodes"
        v-model:picked="picked"
        :selected="selected"
        :marked="markedKey"
        :pickable="pickable"
        @delete="deletePicked"
        @select="onSelect"
        @lazy-load="onLazyLoad"
        @row-dragover="onRowDragOver"
        @row-drop="onRowDrop"
      >
        <template #default="{ node, open: isOpen }">
          <div
            v-target="node.kind === 'file' ? fileTarget(node.path) : null"
            v-peek="node.kind === 'file' ? () => peekFile(node) : null"
            class="row items-center no-wrap full-width"
            :class="{ 'pawn-stripe': node.kind === 'file' && fileStripe(node.path) }"
            :style="node.kind === 'file' ? fileStripe(node.path) : undefined"
            :draggable="node.kind === 'file' || isMovable(node)"
            @dragstart="node.kind === 'file' ? onDragStart($event, node.path) : onFolderDragStart($event, node)"
            @dblclick="node.kind === 'file' && open(node.path, true)"
          >
            <q-icon
              :name="
                node.scratch
                  ? ICONS.scratch
                  : node.kind === 'folder'
                    ? isOpen
                      ? ICONS.folderOpen
                      : ICONS.folder
                    : fileStyle(node.path)?.icon || fileIcon(node.path)
              "
              class="row-icon"
              :class="node.scratch ? 'scratch-icon' : node.kind === 'folder' ? 'folder-icon' : ''"
              :style="node.kind === 'file' ? fileIconStyle(node.path) : undefined"
            />
            <span class="col ellipsis-1" :class="{ 'text-weight-medium': node.scratch }">{{ node.label }}</span>
            <TagDots v-if="styles.dotsFor(node.tags).colors.length" :tags="node.tags" />
            <q-icon v-else-if="node.tags?.length" :name="ICONS.tag" size="12px" class="text-muted q-ml-xs row-tag">
              <q-tooltip>{{ node.tags.map((t: string) => "#" + t).join(" ") }}</q-tooltip>
            </q-icon>
            <span
              v-if="node.kind === 'file' ? files.isUnseen(node.path) : files.folderUnseen(node.path)"
              class="unseen-dot q-ml-xs"
            />
            <span v-if="node.modified" class="age">
              {{ relativeTime(node.modified) }}
              <q-tooltip :delay="600">{{ fullTime(node.modified) }}</q-tooltip>
            </span>

            <q-menu v-if="node.kind !== 'file'" context-menu touch-position auto-close>
              <q-list dense style="min-width: 170px">
                <q-item clickable @click="setTarget(node.path)"><q-item-section>Save new files here</q-item-section></q-item>
                <q-item clickable @click="newNote(node.path)"><q-item-section>New note here…</q-item-section></q-item>
                <q-item clickable @click="newFolder(node.path)"><q-item-section>New folder here…</q-item-section></q-item>
                <q-item clickable @click="pickUpload(node.path)"><q-item-section>Upload files here…</q-item-section></q-item>
                <q-item clickable @click="pickUpload(node.path, true)"><q-item-section>Upload a folder here…</q-item-section></q-item>
                <template v-if="isMovable(node)">
                  <q-separator />
                  <q-item clickable @click="renameFolder(node.path)"><q-item-section>Rename…</q-item-section></q-item>
                  <q-item clickable @click="moveFolderTo(node.path)"><q-item-section>Move to…</q-item-section></q-item>
                  <q-item clickable class="text-negative" @click="deleteFolder(node.path)"><q-item-section>Delete…</q-item-section></q-item>
                </template>
                <q-separator />
                <q-item clickable @click="files.load(node.path)"><q-item-section>Refresh</q-item-section></q-item>
                <q-item clickable @click="copyPath(node.path)"><q-item-section>Copy path</q-item-section></q-item>
              </q-list>
            </q-menu>
          </div>
        </template>
      </TreeList>

      <q-list v-else dense class="q-pa-xs">
        <q-item v-if="unseenCount" dense clickable class="text-caption text-primary" @click="files.markAllSeen()">
          <q-item-section>Mark all as seen</q-item-section>
        </q-item>
        <q-item
          v-for="r in recentVisible"
          :key="r.path"
          :clickable="!r.deleted"
          dense
          v-target="r.deleted ? null : fileTarget(r.path)"
          :draggable="!r.deleted"
          @dragstart="onDragStart($event, r.path)"
          @click="!r.deleted && open(r.path)"
          @dblclick="!r.deleted && open(r.path, true)"
        >
          <q-item-section avatar style="min-width: 18px">
            <span v-if="files.isUnseen(r.path)" class="unseen-dot" />
          </q-item-section>
          <q-item-section>
            <q-item-label class="ellipsis-1" :class="{ 'text-strike text-muted': r.deleted }">
              {{ baseName(r.path) }}
            </q-item-label>
            <q-item-label caption class="ellipsis-1">{{ dirName(r.path) }}</q-item-label>
          </q-item-section>
          <q-item-section side class="text-caption text-muted">
            <div>
              {{ relativeTime(new Date(r.at).toISOString()) }}
              <q-tooltip :delay="600">{{ fullTime(new Date(r.at).toISOString()) }}</q-tooltip>
            </div>
            <div>{{ r.source }}</div>
          </q-item-section>
        </q-item>
        <q-item v-if="!recentVisible.length" dense class="text-caption text-muted">
          Files Pawn writes show up here.
        </q-item>
      </q-list>
    </div>
    <div v-if="osOver" class="drop-overlay">
      <q-icon :name="ICONS.upload" size="20px" />Drop to upload to {{ targetLabel }}
    </div>
  </div>
</template>

<style scoped>
.scratch-icon {
  color: var(--q-primary);
}
.target-row {
  gap: 6px;
  min-width: 0;
}
.target-caption {
  flex: none;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--pawn-muted);
}
.target-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  min-width: 0;
  max-width: 100%;
  height: 24px;
  padding: 0 6px 0 4px;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  background: transparent;
  color: inherit;
  font: inherit;
  font-size: 0.78rem;
  cursor: pointer;
}
.target-chip:hover {
  background: var(--pawn-hover);
}
.target-icon {
  font-size: 15px;
  color: var(--pawn-folder);
  flex: none;
}
.menu-icon {
  min-width: 28px;
}
.unpinned-pin :deep(.q-icon) {
  transform: rotate(45deg);
  opacity: 0.7;
}
</style>
