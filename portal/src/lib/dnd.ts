import { ref } from "vue";

// Drag-and-drop payload types shared by the sidebars and the chat composer.
export const DND_CHAT = "application/x-pawn-chat";
export const DND_FOLDER = "application/x-pawn-folder";
export const DND_FILE = "application/x-pawn-file";
/** A vault folder's path. */
export const DND_VAULT_FOLDER = "application/x-pawn-vault-folder";
/** A user board (its name) dragged in the sidebar, to file it in a folder. */
export const DND_BOARD = "application/x-pawn-board";
/** JSON array of tree row keys: set when a multi-selection is dragged. */
export const DND_MULTI = "application/x-pawn-multi";

/** Tree row keys of a dragged multi-selection (empty for a single-item drag). */
export function draggedKeys(ev: DragEvent): string[] {
  try {
    const raw = ev.dataTransfer?.getData(DND_MULTI);
    const keys = raw ? JSON.parse(raw) : [];
    return Array.isArray(keys) ? keys.filter((k): k is string => typeof k === "string") : [];
  } catch {
    return [];
  }
}

export function hasType(ev: DragEvent, type: string): boolean {
  return Boolean(ev.dataTransfer && Array.from(ev.dataTransfer.types).includes(type));
}

export const DND_TAB = "application/x-pawn-tab";

/** Brainmap node ids (JSON `{ids, from?}`): an Inbox item dragged onto a board. */
export const DND_NODES = "application/x-pawn-nodes";

export function draggedNodes(ev: DragEvent): { ids: string[]; from?: string } | null {
  try {
    const raw = ev.dataTransfer?.getData(DND_NODES);
    const v = raw ? JSON.parse(raw) : null;
    if (!v || !Array.isArray(v.ids)) return null;
    const ids = v.ids.filter((i: unknown): i is string => typeof i === "string");
    return ids.length ? { ids, from: typeof v.from === "string" ? v.from : undefined } : null;
  } catch {
    return null;
  }
}

/** True when the drag carries files from the OS (desktop, file manager). */
export function hasOsFiles(ev: DragEvent): boolean {
  return hasType(ev, "Files");
}

/** dragleave fires when entering a child; true only when the pointer really left. */
export function leftElement(ev: DragEvent): boolean {
  const to = ev.relatedTarget as Node | null;
  const el = ev.currentTarget as HTMLElement | null;
  return !to || !el || !el.contains(to);
}

/** Last path segment ("a/b/c.md" → "c.md"). */
export function baseName(path: string): string {
  const clean = path.replace(/\/+$/, "");
  return clean.slice(clean.lastIndexOf("/") + 1);
}

/** Where a vault file lands when dropped on `folder`; null when it is already there. */
export function moveDestination(src: string, folder: string): string | null {
  const name = baseName(src);
  const dir = folder.replace(/\/+$/, "");
  const dst = dir ? `${dir}/${name}` : name;
  return dst === src ? null : dst;
}

/** Small styled drag ghost, so dragging a row shows its label instead of the whole row. */
export function setDragLabel(ev: DragEvent, label: string): void {
  if (!ev.dataTransfer || typeof document === "undefined") return;
  const ghost = document.createElement("div");
  ghost.className = "pawn-drag-ghost";
  ghost.textContent = label.length > 48 ? label.slice(0, 47) + "…" : label;
  document.body.appendChild(ghost);
  ev.dataTransfer.setDragImage(ghost, 12, 12);
  setTimeout(() => ghost.remove(), 0);
}

/** The tab being dragged (HTML5 DnD hides the payload until drop). */
export const draggingTab = ref<string | null>(null);

/** Inbox board: JSON array of item ids dragged between columns. */
export const DND_INBOX_ITEMS = "application/x-pawn-inbox-items";

export function draggedItemIds(ev: DragEvent): string[] {
  try {
    const raw = ev.dataTransfer?.getData(DND_INBOX_ITEMS);
    const ids = raw ? JSON.parse(raw) : [];
    return Array.isArray(ids) ? ids.filter((i): i is string => typeof i === "string") : [];
  } catch {
    return [];
  }
}
