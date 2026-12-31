// Opening and describing search hits, shared by the header search
// (components/SearchResults.vue) and the chat sidebar's tag view.
import { api, type Annotation, type Clip, type FileHit } from "@/api";
import { closeRef, openChat, openClip, openFile } from "@/router";
import { isTextAnchor } from "./anchoring";
import { isBook, openBook } from "./books";
import { confirmAction } from "./dialogs";
import { notifyError } from "./errors";
import { ICONS } from "./icons";
import { openPreview } from "./linkPreview";
import type { Target } from "./targets";
import { useAnnotationsStore } from "@/stores/annotations";
import { useChatsStore } from "@/stores/chats";
import { useFilesStore } from "@/stores/files";

const FILE_ICONS: Record<string, string> = {
  markdown: ICONS.markdown,
  pdf: ICONS.pdf,
  docx: ICONS.doc,
  image: ICONS.image,
  audio: "audiotrack",
};

export function fileHitIcon(kind: string): string {
  return FILE_ICONS[kind] ?? "insert_drive_file";
}

export function dirOf(key: string): string {
  const i = key.lastIndexOf("/");
  return i > 0 ? key.slice(0, i) : "";
}

export function openFileHit(hit: FileHit, pin = false): void {
  useFilesStore().markSeen(hit.key);
  openFile(hit.key, { pin });
}

/** Open what an annotation is on and scroll to its highlight. */
export function openAnnotation(a: Annotation): void {
  const annotations = useAnnotationsStore();
  if (a.target_kind === "file") openFile(a.target_ref);
  else if (a.target_kind === "clip") openClip(a.target_ref);
  else if (a.target_kind === "web") {
    // A note dropped from the browser companion: open the page in the reader,
    // which paints its notes; the focus request below scrolls to this one.
    if (isBook(a.target_ref)) return void openBook(a.target_ref, { part: isTextAnchor(a.anchor) ? (a.anchor.part ?? null) : null, mark: a.id });
    openPreview(a.target_ref);
  } else if (a.target_kind === "message" && a.context?.chat_id) {
    openChat(a.context.chat_id);
    useChatsStore().requestFocus(a.context.chat_id, a.target_ref);
  } else if (a.side_chat_id) {
    openChat(a.side_chat_id);
    return;
  } else {
    notifyError(new Error("Its target is gone"), "Cannot open annotation");
    return;
  }
  annotations.requestFocus(a.id);
}

export function annotationWhere(a: Annotation): string {
  const label = a.context?.label || a.target_ref.split("/").pop() || a.target_ref;
  const kind = a.target_kind === "message" ? "chat" : a.target_kind;
  return `${kind} · ${label}`;
}

export async function deleteClip(c: Clip): Promise<void> {
  const ok = await confirmAction("Delete clip", `Delete “${c.title || "Clip"}”? A note saved to the scratchpad stays.`);
  if (!ok) return;
  try {
    await api().deleteClip(c.id);
    closeRef("clip", c.id);
    await useChatsStore().refreshClips();
  } catch (e) {
    notifyError(e, "Could not delete clip");
  }
}

export function clipTarget(c: Clip): Target {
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
