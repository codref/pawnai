// Shared verbs of the right-click layer. Each action says which targets it
// applies to; the context menu lists the target's own (local) verbs first,
// then every matching action here, grouped.
import { copyToClipboard, Notify } from "quasar";
import { api, type Annotation, type AnnotationKind, type Chat, type ChatOrigin, type ShareKind } from "@/api";
import { useSharesStore } from "@/stores/shares";
import { openShare } from "./share";
import { useAnnotationsStore } from "@/stores/annotations";
import { isSideChat, useChatsStore } from "@/stores/chats";
import { useComposerStore } from "@/stores/composer";
import { useTabsStore } from "@/stores/tabs";
import { linkFor, openChat, openClip, openDay, openSpeakers, openTarget, syncRoute, type OpenOptions } from "@/router";
import { confirmAction } from "./dialogs";
import { notifyError } from "./errors";
import { isEncryptedKey } from "./noteText";
import { sourceLink } from "./pdfLinks";
import type { ResolvedTarget } from "./targets";
import { toWorkspace } from "./workspace";

export interface ActionContext {
  /** Viewport coordinates of the right-click. */
  x: number;
  y: number;
}

export interface Action {
  id: string;
  label: (t: ResolvedTarget) => string;
  icon: string;
  group: "ask" | "open" | "save" | "copy";
  when: (t: ResolvedTarget) => boolean;
  run: (t: ResolvedTarget, ctx: ActionContext) => void | Promise<void>;
}

const OPENABLE = new Set(["chat", "file", "clip", "session", "day", "speaker", "event"]);
/** Targets whose selected text can carry an annotation. */
const ANNOTATABLE = new Set(["message", "file", "clip", "item", "session", "event"]);

function toast(message: string): void {
  Notify.create({ message, position: "bottom-right", timeout: 1800 });
}

function copy(text: string, what: string): void {
  copyToClipboard(text)
    .then(() => toast(`${what} copied`))
    .catch(() => notifyError(new Error("Clipboard unavailable"), "Copy failed"));
}

function excerpt(text: string, n = 60): string {
  const one = text.replace(/[*_`#>]+/g, "").replace(/\s+/g, " ").trim();
  return one.length > n ? one.slice(0, n - 1) + "…" : one;
}

/** The chat a "send to chat" action should feed: the focused chat first. */
export function targetChatId(exclude?: string): string | null {
  const tabs = useTabsStore();
  const chatTab = (id: string | null | undefined) => {
    const t = id ? tabs.find(id) : undefined;
    return t?.kind === "chat" && t.ref !== exclude ? t.ref : null;
  };
  const focused = chatTab(tabs.activeId);
  if (focused) return focused;
  for (const g of tabs.groups) {
    const c = chatTab(g.activeId);
    if (c) return c;
  }
  const any = tabs.tabs.find((t) => t.kind === "chat" && t.ref !== exclude);
  return any?.ref ?? null;
}

function placeTarget(t: ResolvedTarget, opts: OpenOptions): void {
  if (t.kind === "event") openDay({ eventId: t.ref }, opts);
  else if (t.kind === "speaker") openSpeakers(t.ref, opts);
  else if (t.kind === "day") openDay(t.ref ? { date: t.ref } : {}, opts);
  else if (t.kind === "message" && t.chatId) openChat(t.chatId, opts);
  else openTarget(t.kind as "chat" | "file" | "clip" | "session" | "sessions" | "day" | "speakers" | "assistants" | "drops" | "brainmap", t.ref, opts);
}

/** Spawn a side chat about *t* and open it as a float by the cursor.
 * A session with no selection reopens the latest side chat for that session. */
export async function askAbout(
  t: ResolvedTarget,
  ctx: ActionContext,
  extra: Partial<ChatOrigin> = {},
): Promise<Chat | null> {
  const chats = useChatsStore();
  if (t.kind === "session" && !t.quote) {
    try {
      const rows = await api().listChats({ origin_ref: t.ref });
      const existing = rows
        .filter((c) => isSideChat(c) && c.origin?.kind === "session")
        .sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""));
      if (existing[0]) {
        openChat(existing[0].id, { where: "float", at: toWorkspace(ctx.x + 12, ctx.y + 8) });
        return existing[0];
      }
    } catch {
      /* fall through and start a new side chat */
    }
  }
  const parent = t.kind === "message" ? t.chatId : t.kind === "chat" ? t.ref : null;
  const quote = t.quote ?? (t.kind === "message" ? excerpt(t.text ?? "", 400) : undefined);
  const chat = await chats.createChat({
    parent_chat_id: parent ?? null,
    origin: {
      kind: t.messageIds?.length ? "messages" : t.kind,
      ref: t.ref,
      quote: quote || t.label,
      anchor: t.anchor ?? (t.messageIds ? { message_ids: t.messageIds } : undefined),
      chat_id: t.chatId,
      t: t.t,
      ...extra,
    },
  });
  if (!chat) return null;
  openChat(chat.id, { where: "float", at: toWorkspace(ctx.x + 12, ctx.y + 8) });
  return chat;
}

/**
 * "Ask about these" on the Drops tab: a side chat grounded on the drops'
 * text, times and reminder state (server: `_drops_origin`). A thread id
 * stands for all of its drops.
 */
export async function askAboutDrops(
  ids: string[],
  label: string,
  at?: { x: number; y: number },
): Promise<Chat | null> {
  if (!ids.length) return null;
  const chats = useChatsStore();
  const chat = await chats.createChat({
    parent_chat_id: null,
    origin: { kind: "drops", ref: ids.join(","), quote: label },
  });
  if (!chat) return null;
  openChat(chat.id, at ? { where: "float", at: toWorkspace(at.x + 12, at.y + 8) } : { where: "split" });
  return chat;
}

/** The first message of a guided Task chat (sent automatically). */
export const TASK_PROMPT = "Help me turn this into a task.";

/**
 * The guided Task flow: a side chat on *item* (`origin.kind = "item_task"`)
 * whose every turn carries the item; it asks a few questions and commits the
 * task only when the user agrees. Reopens the existing one for that item.
 */
export async function startTask(item: { id: string; text: string }): Promise<Chat | null> {
  const chats = useChatsStore();
  try {
    const rows = await api().listChats({ origin_ref: item.id });
    const existing = rows
      .filter((c) => c.origin?.kind === "item_task")
      .sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""));
    if (existing[0]) {
      openChat(existing[0].id, { where: "split" });
      return existing[0];
    }
  } catch {
    /* start a new one */
  }
  const chat = await chats.createChat({
    title: `Task: ${excerpt(item.text, 60)}`,
    origin: { kind: "item_task", ref: item.id, quote: excerpt(item.text, 400) },
  });
  if (chat) openChat(chat.id, { where: "split" });
  return chat;
}

/** Highlight the selection of *t* and open its note editor. */
export async function annotate(t: ResolvedTarget): Promise<Annotation | null> {
  if (!t.anchor || !ANNOTATABLE.has(t.kind)) return null;
  const ann = await useAnnotationsStore().create({
    target_kind: t.kind as AnnotationKind,
    target_ref: t.ref,
    anchor: t.anchor,
  });
  if (!ann) return null;
  window.getSelection()?.removeAllRanges();
  useAnnotationsStore().requestEdit(ann.id);
  return ann;
}

/**
 * The side chat of an annotation: open it if it is linked, else spawn one
 * about the highlighted text and link it (side_chat_id + origin.annotation_id).
 */
export async function askAboutAnnotation(ann: Annotation, ctx: ActionContext, chatId?: string): Promise<void> {
  const chats = useChatsStore();
  const store = useAnnotationsStore();
  if (ann.side_chat_id) {
    try {
      const linked = chats.byId.get(ann.side_chat_id) ?? (await api().getChat(ann.side_chat_id));
      openChat(linked.id, { where: "float", at: toWorkspace(ctx.x + 12, ctx.y + 8) });
      return;
    } catch {
      /* the side chat is gone: ask again */
    }
  }
  const quote = ann.anchor?.exact?.trim() || ann.body_md.trim() || "this";
  const chat = await askAbout(
    {
      kind: ann.target_kind === "capture" ? "file" : (ann.target_kind as ResolvedTarget["kind"]),
      ref: ann.target_ref,
      label: excerpt(quote, 40),
      chatId,
      quote,
      anchor: ann.anchor ?? undefined,
    },
    ctx,
    { annotation_id: ann.id },
  );
  if (chat) await store.patch(ann.id, { side_chat_id: chat.id });
}

export async function deleteAnnotation(id: string): Promise<void> {
  const store = useAnnotationsStore();
  const a = store.byId[id];
  if (!a) return;
  const what = a.body_md.trim() ? "this note and its highlight" : "this highlight";
  if (await confirmAction("Delete annotation", `Delete ${what}? A linked side chat is kept.`)) await store.remove(id);
}

function annotationOf(t: ResolvedTarget): Annotation | undefined {
  return t.annotationId ? useAnnotationsStore().byId[t.annotationId] : undefined;
}

async function saveClip(t: ResolvedTarget): Promise<void> {
  const chats = useChatsStore();
  try {
    const ids = t.messageIds ?? (t.kind === "message" ? [t.ref] : []);
    const chatTitle = t.chatId ? chats.byId.get(t.chatId)?.title : "";
    const gist = excerpt(t.quote ?? t.text ?? "", 48);
    const clip = await api().createClip({
      title: [chatTitle, gist].filter(Boolean).join(" — ") || undefined,
      chat_id: t.chatId ?? null,
      message_ids: ids,
      // Several messages: clip them whole (formatted server-side). A
      // selection inside one message becomes a quote.
      content_md:
        t.quote && !t.messageIds
          ? t.quote.trim().split("\n").map((l) => `> ${l}`).join("\n") +
            (t.kind === "file" ? `\n\n${sourceLink(t.ref, t.page)}` : "")
          : undefined,
    });
    void chats.refreshClips();
    openClip(clip.id, { pin: true });
    toast("Clip saved");
  } catch (e) {
    notifyError(e, "Could not save clip");
  }
}

async function fork(t: ResolvedTarget): Promise<void> {
  if (!t.chatId) return;
  const chats = useChatsStore();
  try {
    const chat = await api().forkChat(t.chatId, t.ref);
    await chats.refreshChats();
    openChat(chat.id, { pin: true });
  } catch (e) {
    notifyError(e, "Could not fork");
  }
}

function addToChat(t: ResolvedTarget): void {
  const composer = useComposerStore();
  const exclude = t.kind === "message" ? undefined : t.kind === "chat" ? t.ref : undefined;
  const chatId = targetChatId(exclude);
  if (!chatId) {
    toast("Open a chat first");
    return;
  }
  if (t.quote) composer.addQuote(chatId, t.quote);
  else if (t.kind === "file") composer.addNote(chatId, t.ref);
  else if (t.text) composer.addQuote(chatId, t.text);
  useTabsStore().open("chat", chatId);
  syncRoute();
}

export const ACTIONS: Action[] = [
  {
    id: "annotate",
    label: () => "Annotate",
    icon: "border_color",
    group: "ask",
    when: (t) =>
      Boolean(t.anchor) &&
      !t.raw &&
      ANNOTATABLE.has(t.kind) &&
      !t.messageIds &&
      annotationOf(t)?.anchor?.exact !== t.anchor?.exact,
    run: (t) => void annotate(t),
  },
  {
    id: "annotation-edit",
    label: (t) => (annotationOf(t)?.body_md.trim() ? "Edit note" : "Add a note"),
    icon: "sticky_note_2",
    group: "ask",
    when: (t) => Boolean(annotationOf(t)),
    run: (t) => useAnnotationsStore().requestEdit(t.annotationId!),
  },
  {
    id: "annotation-ask",
    label: (t) => (annotationOf(t)?.side_chat_id ? "Open the note's side chat" : "Ask about this note"),
    icon: "forum",
    group: "ask",
    when: (t) => Boolean(annotationOf(t)),
    run: (t, ctx) => askAboutAnnotation(annotationOf(t)!, ctx, t.chatId),
  },
  {
    id: "annotation-delete",
    label: () => "Delete annotation",
    icon: "delete_outline",
    group: "save",
    when: (t) => Boolean(annotationOf(t)),
    run: (t) => deleteAnnotation(t.annotationId!),
  },
  {
    id: "ask",
    label: (t) => (t.quote ? `Ask about “${excerpt(t.quote, 28)}”` : "Ask about this"),
    icon: "question_answer",
    group: "ask",
    when: () => true,
    run: async (t, ctx) => {
      await askAbout(t, ctx);
    },
  },
  {
    id: "add-context",
    label: (t) => (t.kind === "file" && !t.quote ? "Add to chat context" : "Quote in chat"),
    icon: "playlist_add",
    group: "ask",
    when: (t) => t.kind === "file" || Boolean(t.quote) || (t.kind !== "chat" && Boolean(t.text)),
    run: addToChat,
  },
  {
    id: "open-tab",
    label: () => "Open in new tab",
    icon: "tab",
    group: "open",
    when: (t) => OPENABLE.has(t.kind),
    run: (t) => placeTarget(t, { pin: true }),
  },
  {
    id: "open-split",
    label: () => "Open to the side",
    icon: "vertical_split",
    group: "open",
    when: (t) => OPENABLE.has(t.kind),
    run: (t) => placeTarget(t, { where: "split" }),
  },
  {
    id: "open-float",
    label: () => "Open in floating window",
    icon: "picture_in_picture",
    group: "open",
    when: (t) => OPENABLE.has(t.kind),
    run: (t, ctx) => placeTarget(t, { where: "float", at: toWorkspace(ctx.x, ctx.y) }),
  },
  {
    id: "fork",
    label: () => "Fork from here",
    icon: "call_split",
    group: "save",
    when: (t) => t.kind === "message" && Boolean(t.chatId) && !t.messageIds,
    run: fork,
  },
  {
    id: "clip",
    label: (t) => (t.messageIds ? `Save ${t.messageIds.length} messages as clip` : t.quote ? "Save selection as clip" : "Save as clip"),
    icon: "content_cut",
    group: "save",
    when: (t) => (t.kind === "message" && Boolean(t.chatId)) || (t.kind === "file" && Boolean(t.quote)),
    run: saveClip,
  },
  {
    id: "clip-save",
    label: () => "Save clip to scratchpad",
    icon: "save_alt",
    group: "save",
    when: (t) => t.kind === "clip",
    run: async (t) => {
      try {
        const stat = await api().saveClip(t.ref);
        void useChatsStore().refreshClips();
        openTarget("file", stat.key, { pin: true });
      } catch (e) {
        notifyError(e, "Could not save clip");
      }
    },
  },
  {
    id: "copy-selection",
    label: () => "Copy selection",
    icon: "content_copy",
    group: "copy",
    when: (t) => Boolean(t.quote),
    run: (t) => copy(t.quote ?? "", "Selection"),
  },
  {
    id: "copy-text",
    label: () => "Copy text",
    icon: "content_copy",
    group: "copy",
    when: (t) => !t.quote && Boolean(t.text),
    run: (t) => copy(t.text ?? "", "Text"),
  },
  {
    id: "copy-link",
    label: () => "Copy link",
    icon: "link",
    group: "copy",
    when: (t) => OPENABLE.has(t.kind) || (t.kind === "message" && Boolean(t.chatId)),
    run: (t) => copy(t.kind === "message" ? linkFor("chat", t.chatId ?? "") : linkFor(t.kind, t.ref), "Link"),
  },
  {
    id: "share",
    label: () => "Share…",
    icon: "vpn_key",
    group: "copy",
    when: (t) => !t.quote && (t.kind === "chat" || t.kind === "file" || t.kind === "session") && useSharesStore().enabled,
    run: (t) => openShare(t.kind as ShareKind, t.ref, t.label),
  },
  {
    id: "copy-path",
    label: () => "Copy path",
    icon: "folder_copy",
    group: "copy",
    when: (t) => t.kind === "file",
    run: (t) => copy(t.ref, "Path"),
  },
];

export function actionsFor(t: ResolvedTarget): Action[] {
  // Everything but opening and copying the path would put a quote of the note
  // in the database or send it to a model.
  if (t.kind === "file" && isEncryptedKey(t.ref)) {
    return ACTIONS.filter((a) => (a.group === "open" || a.id === "copy-link" || a.id === "copy-path") && a.when(t));
  }
  return ACTIONS.filter((a) => a.when(t));
}
