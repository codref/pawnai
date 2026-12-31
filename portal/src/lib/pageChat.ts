// Ask Pawn about a web page (docs/LIBRARY.md#ask): one side chat per page,
// keyed by its URL (origin kind `web`). The server grounds the first turn in
// the saved library note, or in the reader's article when it is not saved.
import type { Chat } from "@/api";
import { openChat } from "@/router";
import { useChatsStore } from "@/stores/chats";
import { isBook } from "@/lib/bookRef";

export interface PageRef {
  url: string;
  title?: string;
  libraryId?: string;
  /** A book's chapter (docs/LIBRARY.md#books). */
  part?: number;
  /** Selected text from the reader: becomes the side chat's quote. */
  quote?: string;
}

/** The existing side chat for this page, if any. */
export function findPageChat(chats: Chat[], url: string): Chat | null {
  // A book has a chat per mark too; those are not the chat about the book.
  const whole = (c: Chat): boolean => !isBook(url) || (!c.origin?.annotation_id && !c.origin?.quote);
  return chats.find((c) => c.origin?.kind === "web" && c.origin.ref === url && !c.archived && whole(c)) ?? null;
}

/** The chat for this page (created on first ask); null when creation failed. */
export async function pageChat(page: PageRef): Promise<Chat | null> {
  const chats = useChatsStore();
  if (!page.quote) {
    const existing = findPageChat(chats.chats, page.url);
    if (existing) return existing;
  }
  return chats.createChat({
    title: page.quote ? `“${page.quote.slice(0, 50)}”` : page.title ? `Ask: ${page.title}` : "Ask about a page",
    origin: {
      kind: "web",
      ref: page.url,
      // A quote in a book is looked for in its text, so a title is not one.
      quote: page.quote || (isBook(page.url) ? "" : page.title) || "",
      library_id: page.libraryId,
      ...(isBook(page.url) && { title: page.title, part: page.part }),
    },
  });
}

/** Open (or start) the side chat for this page in a tab. */
export async function askAboutPage(page: PageRef): Promise<void> {
  const chat = await pageChat(page);
  if (chat) openChat(chat.id, { pin: true });
}
