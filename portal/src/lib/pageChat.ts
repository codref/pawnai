// Ask Pawn about a web page (docs/LIBRARY.md#ask): one side chat per page,
// keyed by its URL (origin kind `web`). The server grounds the first turn in
// the saved library note, or in the reader's article when it is not saved.
import type { Chat } from "@/api";
import { openChat } from "@/router";
import { useChatsStore } from "@/stores/chats";

export interface PageRef {
  url: string;
  title?: string;
  libraryId?: string;
  /** Selected text from the reader: becomes the side chat's quote. */
  quote?: string;
}

/** The existing side chat for this page, if any. */
export function findPageChat(chats: Chat[], url: string): Chat | null {
  return chats.find((c) => c.origin?.kind === "web" && c.origin.ref === url && !c.archived) ?? null;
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
      quote: page.quote || page.title || "",
      library_id: page.libraryId,
    },
  });
}

/** Open (or start) the side chat for this page in a tab. */
export async function askAboutPage(page: PageRef): Promise<void> {
  const chat = await pageChat(page);
  if (chat) openChat(chat.id, { pin: true });
}
