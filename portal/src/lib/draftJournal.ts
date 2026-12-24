// Local journal of unsent note text. Every edit lands here before the network
// is involved; an entry goes away only once the server confirmed that revision.
import { localDb } from "./localDb";

export interface JournalEntry {
  /** Browser tab that wrote it: tabs never overwrite each other's entries. */
  owner: string;
  key: string;
  /** Plain notes: frontmatter + body. Encrypted notes: the envelope. */
  content: string;
  /** Body the server last confirmed (plain notes), to tell what changed there. */
  baseBody: string;
  baseFront: string;
  etag: string;
  encrypted: boolean;
  /** A version the user replaced with the server's: offered back, never sent. */
  discarded?: boolean;
  at: number;
}

export interface Journal {
  put(entry: JournalEntry): Promise<void>;
  /** Synchronous last resort while the page is going away. */
  putSync(entry: JournalEntry): void;
  remove(entry: Pick<JournalEntry, "owner" | "key" | "discarded">): Promise<void>;
  all(): Promise<JournalEntry[]>;
}

export function entryId(e: Pick<JournalEntry, "owner" | "key" | "discarded">): string {
  return `${e.discarded ? "old" : "new"}|${e.owner}|${e.key}`;
}

const SYNC_PREFIX = "pawn.portal.draft.";

/** Newest entry per id; IndexedDB and localStorage may both hold one. */
export function mergeEntries(lists: JournalEntry[][]): JournalEntry[] {
  const byId = new Map<string, JournalEntry>();
  for (const e of lists.flat()) {
    const have = byId.get(entryId(e));
    if (!have || e.at > have.at) byId.set(entryId(e), e);
  }
  return [...byId.values()].sort((a, b) => b.at - a.at);
}

function syncEntries(): JournalEntry[] {
  const out: JournalEntry[] = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const name = localStorage.key(i);
      if (!name?.startsWith(SYNC_PREFIX)) continue;
      try {
        out.push(JSON.parse(localStorage.getItem(name) ?? "") as JournalEntry);
      } catch {
        /* not ours or truncated */
      }
    }
  } catch {
    /* storage blocked */
  }
  return out;
}

export const browserJournal: Journal = {
  put: (e) => localDb.put("drafts", entryId(e), e),
  putSync(e) {
    try {
      localStorage.setItem(SYNC_PREFIX + entryId(e), JSON.stringify(e));
    } catch {
      /* full or blocked: IndexedDB has the previous keystroke */
    }
  },
  async remove(e) {
    try {
      localStorage.removeItem(SYNC_PREFIX + entryId(e));
    } catch {
      /* storage blocked */
    }
    await localDb.delete("drafts", entryId(e));
  },
  async all() {
    const stored = await localDb.all<JournalEntry>("drafts").catch(() => []);
    return mergeEntries([stored, syncEntries()]);
  },
};
