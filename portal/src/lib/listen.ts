// Grouping for the Library's listening view: albums, artists and collections
// are derived from the tracks, with nothing stored (docs/LIBRARY.md#listening-view).
import type { LibraryItem } from "@/api/types";

export type ListenGroupKind = "albums" | "artists" | "collections";

export interface ListenGroup {
  id: string;
  name: string;
  sub: string;
  tracks: LibraryItem[];
  seconds: number;
  cover_url: string;
}

const NONE: Record<ListenGroupKind, string> = {
  albums: "Loose tracks",
  artists: "Unknown artist",
  collections: "Not in a collection",
};

function trackOrder(a: LibraryItem, b: LibraryItem): number {
  return (a.track ?? 1e9) - (b.track ?? 1e9) || a.title.localeCompare(b.title);
}

export function groupTracks(items: LibraryItem[], by: ListenGroupKind): ListenGroup[] {
  const map = new Map<string, ListenGroup>();
  for (const item of items) {
    const artist = item.artist || item.author || "";
    const name = (by === "albums" ? item.album : by === "artists" ? artist : item.collection) || "";
    // Two artists can each have an album called the same.
    const id = by === "albums" && name ? `${name.toLowerCase()}|${artist.toLowerCase()}` : name.toLowerCase();
    let group = map.get(id);
    if (!group) {
      group = { id, name: name || NONE[by], sub: by === "albums" && name ? artist : "", tracks: [], seconds: 0, cover_url: "" };
      map.set(id, group);
    }
    group.tracks.push(item);
    group.seconds += item.audio_seconds ?? 0;
    if (!group.cover_url && item.cover_url) group.cover_url = item.cover_url;
  }
  const groups = [...map.values()];
  for (const g of groups) {
    if (by === "collections") g.tracks.sort((a, b) => a.position - b.position);
    else if (by === "albums") g.tracks.sort(trackOrder);
    else g.tracks.sort((a, b) => (a.album ?? "").localeCompare(b.album ?? "") || trackOrder(a, b));
  }
  // Named groups first, alphabetically; the leftovers last.
  return groups.sort((a, b) => Number(!a.id) - Number(!b.id) || a.name.localeCompare(b.name));
}
