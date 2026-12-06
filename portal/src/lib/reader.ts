// Reader preferences (docs/LIBRARY.md#reader): text size and serif/sans for the
// reader slate, and which view a link opens in. Per browser, best effort.
import { ref, watch } from "vue";
import { loadJson, saveJson } from "./storage";

export type ReaderMode = "reader" | "page";

export interface ReaderPrefs {
  size: number;
  serif: boolean;
}

export const READER_SIZES = [14, 15, 16, 17, 18, 20, 22];
const DEFAULT_PREFS: ReaderPrefs = { size: 17, serif: true };

function sane(raw: unknown): ReaderPrefs {
  const p = (raw && typeof raw === "object" ? raw : {}) as Partial<ReaderPrefs>;
  const size = typeof p.size === "number" && READER_SIZES.includes(p.size) ? p.size : DEFAULT_PREFS.size;
  return { size, serif: typeof p.serif === "boolean" ? p.serif : DEFAULT_PREFS.serif };
}

export const readerPrefs = ref<ReaderPrefs>(sane(loadJson("reader.prefs", null)));
watch(readerPrefs, (p) => saveJson("reader.prefs", p), { deep: true });

/** Step the reader text size up (+1) or down (-1) through READER_SIZES. */
export function stepSize(prefs: ReaderPrefs, dir: 1 | -1): ReaderPrefs {
  const i = READER_SIZES.indexOf(prefs.size);
  const next = READER_SIZES[Math.min(READER_SIZES.length - 1, Math.max(0, (i < 0 ? 3 : i) + dir))];
  return { ...prefs, size: next };
}

/** The view a page opens in: always the reader, unless the read failed and
 * the page can be framed (then the original page is the better fallback). */
export function initialMode(readFailed: boolean, framable: boolean | undefined): ReaderMode {
  return readFailed && framable ? "page" : "reader";
}
