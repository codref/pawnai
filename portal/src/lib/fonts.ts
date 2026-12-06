// Interface font, a browser-only preference like skin and mode (lib/theme.ts).
// Fonts are bundled from @fontsource (OFL-1.1, latin subset) and fetched only
// when picked or previewed, so a self-hosted portal never calls a font CDN.
import { ref } from "vue";
import { loadString, saveString } from "./storage";

export type FontId =
  | "default"
  | "system-mono"
  | "space-grotesk"
  | "chakra-petch"
  | "rajdhani"
  | "oxanium"
  | "jetbrains-mono"
  | "share-tech-mono"
  | "vt323";

export interface FontOption {
  id: FontId;
  label: string;
  hint: string;
  /** CSS font-family stack; null keeps Quasar's own. */
  stack: string | null;
  /** font-size-adjust for faces with a small x-height (keeps text legible). */
  adjust?: number;
  /** Loads the @font-face rules (Vite splits CSS + woff2 into their own chunks). */
  load?: () => Promise<unknown>;
}

const FALLBACK_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const FALLBACK_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

export const FONT_OPTIONS: FontOption[] = [
  { id: "default", label: "Default", hint: "Roboto / system sans", stack: null },
  { id: "system-mono", label: "System mono", hint: "Terminal look, nothing to download", stack: FALLBACK_MONO },
  {
    id: "space-grotesk",
    label: "Space Grotesk",
    hint: "Clean grotesk with quirks",
    stack: `"Space Grotesk", ${FALLBACK_SANS}`,
    load: () => Promise.all([import("@fontsource/space-grotesk/latin-400.css"), import("@fontsource/space-grotesk/latin-600.css")]),
  },
  {
    id: "chakra-petch",
    label: "Chakra Petch",
    hint: "Angular techno sans",
    stack: `"Chakra Petch", ${FALLBACK_SANS}`,
    load: () => Promise.all([import("@fontsource/chakra-petch/latin-400.css"), import("@fontsource/chakra-petch/latin-600.css")]),
  },
  {
    id: "rajdhani",
    label: "Rajdhani",
    hint: "Narrow HUD sans",
    stack: `"Rajdhani", ${FALLBACK_SANS}`,
    adjust: 0.52,
    load: () => Promise.all([import("@fontsource/rajdhani/latin-400.css"), import("@fontsource/rajdhani/latin-600.css")]),
  },
  {
    id: "oxanium",
    label: "Oxanium",
    hint: "Squared sci-fi display",
    stack: `"Oxanium", ${FALLBACK_SANS}`,
    load: () => Promise.all([import("@fontsource/oxanium/latin-400.css"), import("@fontsource/oxanium/latin-600.css")]),
  },
  {
    id: "jetbrains-mono",
    label: "JetBrains Mono",
    hint: "Readable coding mono",
    stack: `"JetBrains Mono", ${FALLBACK_MONO}`,
    load: () => Promise.all([import("@fontsource/jetbrains-mono/latin-400.css"), import("@fontsource/jetbrains-mono/latin-600.css")]),
  },
  {
    id: "share-tech-mono",
    label: "Share Tech Mono",
    hint: "Thin console mono",
    stack: `"Share Tech Mono", ${FALLBACK_MONO}`,
    load: () => import("@fontsource/share-tech-mono/latin-400.css"),
  },
  {
    id: "vt323",
    label: "VT323",
    hint: "Retro CRT terminal",
    stack: `"VT323", ${FALLBACK_MONO}`,
    adjust: 0.6,
    load: () => import("@fontsource/vt323/latin-400.css"),
  },
];

const BY_ID = new Map(FONT_OPTIONS.map((f) => [f.id, f]));

export function fontOption(id: string | null | undefined): FontOption {
  return BY_ID.get(id as FontId) ?? FONT_OPTIONS[0];
}

function readFont(): FontId {
  return fontOption(loadString("font", "default")).id;
}

export const font = ref<FontId>(readFont());

const loaded = new Set<FontId>();

/** Fetch a font's faces (once). Failures fall back to the stack's next family. */
export function loadFont(id: FontId): Promise<void> {
  const opt = fontOption(id);
  if (!opt.load || loaded.has(opt.id)) return Promise.resolve();
  loaded.add(opt.id);
  return opt.load().then(
    () => undefined,
    () => void loaded.delete(opt.id),
  );
}

/** Paint `--pawn-font` (read by styles.css) and the size adjust on body. */
export function applyFont(id: FontId = font.value, element: HTMLElement = document.body): void {
  const opt = fontOption(id);
  if (opt.stack) element.style.setProperty("--pawn-font", opt.stack);
  else element.style.removeProperty("--pawn-font");
  if (opt.adjust) element.style.setProperty("--pawn-font-adjust", String(opt.adjust));
  else element.style.removeProperty("--pawn-font-adjust");
  element.dataset.pawnFont = opt.id;
  void loadFont(opt.id);
}

export function setFont(id: FontId | null): void {
  if (!id || !BY_ID.has(id)) return;
  font.value = id;
  saveString("font", id);
  applyFont(id);
}
