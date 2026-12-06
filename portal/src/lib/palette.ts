// The appearance palette: swatches and gradient presets for entry icons,
// header banners and tag dots (docs/PORTAL.md#appearance). Values are keys;
// the colours live in styles.css as --pawn-sw-<key> (and -ink), so dark and
// light themes each get a readable variant. Keep the key lists in sync with
// STYLE_SWATCHES / STYLE_GRADIENTS in pawn_server/core/portal_styles.py.
import type { HeaderStyle } from "@/api";

export interface Swatch {
  key: string;
  label: string;
}

/** Neon pins from the brainmap, plus a muted steel. */
export const SWATCHES: Swatch[] = [
  { key: "neon", label: "Neon" },
  { key: "ice", label: "Ice" },
  { key: "toxic", label: "Toxic" },
  { key: "volt", label: "Volt" },
  { key: "ember", label: "Ember" },
  { key: "red", label: "Red" },
  { key: "hot", label: "Hot" },
  { key: "violet", label: "Violet" },
  { key: "steel", label: "Steel" },
];

export interface Gradient {
  key: string;
  label: string;
  /** Swatch keys or literal CSS colours, left to right. */
  stops: string[];
  /** Text colour on the banner: a swatch key (its -ink) or a literal. */
  ink: string;
}

export const GRADIENTS: Gradient[] = [
  { key: "synthwave", label: "Synthwave", stops: ["hot", "violet"], ink: "hot" },
  { key: "glacier", label: "Glacier", stops: ["neon", "ice"], ink: "neon" },
  { key: "acid", label: "Acid", stops: ["toxic", "volt"], ink: "toxic" },
  { key: "sunset", label: "Sunset", stops: ["ember", "hot"], ink: "ember" },
  { key: "nightcity", label: "Night city", stops: ["violet", "neon"], ink: "violet" },
  { key: "blackwall", label: "Blackwall", stops: ["#0d141c", "red", "violet"], ink: "#f4f7fa" },
];

export const SWATCH_KEYS = SWATCHES.map((s) => s.key);
export const GRADIENT_KEYS = GRADIENTS.map((g) => g.key);

const SWATCH_SET = new Set(SWATCH_KEYS);
const GRADIENT_BY_KEY = new Map(GRADIENTS.map((g) => [g.key, g]));

export function isSwatch(key: string | null | undefined): key is string {
  return !!key && SWATCH_SET.has(key);
}

/** `var(--pawn-sw-neon)`, or null for an unknown key. */
export function swatchVar(key: string | null | undefined): string | null {
  return isSwatch(key) ? `var(--pawn-sw-${key})` : null;
}

function stopCss(stop: string): string {
  return swatchVar(stop) ?? stop;
}

/** CSS `linear-gradient(...)` for a preset; null for an unknown key. */
export function gradientCss(key: string | null | undefined, direction = "90deg"): string | null {
  const g = key ? GRADIENT_BY_KEY.get(key) : undefined;
  if (!g) return null;
  return `linear-gradient(${direction}, ${g.stops.map(stopCss).join(", ")})`;
}

/** Background for a header (banner or row stripe); null when none/unknown. */
export function headerBackground(header: HeaderStyle | null | undefined, direction = "90deg"): string | null {
  if (!header) return null;
  if (header.type === "solid") return swatchVar(header.swatch);
  return gradientCss(header.gradient, direction);
}

/** Text colour that reads on a header banner. */
export function headerInk(header: HeaderStyle | null | undefined): string {
  if (!header) return "inherit";
  if (header.type === "solid") return isSwatch(header.swatch) ? `var(--pawn-sw-${header.swatch}-ink)` : "inherit";
  const g = GRADIENT_BY_KEY.get(header.gradient);
  if (!g) return "inherit";
  return isSwatch(g.ink) ? `var(--pawn-sw-${g.ink}-ink)` : g.ink;
}

/** The single colour that stands for a header (tab underline, folder icon). */
export function headerAccent(header: HeaderStyle | null | undefined): string | null {
  if (!header) return null;
  if (header.type === "solid") return swatchVar(header.swatch);
  const g = GRADIENT_BY_KEY.get(header.gradient);
  const stop = g?.stops.find((s) => isSwatch(s));
  return stop ? swatchVar(stop) : null;
}

export interface TagColor {
  key: string;
  /** True when the colour comes from a parent tag (`work` for `work/acme`). */
  inherited: boolean;
}

/** A tag's swatch, walking up `/` parents; null when nothing is set. */
export function tagColor(tag: string, map: Record<string, string>): TagColor | null {
  const parts = tag.split("/");
  for (let i = parts.length; i > 0; i--) {
    const key = map[parts.slice(0, i).join("/")];
    if (isSwatch(key)) return { key, inherited: i < parts.length };
  }
  return null;
}

export interface TagDots {
  /** Distinct swatch keys, at most `max`, in tag order. */
  colors: string[];
  /** Further distinct colours not drawn. */
  extra: number;
  /** Every tag with its colour (null = uncoloured), for the tooltip. */
  all: { tag: string; color: string | null }[];
}

/** What a row draws for its tags: a few distinct coloured dots. */
export function tagDots(tags: readonly string[], map: Record<string, string>, max = 3): TagDots {
  const distinct: string[] = [];
  const all = tags.map((tag) => {
    const c = tagColor(tag, map);
    if (c && !distinct.includes(c.key)) distinct.push(c.key);
    return { tag, color: c?.key ?? null };
  });
  return { colors: distinct.slice(0, max), extra: Math.max(0, distinct.length - max), all };
}
