// Browser-only appearance. Mode is the existing auto/dark/light preference
// (`theme`). Skin is default or cyberpunk (`skin`). The font lives in
// lib/fonts.ts (`font`). None of them is a server setting.
import { ref } from "vue";
import { Dark, setCssVar } from "quasar";
import { loadString, saveString } from "./storage";
import { applyFont } from "./fonts";

export type ThemeMode = "auto" | "dark" | "light";
export type ThemeSkin = "default" | "cyberpunk";

export const SKIN_CLASS = "pawn-skin-cyberpunk";

/** Quasar's stock brand colors. Inline vars are removed by writing these back. */
export const STOCK_BRAND = {
  primary: "#1976d2",
  secondary: "#26a69a",
  accent: "#9c27b0",
  dark: "#1d1d1d",
  "dark-page": "#121212",
  positive: "#21ba45",
  negative: "#c10015",
  info: "#31ccec",
  warning: "#f2c037",
} as const;

/** Deep cyan fill keeps white button labels readable. Bright cyan stays a CSS rule. */
export const CYBER_BRAND = {
  primary: "#0c6a80",
  secondary: "#ff4d9a",
  accent: "#5ce1ff",
  dark: "#0d141c",
  "dark-page": "#070b10",
  // Status fills: neon, but deep enough for white labels.
  positive: "#0f9e74",
  negative: "#d6245e",
  info: "#0c6a80",
  warning: "#c77a00",
} as const;

const BRAND_KEYS = ["primary", "secondary", "accent", "dark", "dark-page", "positive", "negative", "info", "warning"] as const;

export const MODE_OPTIONS: { id: ThemeMode; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "dark", label: "Dark" },
  { id: "light", label: "Light" },
];

export const SKIN_OPTIONS: { id: ThemeSkin; label: string }[] = [
  { id: "default", label: "Default" },
  { id: "cyberpunk", label: "Cyberpunk" },
];

/** The public browser demo opens in the look of its website. */
const DEMO = import.meta.env.VITE_PAWN_SEED === "demo";

function readMode(): ThemeMode {
  const value = loadString("theme", DEMO ? "dark" : "auto");
  return value === "dark" || value === "light" || value === "auto" ? value : "auto";
}

function readSkin(): ThemeSkin {
  return loadString("skin", DEMO ? "cyberpunk" : "default") === "cyberpunk" ? "cyberpunk" : "default";
}

export const mode = ref<ThemeMode>(readMode());
export const skin = ref<ThemeSkin>(readSkin());

export function skinLabel(value: ThemeSkin = skin.value): string {
  return value === "cyberpunk" ? "Cyberpunk" : "Default";
}

export function applySkin(next: ThemeSkin, element: HTMLElement = document.body): void {
  element.classList.toggle(SKIN_CLASS, next === "cyberpunk");
  const colors = next === "cyberpunk" ? CYBER_BRAND : STOCK_BRAND;
  for (const name of BRAND_KEYS) setCssVar(name, colors[name], element);
}

/** Paint the current mode and skin. Persists only when the user changes a control. */
export function applyAppearance(persist = false): void {
  if (persist) {
    saveString("theme", mode.value);
    saveString("skin", skin.value);
  }
  applySkin(skin.value);
  applyFont();
  Dark.set(mode.value === "auto" ? "auto" : mode.value === "dark");
}

export function setMode(next: ThemeMode | null): void {
  if (next !== "auto" && next !== "dark" && next !== "light") return;
  mode.value = next;
  applyAppearance(true);
}

export function setSkin(next: ThemeSkin | null): void {
  if (next !== "default" && next !== "cyberpunk") return;
  skin.value = next;
  applyAppearance(true);
}

export function cycleMode(): void {
  setMode(mode.value === "auto" ? "dark" : mode.value === "dark" ? "light" : "auto");
}
