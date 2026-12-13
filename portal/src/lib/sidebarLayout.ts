// Where the vault sidebar sits and how it shows, remembered per browser.
//
// place: right (its own drawer), left-column (a second column in the left
//        drawer, after the chats) or left-tab (a Vault tab inside the left
//        drawer).
// mode:  docked (pinned, pushes the page), overlay (an edge handle; a click
//        slides the vault over the page) or hidden (only the header button).
//        In left-tab the mode is not used: the tab follows the left drawer.
import { ref, watch } from "vue";
import { loadString, saveString } from "./storage";

export type VaultPlace = "right" | "left-column" | "left-tab";
export type VaultMode = "docked" | "overlay" | "hidden";
export type LeftTab = "chats" | "vault";

export const VAULT_PLACES: { value: VaultPlace; label: string }[] = [
  { value: "right", label: "Right" },
  { value: "left-column", label: "Left, after chats" },
  { value: "left-tab", label: "Left, as a tab" },
];

export interface VaultPrefs {
  place: VaultPlace;
  mode: VaultMode;
  leftTab: LeftTab;
  leftOpen: boolean;
  leftWidth: number;
  vaultWidth: number;
}

export const DEFAULT_WIDTH = 300;
type Load = (key: string, fallback: string) => string;

function width(load: Load, key: string, legacy?: string): number {
  const raw = load(key, "") || (legacy ? load(legacy, "") : "");
  const n = Number(raw);
  return raw && Number.isFinite(n) && n >= 200 && n <= 640 ? n : DEFAULT_WIDTH;
}

/** Saved prefs, with the pre-refactor keys (layout.right, layout.rightWidth) migrated. */
export function readPrefs(load: Load, wide: boolean): VaultPrefs {
  const place = load("layout.vault.place", "");
  let mode = load("layout.vault.mode", "");
  if (!["docked", "overlay", "hidden"].includes(mode)) {
    const legacy = load("layout.right", "");
    mode = legacy === "0" ? "hidden" : legacy === "1" || wide ? "docked" : "overlay";
  }
  const left = load("layout.left", "");
  return {
    place: (["right", "left-column", "left-tab"].includes(place) ? place : "right") as VaultPlace,
    mode: mode as VaultMode,
    leftTab: load("layout.vault.leftTab", "chats") === "vault" ? "vault" : "chats",
    // First visit: open on a wide screen. Narrow screens start closed so the
    // drawer doesn't cover the page on load.
    leftOpen: wide && left !== "0",
    leftWidth: width(load, "layout.leftWidth"),
    vaultWidth: width(load, "layout.vaultWidth", "layout.rightWidth"),
  };
}

/** The mode actually shown: a narrow screen never docks the vault. */
export function effectiveMode(mode: VaultMode, narrow: boolean): VaultMode {
  return narrow && mode === "docked" ? "overlay" : mode;
}

export interface ToggleState {
  place: VaultPlace;
  mode: VaultMode;
  peek: boolean;
  leftOpen: boolean;
  leftTab: LeftTab;
}

/** Header button / `g f`. */
export function toggled(s: ToggleState, narrow = false): ToggleState {
  if (s.place === "left-tab") {
    return s.leftOpen && s.leftTab === "vault"
      ? { ...s, leftTab: "chats" }
      : { ...s, leftOpen: true, leftTab: "vault" };
  }
  const mode = effectiveMode(s.mode, narrow);
  if (mode === "overlay") return { ...s, peek: !s.peek };
  if (mode === "docked") return { ...s, mode: "hidden", peek: false };
  return { ...s, mode: "docked", peek: false };
}

// ── live state (one per page) ────────────────────────────────────────────
const prefs = readPrefs(loadString, typeof window === "undefined" || window.innerWidth >= 1024);

export const vaultPlace = ref<VaultPlace>(prefs.place);
export const vaultMode = ref<VaultMode>(prefs.mode);
export const leftTab = ref<LeftTab>(prefs.leftTab);
export const leftOpen = ref(prefs.leftOpen);
export const leftWidth = ref(prefs.leftWidth);
export const vaultWidth = ref(prefs.vaultWidth);
/** The overlay is slid out. Not remembered. */
export const vaultPeek = ref(false);

watch(vaultPlace, (v) => saveString("layout.vault.place", v));
watch(vaultMode, (v) => saveString("layout.vault.mode", v));
watch(leftTab, (v) => saveString("layout.vault.leftTab", v));
watch(leftOpen, (v) => saveString("layout.left", v ? "1" : "0"));
watch(leftWidth, (v) => saveString("layout.leftWidth", String(v)));
watch(vaultWidth, (v) => saveString("layout.vaultWidth", String(v)));

export function toggleVault(narrow = false): void {
  const next = toggled(
    {
      place: vaultPlace.value,
      mode: vaultMode.value,
      peek: vaultPeek.value,
      leftOpen: leftOpen.value,
      leftTab: leftTab.value,
    },
    narrow,
  );
  vaultMode.value = next.mode;
  vaultPeek.value = next.peek;
  leftOpen.value = next.leftOpen;
  leftTab.value = next.leftTab;
}

export function pinVault(): void {
  vaultMode.value = "docked";
  vaultPeek.value = false;
}

/** Unpin: back to the handle, left slid out so the click doesn't make it vanish. */
export function unpinVault(): void {
  vaultMode.value = "overlay";
  vaultPeek.value = true;
}

export function hideVault(): void {
  vaultMode.value = "hidden";
  vaultPeek.value = false;
}

export function setVaultPlace(place: VaultPlace): void {
  vaultPlace.value = place;
  vaultPeek.value = false;
  if (place === "left-tab") {
    leftOpen.value = true;
    leftTab.value = "vault";
  } else if (vaultMode.value === "hidden") {
    vaultMode.value = "docked";
  }
}
