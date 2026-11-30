// localStorage helpers. Storage can be missing or throw (private windows,
// blocked site data), so every access is wrapped and falls back to defaults.

const PREFIX = "pawn.portal.";

export function loadString(key: string, fallback = ""): string {
  try {
    const value = window.localStorage.getItem(PREFIX + key);
    return value ?? fallback;
  } catch {
    return fallback;
  }
}

export function saveString(key: string, value: string | null): void {
  try {
    if (value === null) window.localStorage.removeItem(PREFIX + key);
    else window.localStorage.setItem(PREFIX + key, value);
  } catch {
    /* storage unavailable: keep in memory only */
  }
}

export function loadJson<T>(key: string, fallback: T): T {
  const raw = loadString(key, "");
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function saveJson(key: string, value: unknown): void {
  try {
    saveString(key, JSON.stringify(value));
  } catch {
    /* not serializable */
  }
}
