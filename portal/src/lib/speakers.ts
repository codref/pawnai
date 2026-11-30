// Speaker chips: anonymous diarization labels read as ?1, ?2, … and the
// color is stable for a given name so the same person stays the same hue.

const ANON = /^SPEAKER_(\d+)$/i;

/** ``SPEAKER_00`` → ``?1``. A real name is unchanged. */
export function speakerLabel(name: string): string {
  const raw = name.trim();
  const match = ANON.exec(raw);
  if (match) return `?${Number(match[1]) + 1}`;
  return raw || "?";
}

/** One or two initials. Anonymous labels stay a question mark in the avatar. */
export function speakerInitials(label: string): string {
  if (label.startsWith("?")) return "?";
  const parts = label.split(/[\s._-]+/).filter(Boolean);
  const letters = (parts[0]?.[0] ?? "") + (parts[1]?.[0] ?? "");
  return (letters || "?").toUpperCase();
}

/** Number of skin palette slots (`--pawn-spk-0` … `--pawn-spk-5`). */
export const SPEAKER_SLOTS = 6;

/** Stable palette slot for a speaker name or label. */
export function speakerSlot(name: string): number {
  const key = name.trim().toLowerCase();
  let hash = 0;
  for (let i = 0; i < key.length; i++) hash = (hash * 33 + key.charCodeAt(i)) >>> 0;
  return hash % SPEAKER_SLOTS;
}

/** Theme-aware speaker color (a CSS var, so it follows the skin and mode). */
export function speakerColor(name: string): string {
  return `var(--pawn-spk-${speakerSlot(name)})`;
}
