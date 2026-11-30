// Map a session's global clock onto per-file audio and back. File spans come
// from the transcript (`offset` + `duration`); the player switches `<audio>`
// sources when playback crosses a boundary.

export interface AudioSpan {
  index: number;
  offset: number;
  duration: number;
}

export interface FilePosition {
  index: number;
  /** Seconds from the start of that file. */
  local: number;
}

/** False when no file has a duration, so global time cannot be mapped. */
export function spansKnown(files: AudioSpan[]): boolean {
  return files.some((file) => file.duration > 0);
}

/** Which file contains *global* seconds, and the time within that file. */
export function fileAt(files: AudioSpan[], global: number): FilePosition {
  if (!files.length) return { index: 0, local: Math.max(0, global) };
  const t = Math.max(0, global);
  // Unknown spans (no durations at all): treat the first file as the clock.
  if (!spansKnown(files)) return { index: files[0].index, local: t };
  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const end = file.offset + Math.max(0, file.duration);
    const last = i === files.length - 1;
    // A time exactly on the boundary belongs to the next file.
    if (t < end || (last && file.duration <= 0)) return { index: file.index, local: Math.max(0, t - file.offset) };
    if (!last && t < files[i + 1].offset) return { index: file.index, local: Math.max(0, t - file.offset) };
  }
  const last = files[files.length - 1];
  return { index: last.index, local: Math.max(0, t - last.offset) };
}

/** Global seconds for a position inside one file. */
export function globalTime(files: AudioSpan[], index: number, local: number): number {
  const file = files.find((item) => item.index === index) ?? files[index];
  if (!file) return Math.max(0, local);
  return file.offset + Math.max(0, local);
}

/** Length of the whole session, from the spans or a transcript fallback. */
export function totalDuration(files: AudioSpan[], fallback = 0): number {
  let end = Math.max(0, fallback);
  for (const file of files) end = Math.max(end, file.offset + Math.max(0, file.duration));
  return end;
}

/** `m:ss` or `h:mm:ss`. */
export function formatClock(seconds: number): string {
  const whole = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  if (h > 0) return `${h}:${pad(m)}:${pad(s)}`;
  return `${m}:${pad(s)}`;
}

/** Compact talk time: `12s` under a minute, otherwise whole minutes. */
export function formatTalk(seconds: number): string {
  const value = Math.max(0, seconds);
  if (value < 60) return `${Math.round(value)}s`;
  return `${Math.round(value / 60)}m`;
}
