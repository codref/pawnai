// What the session tab shows for one transcript: which turns survive the
// speaker chip and the find box, and the spoken text an annotation is
// measured on. A relabel changes the label only.

export interface TranscriptSegmentText {
  text: string;
}

export interface TranscriptTurnText {
  label: string;
  segments: TranscriptSegmentText[];
}

/** Spoken words of one turn, in order. Labels are not part of the text. */
export function utteranceText(segments: TranscriptSegmentText[]): string {
  return segments
    .map((seg) => seg.text.trim())
    .filter(Boolean)
    .join(" ");
}

export function filterTurns<T extends TranscriptTurnText>(
  turns: T[],
  opts: { speaker?: string; find?: string } = {},
): T[] {
  const speaker = (opts.speaker ?? "").trim();
  const needle = (opts.find ?? "").trim().toLowerCase();
  return turns.filter((turn) => {
    if (speaker && turn.label !== speaker) return false;
    if (!needle) return true;
    return turn.segments.some((seg) => seg.text.toLowerCase().includes(needle));
  });
}

/** Display rename. The segment text is copied through unchanged. */
export function relabelTurns<T extends TranscriptTurnText>(turns: T[], from: string, to: string): T[] {
  const name = to.trim();
  if (!from || !name || from === name) return turns;
  return turns.map((turn) => (turn.label === from ? { ...turn, label: name } : turn));
}
