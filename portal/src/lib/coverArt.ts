// Artwork for tracks that have none: a deterministic neon scene from the album
// and artist, so the same record always looks the same (CoverArt.vue draws it).
const INKS = ["neon", "ice", "toxic", "volt", "ember", "red", "hot", "violet"] as const;

export interface CoverArtSpec {
  a: string;
  b: string;
  /** Sun height and size, in the 100×100 view box. */
  sunY: number;
  sunR: number;
  /** Skyline bar heights. */
  bars: number[];
  glyph: string;
}

export function hashText(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

export function coverArt(seed: string): CoverArtSpec {
  let h = hashText(seed.toLowerCase());
  const take = (n: number): number => {
    const v = h % n;
    h = Math.imul(h ^ (h >>> 7), 2654435761) >>> 0;
    return v;
  };
  const a = take(INKS.length);
  const b = (a + 2 + take(INKS.length - 3)) % INKS.length;
  return {
    a: `var(--pawn-sw-${INKS[a]})`,
    b: `var(--pawn-sw-${INKS[b]})`,
    sunY: 34 + take(16),
    sunR: 14 + take(12),
    bars: Array.from({ length: 9 }, () => 4 + take(22)),
    // A letter if there is one: "04 - Red" is an R, not a 0.
    glyph: (/\p{L}/u.exec(seed.split("|")[0])?.[0] ?? /\p{N}/u.exec(seed.split("|")[0])?.[0] ?? "♪").toUpperCase(),
  };
}
