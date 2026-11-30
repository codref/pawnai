// Red-string geometry: a sagging quadratic Bézier between two pins, a
// damped "twang" when a string is freshly tied or plucked, a zig-zag variant
// for contradictions, and hit-testing for hover and the scissors.

export interface Pt {
  x: number;
  y: number;
}

export interface SagOptions {
  /** Sag as a share of the span. */
  sag?: number;
  /** Cap on how far a long string hangs. */
  maxSag?: number;
  /** Extra sideways offset (the wobble), perpendicular to the span. */
  wobble?: number;
}

/** Control point of the sagging curve: span midpoint, lowered by gravity. */
export function sagControl(a: Pt, b: Pt, opts: SagOptions = {}): Pt {
  const sag = opts.sag ?? 0.16;
  const maxSag = opts.maxSag ?? 140;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  // Yarn hangs straight down; a vertical string barely sags.
  const horizontal = len ? Math.abs(dx) / len : 0;
  const drop = Math.min(len * sag, maxSag) * (0.25 + 0.75 * horizontal);
  const wobble = opts.wobble ?? 0;
  const nx = len ? -dy / len : 0;
  const ny = len ? dx / len : 0;
  return { x: mx + nx * wobble, y: my + drop + ny * wobble };
}

export function quadPoint(a: Pt, c: Pt, b: Pt, t: number): Pt {
  const u = 1 - t;
  return {
    x: u * u * a.x + 2 * u * t * c.x + t * t * b.x,
    y: u * u * a.y + 2 * u * t * c.y + t * t * b.y,
  };
}

function quadTangent(a: Pt, c: Pt, b: Pt, t: number): Pt {
  return {
    x: 2 * (1 - t) * (c.x - a.x) + 2 * t * (b.x - c.x),
    y: 2 * (1 - t) * (c.y - a.y) + 2 * t * (b.y - c.y),
  };
}

function r(n: number): string {
  return (Math.round(n * 10) / 10).toString();
}

export function stringPath(a: Pt, b: Pt, opts: SagOptions = {}): string {
  const c = sagControl(a, b, opts);
  return `M${r(a.x)},${r(a.y)} Q${r(c.x)},${r(c.y)} ${r(b.x)},${r(b.y)}`;
}

/** A taut, jagged string for contradictions: the curve with alternating kinks. */
export function zigzagPath(a: Pt, b: Pt, opts: SagOptions & { amplitude?: number; segments?: number } = {}): string {
  const c = sagControl(a, b, { ...opts, sag: (opts.sag ?? 0.16) * 0.4 });
  const segments = Math.max(4, opts.segments ?? 14);
  const amp = opts.amplitude ?? 7;
  const parts = [`M${r(a.x)},${r(a.y)}`];
  for (let i = 1; i < segments; i++) {
    const t = i / segments;
    const p = quadPoint(a, c, b, t);
    const tan = quadTangent(a, c, b, t);
    const len = Math.hypot(tan.x, tan.y) || 1;
    const side = i % 2 ? 1 : -1;
    parts.push(`L${r(p.x + (-tan.y / len) * amp * side)},${r(p.y + (tan.x / len) * amp * side)}`);
  }
  parts.push(`L${r(b.x)},${r(b.y)}`);
  return parts.join(" ");
}

export function midpoint(a: Pt, b: Pt, opts: SagOptions = {}): Pt {
  return quadPoint(a, sagControl(a, b, opts), b, 0.5);
}

/** Shortest distance from *p* to the sagging string (sampled). */
export function distanceToString(p: Pt, a: Pt, b: Pt, opts: SagOptions = {}, samples = 32): number {
  const c = sagControl(a, b, opts);
  let best = Infinity;
  let prev = a;
  for (let i = 1; i <= samples; i++) {
    const cur = quadPoint(a, c, b, i / samples);
    best = Math.min(best, segmentDistance(p, prev, cur));
    prev = cur;
  }
  return best;
}

function segmentDistance(p: Pt, a: Pt, b: Pt): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const l2 = dx * dx + dy * dy;
  const t = l2 ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / l2)) : 0;
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

/** A plucked string: damped harmonic oscillator on the sideways offset. */
export interface Wobble {
  amp: number;
  vel: number;
}

export function pluck(strength = 36): Wobble {
  return { amp: strength, vel: 0 };
}

/** Advance a wobble by one frame. Returns false once it has died out. */
export function stepWobble(w: Wobble, k = 0.18, damping = 0.12): boolean {
  const acc = -k * w.amp - damping * w.vel;
  w.vel += acc;
  w.amp += w.vel;
  if (Math.abs(w.amp) < 0.2 && Math.abs(w.vel) < 0.2) {
    w.amp = 0;
    w.vel = 0;
    return false;
  }
  return true;
}

/** Is *p* inside polygon *poly* (even-odd rule)? Used by the lasso. */
export function pointInPolygon(p: Pt, poly: Pt[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y || 1e-9) + a.x) {
      inside = !inside;
    }
  }
  return inside;
}

export function polygonPath(poly: Pt[]): string {
  if (!poly.length) return "";
  return `M${poly.map((p) => `${r(p.x)},${r(p.y)}`).join(" L")} Z`;
}
