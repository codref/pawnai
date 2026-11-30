// A small, deterministic force layout for brainmap boards.
//
// Cards are boxes, strings are springs. Forces: pairwise repulsion between
// card centres, box collision, one spring per string (rest length depends on
// the role), and weak gravity toward a per-kind lane so the board reads the
// same way every time (hubs in the middle, people on the left, tapes at the
// bottom, hunches on top). Pinned cards never move. `alpha` cools like d3's
// so a board settles instead of jittering forever; `reheat` wakes it.

export interface BodyInit {
  id: string;
  kind: string;
  w: number;
  h: number;
  x?: number;
  y?: number;
  pinned?: boolean;
}

export interface Body {
  id: string;
  kind: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  w: number;
  h: number;
  pinned: boolean;
  mass: number;
}

export interface SpringInit {
  from: string;
  to: string;
  role?: string;
}

interface Spring {
  a: Body;
  b: Body;
  rest: number;
  k: number;
}

export interface SimOptions {
  repulsion: number;
  springK: number;
  gravity: number;
  damping: number;
  collisionPad: number;
  maxSpeed: number;
  alphaDecay: number;
  alphaMin: number;
}

export const DEFAULT_SIM: SimOptions = {
  repulsion: 260_000,
  springK: 0.035,
  gravity: 0.01,
  damping: 0.82,
  collisionPad: 18,
  maxSpeed: 60,
  alphaDecay: 0.022,
  alphaMin: 0.002,
};

/** Where each kind of card drifts to when nothing pulls it elsewhere. */
export const LANES: Record<string, { x?: number; y?: number; mass?: number }> = {
  thread: { x: 0, y: 0, mass: 3 },
  question: { y: -120, mass: 2 },
  decision: { y: -60, mass: 2 },
  commitment: { y: 80, mass: 2 },
  prediction: { y: -200, mass: 2 },
  hypothesis: { y: -520, mass: 2 },
  person: { x: -1100, mass: 1.5 },
  session: { y: 720, mass: 1.5 },
  item: { mass: 1 },
  scrap: { mass: 0.7 },
};

const REST: Record<string, number> = {
  parent: 340,
  origin: 260,
  evidence_for: 280,
  evidence_against: 300,
  contradicts: 320,
  mentions: 300,
  updates: 280,
  resolves: 260,
  owner: 380,
  speaker: 380,
  source: 360,
};

export interface Sim {
  bodies: Body[];
  byId: Map<string, Body>;
  springs: Spring[];
  alpha: number;
  opts: SimOptions;
}

/** Mulberry32: tiny seeded PRNG so a board lays out the same way every time. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashSeed(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function createSim(
  nodes: BodyInit[],
  edges: SpringInit[],
  opts: Partial<SimOptions> = {},
  seed = 7,
): Sim {
  const rand = rng(seed);
  const bodies: Body[] = nodes.map((n) => {
    const lane = LANES[n.kind] ?? {};
    const spread = 900;
    const x = n.x ?? (lane.x ?? 0) + (rand() - 0.5) * spread;
    const y = n.y ?? (lane.y ?? 0) + (rand() - 0.5) * spread * 0.7;
    return {
      id: n.id,
      kind: n.kind,
      x,
      y,
      vx: 0,
      vy: 0,
      w: n.w,
      h: n.h,
      pinned: !!n.pinned,
      mass: lane.mass ?? 1,
    };
  });
  const byId = new Map(bodies.map((b) => [b.id, b]));
  const sim: Sim = { bodies, byId, springs: [], alpha: 1, opts: { ...DEFAULT_SIM, ...opts } };
  setSprings(sim, edges);
  return sim;
}

export function setSprings(sim: Sim, edges: SpringInit[]): void {
  sim.springs = [];
  for (const e of edges) {
    const a = sim.byId.get(e.from);
    const b = sim.byId.get(e.to);
    if (!a || !b || a === b) continue;
    sim.springs.push({ a, b, rest: REST[e.role ?? ""] ?? 300, k: sim.opts.springK });
  }
}

/** Add or drop bodies so the sim matches *nodes*; keeps positions of survivors. */
export function syncBodies(sim: Sim, nodes: BodyInit[], seed = 11): void {
  const rand = rng(seed);
  const keep = new Set(nodes.map((n) => n.id));
  sim.bodies = sim.bodies.filter((b) => keep.has(b.id));
  sim.byId = new Map(sim.bodies.map((b) => [b.id, b]));
  for (const n of nodes) {
    const existing = sim.byId.get(n.id);
    if (existing) {
      existing.w = n.w;
      existing.h = n.h;
      if (n.pinned !== undefined) existing.pinned = n.pinned;
      continue;
    }
    const lane = LANES[n.kind] ?? {};
    const body: Body = {
      id: n.id,
      kind: n.kind,
      x: n.x ?? (lane.x ?? 0) + (rand() - 0.5) * 600,
      y: n.y ?? (lane.y ?? 0) + (rand() - 0.5) * 400,
      vx: 0,
      vy: 0,
      w: n.w,
      h: n.h,
      pinned: !!n.pinned,
      mass: lane.mass ?? 1,
    };
    sim.bodies.push(body);
    sim.byId.set(body.id, body);
  }
}

export function reheat(sim: Sim, alpha = 0.6): void {
  sim.alpha = Math.max(sim.alpha, alpha);
}

export function settled(sim: Sim): boolean {
  return sim.alpha < sim.opts.alphaMin;
}

/** One step. Returns kinetic energy (sum of v²) of the free bodies. */
export function tick(sim: Sim): number {
  const { bodies, springs, opts } = sim;
  const alpha = sim.alpha;
  const n = bodies.length;
  const fx = new Float64Array(n);
  const fy = new Float64Array(n);
  const index = new Map<Body, number>();
  bodies.forEach((b, i) => index.set(b, i));

  for (let i = 0; i < n; i++) {
    const a = bodies[i];
    for (let j = i + 1; j < n; j++) {
      const b = bodies[j];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      if (dx === 0 && dy === 0) {
        // Coincident cards: nudge apart deterministically.
        dx = (i - j) * 0.5 || 0.5;
        dy = 0.25;
      }
      const d2 = Math.max(dx * dx + dy * dy, 400);
      const d = Math.sqrt(d2);
      const rep = opts.repulsion / d2;
      const px = (dx / d) * rep;
      const py = (dy / d) * rep;
      fx[i] -= px;
      fy[i] -= py;
      fx[j] += px;
      fy[j] += py;
    }
  }

  for (const s of springs) {
    const dx = s.b.x - s.a.x;
    const dy = s.b.y - s.a.y;
    const d = Math.sqrt(dx * dx + dy * dy) || 1;
    const f = s.k * (d - s.rest);
    const ux = (dx / d) * f;
    const uy = (dy / d) * f;
    const ia = index.get(s.a)!;
    const ib = index.get(s.b)!;
    fx[ia] += ux;
    fy[ia] += uy;
    fx[ib] -= ux;
    fy[ib] -= uy;
  }

  let energy = 0;
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    if (b.pinned) {
      b.vx = 0;
      b.vy = 0;
      continue;
    }
    const lane = LANES[b.kind] ?? {};
    if (lane.x !== undefined) fx[i] += (lane.x - b.x) * opts.gravity * b.mass;
    else fx[i] += -b.x * opts.gravity * 0.08;
    if (lane.y !== undefined) fy[i] += (lane.y - b.y) * opts.gravity * b.mass;
    else fy[i] += -b.y * opts.gravity * 0.08;

    b.vx = (b.vx + (fx[i] / b.mass) * alpha) * opts.damping;
    b.vy = (b.vy + (fy[i] / b.mass) * alpha) * opts.damping;
    const speed = Math.hypot(b.vx, b.vy);
    if (speed > opts.maxSpeed) {
      b.vx = (b.vx / speed) * opts.maxSpeed;
      b.vy = (b.vy / speed) * opts.maxSpeed;
    }
    b.x += b.vx;
    b.y += b.vy;
    energy += b.vx * b.vx + b.vy * b.vy;
  }
  resolveCollisions(sim);
  sim.alpha += (0 - sim.alpha) * opts.alphaDecay;
  return energy;
}

/**
 * Hard box separation: cards never overlap, whatever the forces say. Each
 * overlapping pair is pushed apart along the axis of least overlap; a pinned
 * card does not move, so its partner takes the whole push.
 */
export function resolveCollisions(sim: Sim, passes = 2): void {
  const { bodies, opts } = sim;
  const n = bodies.length;
  for (let pass = 0; pass < passes; pass++) {
    for (let i = 0; i < n; i++) {
      const a = bodies[i];
      for (let j = i + 1; j < n; j++) {
        const b = bodies[j];
        if (a.pinned && b.pinned) continue;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const ox = (a.w + b.w) / 2 + opts.collisionPad - Math.abs(dx);
        const oy = (a.h + b.h) / 2 + opts.collisionPad - Math.abs(dy);
        if (ox <= 0 || oy <= 0) continue;
        const shareA = a.pinned ? 0 : b.pinned ? 1 : 0.5;
        const shareB = 1 - shareA;
        if (ox < oy) {
          const s = dx === 0 ? (i % 2 ? 1 : -1) : Math.sign(dx);
          a.x -= s * ox * shareA;
          b.x += s * ox * shareB;
        } else {
          const s = dy === 0 ? (i % 2 ? 1 : -1) : Math.sign(dy);
          a.y -= s * oy * shareA;
          b.y += s * oy * shareB;
        }
      }
    }
  }
}

/** Run until cool (or *maxTicks*). Returns the number of ticks taken. */
export function settle(sim: Sim, maxTicks = 600): number {
  let ticks = 0;
  while (!settled(sim) && ticks < maxTicks) {
    tick(sim);
    ticks++;
  }
  return ticks;
}

export interface Bounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export function bounds(bodies: Body[]): Bounds | null {
  if (!bodies.length) return null;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const b of bodies) {
    minX = Math.min(minX, b.x - b.w / 2);
    minY = Math.min(minY, b.y - b.h / 2);
    maxX = Math.max(maxX, b.x + b.w / 2);
    maxY = Math.max(maxY, b.y + b.h / 2);
  }
  return { minX, minY, maxX, maxY };
}
