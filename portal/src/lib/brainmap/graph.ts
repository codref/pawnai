// Board graph helpers: merge spilled evidence, focus neighbourhoods,
// filters, search, the interrogation queue and HUD counts.
import type { BrainEdge, BrainGraph, BrainKind, BrainNode, BrainSuggestion } from "@/api";

export const HUB_KINDS: readonly BrainKind[] = [
  "thread",
  "question",
  "decision",
  "commitment",
  "prediction",
  "hypothesis",
];
export const EVIDENCE_KINDS: readonly BrainKind[] = ["item", "scrap"];
export const CONTEXT_KINDS: readonly BrainKind[] = ["person", "session"];

const DONE = new Set(["done", "dismissed", "expired", "resolved", "filed", "task", "superseded"]);

export function isHub(node: Pick<BrainNode, "kind">): boolean {
  return HUB_KINDS.includes(node.kind);
}

export function isEvidence(node: Pick<BrainNode, "kind">): boolean {
  return EVIDENCE_KINDS.includes(node.kind);
}

export function isDone(node: Pick<BrainNode, "status">): boolean {
  return DONE.has(node.status);
}

export function emptyGraph(board = "items"): BrainGraph {
  return { board, nodes: [], edges: [], suggestions: [], emergence_enabled: false, truncated: false };
}

/** Add spilled nodes and edges without duplicating what is already pinned. */
export function mergeGraph(
  base: BrainGraph,
  extra: { nodes?: BrainNode[]; edges?: BrainEdge[]; suggestions?: BrainSuggestion[] },
): BrainGraph {
  const nodes = new Map(base.nodes.map((n) => [n.id, n]));
  for (const n of extra.nodes ?? []) if (!nodes.has(n.id)) nodes.set(n.id, n);
  const edges = new Map(base.edges.map((e) => [e.id, e]));
  for (const e of extra.edges ?? []) edges.set(e.id, e);
  const sugg = new Map(base.suggestions.map((s) => [s.id, s]));
  for (const s of extra.suggestions ?? []) sugg.set(s.id, s);
  return { ...base, nodes: [...nodes.values()], edges: [...edges.values()], suggestions: [...sugg.values()] };
}

export function edgeBetween(graph: BrainGraph, a: string, b: string): BrainEdge | undefined {
  return graph.edges.find((e) => (e.from === a && e.to === b) || (e.from === b && e.to === a));
}

/** Ids within *hops* strings of *id* (suggestions count when asked). */
export function neighbourhood(graph: BrainGraph, id: string, hops = 1, withSuggestions = true): Set<string> {
  const adj = new Map<string, string[]>();
  const add = (a: string, b: string) => {
    (adj.get(a) ?? adj.set(a, []).get(a)!).push(b);
    (adj.get(b) ?? adj.set(b, []).get(b)!).push(a);
  };
  for (const e of graph.edges) add(e.from, e.to);
  if (withSuggestions) for (const s of graph.suggestions) add(s.from, s.to);
  const seen = new Set([id]);
  let frontier = [id];
  for (let h = 0; h < hops; h++) {
    const next: string[] = [];
    for (const cur of frontier) {
      for (const nb of adj.get(cur) ?? []) {
        if (!seen.has(nb)) {
          seen.add(nb);
          next.push(nb);
        }
      }
    }
    frontier = next;
  }
  return seen;
}

export interface BoardFilter {
  kinds: Set<BrainKind>;
  showSuggestions: boolean;
  showDone: boolean;
}

export function filterGraph(graph: BrainGraph, f: BoardFilter): BrainGraph {
  const nodes = graph.nodes.filter((n) => f.kinds.has(n.kind) && (f.showDone || !isDone(n)));
  const ids = new Set(nodes.map((n) => n.id));
  return {
    ...graph,
    nodes,
    edges: graph.edges.filter((e) => ids.has(e.from) && ids.has(e.to)),
    suggestions: f.showSuggestions ? graph.suggestions.filter((s) => ids.has(s.from) && ids.has(s.to)) : [],
  };
}

/** Case-insensitive match on title, body, quote and people. */
export function searchGraph(graph: BrainGraph, q: string): Set<string> {
  const needle = q.trim().toLowerCase();
  const out = new Set<string>();
  if (!needle) return out;
  for (const n of graph.nodes) {
    const hay = [n.title, n.body, n.quote, n.meta.owner, n.meta.speaker].filter(Boolean).join(" ").toLowerCase();
    if (hay.includes(needle)) out.add(n.id);
  }
  return out;
}

export type QueueEntry =
  | { type: "suggestion"; id: string; suggestion: BrainSuggestion; score: number; focus: string[] }
  | { type: "proposed"; id: string; node: BrainNode; score: number; focus: string[] };

/** Everything waiting for a human verdict, most promising first. */
export function interrogationQueue(graph: BrainGraph): QueueEntry[] {
  const ids = new Set(graph.nodes.map((n) => n.id));
  const out: QueueEntry[] = [];
  for (const s of graph.suggestions) {
    if (!ids.has(s.from) || !ids.has(s.to)) continue;
    // Suggestions are distances: closer is more promising.
    out.push({ type: "suggestion", id: s.id, suggestion: s, score: 1 - (s.score ?? 0.5), focus: [s.from, s.to] });
  }
  for (const n of graph.nodes) {
    if (!n.proposed || isDone(n)) continue;
    if (!n.actions.includes("accept") && !n.actions.includes("dismiss")) continue;
    out.push({ type: "proposed", id: n.id, node: n, score: 0.9, focus: [n.id] });
  }
  return out.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id));
}

export interface BoardCounts {
  leads: number;
  hubs: number;
  strings: number;
  suggestions: number;
  proposed: number;
}

export function boardCounts(graph: BrainGraph): BoardCounts {
  return {
    leads: graph.nodes.filter(isEvidence).length,
    hubs: graph.nodes.filter(isHub).length,
    strings: graph.edges.length,
    suggestions: graph.suggestions.length,
    proposed: graph.nodes.filter((n) => n.proposed && !isDone(n)).length,
  };
}

/** Drop a node and every string touching it. */
export function removeNode(graph: BrainGraph, id: string): BrainGraph {
  return {
    ...graph,
    nodes: graph.nodes.filter((n) => n.id !== id),
    edges: graph.edges.filter((e) => e.from !== id && e.to !== id),
    suggestions: graph.suggestions.filter((s) => s.from !== id && s.to !== id),
  };
}

export function replaceNode(graph: BrainGraph, node: BrainNode): BrainGraph {
  return { ...graph, nodes: graph.nodes.map((n) => (n.id === node.id ? node : n)) };
}

/** On a user board every card the user owns can be taken off it. */
export function withRemoveVerb(graph: BrainGraph): BrainGraph {
  return {
    ...graph,
    nodes: graph.nodes.map((n) =>
      n.proposed || n.actions.includes("remove") ? n : { ...n, actions: [...n.actions, "remove"] },
    ),
  };
}

/** Cards that are new since the user last looked: new cards and the ends of new strings. */
export function newSince(graph: BrainGraph): Set<string> {
  const out = new Set(graph.nodes.filter((n) => n.meta?.new && !n.proposed).map((n) => n.id));
  for (const e of graph.edges) if (e.new) out.add(e.from);
  return out;
}

/** Ids that can be pinned on a user board (ghosts and note cards cannot). */
export function pinnable(id: string): boolean {
  return !id.startsWith("prop:") && !id.startsWith("note:");
}

/**
 * A card and its strings, ready to pin elsewhere: the cards plus what they are
 * tied to (subjects, people, tapes). Other items and loose evidence stay behind,
 * so sending one item never drags half the Items board along.
 */
export function webFor(graph: BrainGraph, ids: Iterable<string>): string[] {
  const kinds = new Map(graph.nodes.map((n) => [n.id, n.kind]));
  const out = new Set<string>();
  for (const id of ids) {
    if (!pinnable(id)) continue;
    out.add(id);
    for (const nb of neighbourhood(graph, id, 1, false)) {
      const k = kinds.get(nb);
      if (nb === id || !k || !pinnable(nb) || k === "item" || k === "scrap") continue;
      out.add(nb);
    }
  }
  return [...out];
}

/**
 * The web around one card: cards within *hops* strings (ghosts count), at most
 * *cap*, nearer and better-tied first. Mirrors `brainmap.ego` on the server
 * (used by the mock API for "Show web").
 */
export function egoGraph(graph: BrainGraph, center: string, hops = 2, cap = 25): BrainGraph {
  const nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  if (!nodes.has(center)) return graph;
  const adj = new Map<string, Set<string>>();
  for (const e of [...graph.edges, ...graph.suggestions]) {
    if (!adj.has(e.from)) adj.set(e.from, new Set());
    if (!adj.has(e.to)) adj.set(e.to, new Set());
    adj.get(e.from)!.add(e.to);
    adj.get(e.to)!.add(e.from);
  }
  const keep = [center];
  const kept = new Set(keep);
  let ring = [center];
  for (let h = 0; h < hops && keep.length < cap && ring.length; h++) {
    const next = new Map<string, number>();
    for (const id of ring)
      for (const other of adj.get(id) ?? [])
        if (nodes.has(other) && !kept.has(other)) next.set(other, (next.get(other) ?? 0) + 1);
    ring = [...next.keys()]
      .sort((a, b) => next.get(b)! - next.get(a)! || (a < b ? -1 : a > b ? 1 : 0))
      .slice(0, Math.max(0, cap - keep.length));
    for (const id of ring) {
      keep.push(id);
      kept.add(id);
    }
  }
  const inside = (e: { from: string; to: string }) => kept.has(e.from) && kept.has(e.to);
  return {
    ...graph,
    nodes: keep.map((id) => nodes.get(id)!),
    edges: graph.edges.filter(inside),
    suggestions: graph.suggestions.filter(inside),
    meta: { ...(graph.meta ?? { name: graph.board, title: graph.board, kind: "items" }), web: center },
    truncated: false,
  };
}
