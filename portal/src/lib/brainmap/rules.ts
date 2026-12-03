// What a user may tie on a board, and what tying means.
//
// - evidence (item / scrap) ↔ hub  → link the observation to the subject
// - hub ↔ hub                      → file the child under the parent thread
// - evidence ↔ evidence            → start a new thread from both (lasso)
// People and tapes are derived context: Pawn ties those itself.
import type { BrainGraph, BrainNode } from "@/api";
import { edgeBetween, isEvidence, isHub } from "./graph";

export type TieMode = "link" | "parent" | "lasso" | "note" | "wire";

export interface TieRole {
  role: string;
  label: string;
}

export type TieVerdict =
  | { ok: true; mode: TieMode; from: string; to: string; roles: TieRole[] }
  | { ok: false; reason: string };

export const LINK_ROLES: TieRole[] = [
  { role: "evidence_for", label: "Supports" },
  { role: "evidence_against", label: "Contradicts it" },
  { role: "mentions", label: "Mentions" },
  { role: "updates", label: "Updates" },
  { role: "resolves", label: "Resolves" },
];

function rolesFor(hub: BrainNode): TieRole[] {
  if (hub.kind === "thread") {
    return [LINK_ROLES[2], LINK_ROLES[0], LINK_ROLES[1], LINK_ROLES[3]];
  }
  if (hub.kind === "question" || hub.kind === "prediction" || hub.kind === "commitment") {
    return [LINK_ROLES[0], LINK_ROLES[1], LINK_ROLES[4], LINK_ROLES[2]];
  }
  return [LINK_ROLES[0], LINK_ROLES[1], LINK_ROLES[2], LINK_ROLES[3]];
}

export function canTie(graph: BrainGraph, a: BrainNode, b: BrainNode): TieVerdict {
  if (a.id === b.id) return { ok: false, reason: "A string needs two ends." };
  if (a.meta.proposal_id || b.meta.proposal_id) {
    return { ok: false, reason: "Accept or burn the ghost first." };
  }
  // Note cards are the user's own: a string to one only says what it is about.
  if (a.kind === "note" || b.kind === "note") {
    if (a.kind === "note" && b.kind === "note") return { ok: false, reason: "Two notes: lasso them instead." };
    if (edgeBetween(graph, a.id, b.id)) return { ok: false, reason: "Already tied." };
    const note = a.kind === "note" ? a : b;
    const other = note === a ? b : a;
    return { ok: true, mode: "note", from: note.id, to: other.id, roles: [{ role: "mentions", label: "About" }] };
  }
  // Wire cards (pulse entries) are outside news: a string says what it bears on,
  // kept on the board (not a training label).
  if (a.kind === "wire" || b.kind === "wire") {
    if (a.kind === "wire" && b.kind === "wire") return { ok: false, reason: "Two wire cards: tie each to what it is about." };
    if (edgeBetween(graph, a.id, b.id)) return { ok: false, reason: "Already tied." };
    const wire = a.kind === "wire" ? a : b;
    const other = wire === a ? b : a;
    return {
      ok: true,
      mode: "wire",
      from: wire.id,
      to: other.id,
      roles: [LINK_ROLES[3], LINK_ROLES[0], LINK_ROLES[1], LINK_ROLES[2]],
    };
  }
  if (!graph.emergence_enabled) {
    return { ok: false, reason: "Turn on emergence to tie strings: they become training labels." };
  }
  if (a.kind === "person" || a.kind === "session" || b.kind === "person" || b.kind === "session") {
    return { ok: false, reason: "People and tapes are wired by Pawn from the transcript." };
  }
  if (edgeBetween(graph, a.id, b.id)) return { ok: false, reason: "Already tied." };

  if (isEvidence(a) && isEvidence(b)) {
    return { ok: true, mode: "lasso", from: a.id, to: b.id, roles: [] };
  }
  if (isEvidence(a) !== isEvidence(b)) {
    const ev = isEvidence(a) ? a : b;
    const hub = ev === a ? b : a;
    if (!isHub(hub)) return { ok: false, reason: "Tie evidence to a thread, question or decision." };
    if (!ev.meta.observation_id) {
      return { ok: false, reason: "This item predates the observation layer, so there is nothing to link." };
    }
    return { ok: true, mode: "link", from: ev.id, to: hub.id, roles: rolesFor(hub) };
  }
  // hub ↔ hub: the thread is the parent; otherwise the drop target is.
  if (a.kind === "thread" && b.kind !== "thread") {
    return { ok: true, mode: "parent", from: b.id, to: a.id, roles: [{ role: "parent", label: "File under" }] };
  }
  return { ok: true, mode: "parent", from: a.id, to: b.id, roles: [{ role: "parent", label: "File under" }] };
}
