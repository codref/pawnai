// Case view (docs/plans/BOARDS_V2.md, phase 2): the board as a case file.
//
// One question on top, its claims (candidate answers) as columns, and the
// evidence beside the claim it bears on, on its FOR or AGAINST side. Claims
// are ranked the way analysis of competing hypotheses does it: by how much
// evidence goes against them, not by how much supports them. Each side shows
// its strongest few facts (diagnosticity × corroboration) and folds the rest.
//
// Pure functions over the board graph, so the layout is tested without a DOM.
import type { BrainEdge, BrainGraph, BrainNode } from "@/api";

export type Side = "for" | "against" | "resolves" | "context";
export const SIDES: Side[] = ["for", "against", "resolves", "context"];

/** A string's role as a side of a claim. */
export function sideOf(role: string): Side {
  if (role === "evidence_for") return "for";
  if (role === "evidence_against" || role === "contradicts") return "against";
  if (role === "resolves") return "resolves";
  return "context";
}

/** Cards that count as evidence (claims and the question are subjects). */
export const EVIDENCE_KINDS = new Set<BrainNode["kind"]>(["item", "scrap", "wire", "note", "web", "article"]);
/** Connection cards: drawn on the Web view only. */
const LINK_ONLY = new Set<BrainNode["kind"]>(["person", "session"]);
const GONE = new Set(["dismissed", "expired", "muted"]);

export interface CaseLink {
  claim: string;
  side: Side;
  edge: BrainEdge;
}

export interface CaseFact {
  node: BrainNode;
  /** Where it is drawn: the claim (or the question) and the side. */
  side: Side;
  why: string | null;
  edge: BrainEdge;
  /** 1 + restatements folded under it. */
  weight: number;
  /** How well it tells the claims apart (0.5 none, 1 some, 1.5 splits them). */
  diag: number;
  score: number;
  /** The other claims it bears on (drawn as chips, its cross-claim strings). */
  cross: CaseLink[];
}

export interface CaseColumn {
  claim: BrainNode;
  sides: Record<Side, CaseFact[]>;
  /** Weighted evidence for and against (corroboration counts). */
  forWeight: number;
  againstWeight: number;
  facts: number;
}

export type Rating = "for" | "against" | "resolves" | "context";

export interface MatrixRow {
  fact: BrainNode;
  cells: Record<string, Rating | undefined>;
  diag: number;
  weight: number;
}

export interface CaseLayout {
  question: BrainNode | null;
  /** Ranked: least contradicted first, claims without evidence last. */
  claims: CaseColumn[];
  /** The claim the evidence favours, when one does. */
  leading: string | null;
  /** Evidence on the question itself, not on a claim. */
  onQuestion: CaseFact[];
  /** Evidence on the board that is not tied to the question or a claim yet. */
  unsorted: BrainNode[];
  /** Other subjects on the board (threads, decisions…). */
  context: BrainNode[];
  matrix: MatrixRow[];
}

function weightOf(n: BrainNode): number {
  return 1 + (n.meta?.stack?.length ?? 0);
}

const SIDE_ORDER: Record<Side, number> = { against: 0, for: 1, resolves: 2, context: 3 };

/**
 * How diagnostic a fact is, from its ratings across the claims: evidence that
 * fits every claim the same way tells them apart no better than none.
 */
export function diagnosticity(ratings: Rating[], claimCount: number): number {
  const fits = ratings.filter((r) => r === "for" || r === "resolves").length;
  const against = ratings.filter((r) => r === "against").length;
  if (claimCount <= 1) return 1;
  if (fits > 0 && against > 0) return 1.5;
  if (fits + against >= claimCount) return 0.5;
  return 1;
}

function emptySides(): Record<Side, CaseFact[]> {
  return { for: [], against: [], resolves: [], context: [] };
}

export function caseLayout(graph: BrainGraph): CaseLayout {
  const nodes = new Map(graph.nodes.map((n) => [n.id, n]));
  const subjectId = graph.meta?.subject_id;
  const qid = subjectId ? `subject:${subjectId}` : null;
  const question = qid ? (nodes.get(qid) ?? null) : null;

  const children = new Set(
    graph.edges.filter((e) => e.role === "parent" && qid && e.to === qid).map((e) => e.from),
  );
  const claims = graph.nodes.filter(
    (n) => n.kind === "hypothesis" && !GONE.has(n.status) && (!qid || children.has(n.id)),
  );
  const claimIds = new Set(claims.map((c) => c.id));

  // Every string between a piece of evidence and a claim (or the question).
  const links = new Map<string, CaseLink[]>();
  const onQ = new Map<string, BrainEdge>();
  for (const e of graph.edges) {
    for (const [ev, subj] of [
      [e.from, e.to],
      [e.to, e.from],
    ]) {
      const n = nodes.get(ev);
      if (!n || !EVIDENCE_KINDS.has(n.kind)) continue;
      if (claimIds.has(subj)) {
        const list = links.get(ev) ?? [];
        if (!list.some((l) => l.claim === subj)) list.push({ claim: subj, side: sideOf(e.role), edge: e });
        links.set(ev, list);
      } else if (qid && subj === qid && !onQ.has(ev)) onQ.set(ev, e);
    }
  }

  const claimOrder = new Map(claims.map((c, i) => [c.id, i]));
  const columns = new Map<string, CaseColumn>(
    claims.map((c) => [c.id, { claim: c, sides: emptySides(), forWeight: 0, againstWeight: 0, facts: 0 }]),
  );
  const matrix: MatrixRow[] = [];
  for (const [id, list] of links) {
    const n = nodes.get(id)!;
    const weight = weightOf(n);
    const diag = diagnosticity(
      list.map((l) => l.side),
      claims.length,
    );
    const cells: Record<string, Rating | undefined> = {};
    for (const l of list) {
      cells[l.claim] = l.side;
      const col = columns.get(l.claim)!;
      if (l.side === "for" || l.side === "resolves") col.forWeight += weight;
      else if (l.side === "against") col.againstWeight += weight;
    }
    matrix.push({ fact: n, cells, diag, weight });
    // Drawn once: beside the claim its strongest string goes to.
    const [primary, ...rest] = [...list].sort(
      (a, b) =>
        (b.edge.score ?? 0) - (a.edge.score ?? 0) ||
        SIDE_ORDER[a.side] - SIDE_ORDER[b.side] ||
        (claimOrder.get(a.claim) ?? 0) - (claimOrder.get(b.claim) ?? 0),
    );
    const col = columns.get(primary.claim)!;
    col.facts += 1;
    col.sides[primary.side].push({
      node: n,
      side: primary.side,
      why: primary.edge.why ?? (n.meta?.why as string | null | undefined) ?? null,
      edge: primary.edge,
      weight,
      diag,
      score: diag * weight,
      cross: rest,
    });
  }
  for (const col of columns.values()) {
    for (const side of SIDES) col.sides[side].sort(byScore);
  }

  const ranked = [...columns.values()].sort(
    (a, b) =>
      Number(b.forWeight + b.againstWeight > 0) - Number(a.forWeight + a.againstWeight > 0) ||
      a.againstWeight - b.againstWeight ||
      b.forWeight - a.forWeight ||
      (claimOrder.get(a.claim.id) ?? 0) - (claimOrder.get(b.claim.id) ?? 0),
  );
  const leading = leader(ranked);

  const onQuestion: CaseFact[] = [];
  for (const [id, e] of onQ) {
    if (links.has(id)) continue;
    const n = nodes.get(id)!;
    const weight = weightOf(n);
    onQuestion.push({
      node: n,
      side: sideOf(e.role),
      why: e.why ?? (n.meta?.why as string | null | undefined) ?? null,
      edge: e,
      weight,
      diag: 1,
      score: weight,
      cross: [],
    });
  }
  onQuestion.sort(byScore);

  const unsorted = graph.nodes.filter((n) => EVIDENCE_KINDS.has(n.kind) && !links.has(n.id) && !onQ.has(n.id));
  const context = graph.nodes.filter(
    (n) =>
      !EVIDENCE_KINDS.has(n.kind) &&
      !LINK_ONLY.has(n.kind) &&
      n.id !== qid &&
      !claimIds.has(n.id) &&
      !GONE.has(n.status),
  );
  matrix.sort((a, b) => b.diag - a.diag || b.weight - a.weight || a.fact.title.localeCompare(b.fact.title));
  return { question, claims: ranked, leading, onQuestion, unsorted, context, matrix };
}

function byScore(a: CaseFact, b: CaseFact): number {
  return b.score - a.score || a.node.title.localeCompare(b.node.title);
}

/** The first claim leads only when the evidence actually sets it apart. */
function leader(ranked: CaseColumn[]): string | null {
  const [first, second] = ranked;
  if (!first || first.forWeight + first.againstWeight === 0) return null;
  if (!second || second.forWeight + second.againstWeight === 0) return first.forWeight > 0 ? first.claim.id : null;
  if (first.againstWeight < second.againstWeight) return first.claim.id;
  if (first.againstWeight === second.againstWeight && first.forWeight > second.forWeight) return first.claim.id;
  return null;
}

/** The first *limit* facts, and how many fold under "+N more". */
export function fold<T>(list: T[], limit: number, open: boolean): { shown: T[]; more: number } {
  if (open || list.length <= limit) return { shown: list, more: 0 };
  return { shown: list.slice(0, limit), more: list.length - limit };
}

const SINCE_WORDS: Record<string, [string, string]> = {
  link: ["string tied by Pawn", "strings tied by Pawn"],
  hunch: ["new hunch", "new hunches"],
  drop: ["card dropped in the tray", "cards dropped in the tray"],
  place: ["card placed by Pawn", "cards placed by Pawn"],
  discard: ["card discarded by Pawn", "cards discarded by Pawn"],
  night_note: ["night note", "night notes"],
  claim_add: ["claim added", "claims added"],
  proposal_accept: ["proposal accepted", "proposals accepted"],
  merge: ["restatement merged", "restatements merged"],
  rate: ["rating by Pawn", "ratings by Pawn"],
  claim_retire: ["claim retired", "claims retired"],
  page_read: ["web page read", "web pages read"],
  page_refused: ["page skipped (Sources)", "pages skipped (Sources)"],
  split: ["question split off", "questions split off"],
};
/** Bookkeeping rows that say nothing on their own. */
const SINCE_SKIP = new Set(["verdict", "shift_report", "shift_undo"]);

/**
 * "Since you last looked": new facts and claims on the board, then what Pawn
 * and the lens did (from the activity log), most telling first.
 */
export function sinceParts(graph: BrainGraph): string[] {
  const fresh = graph.nodes.filter((n) => n.meta?.new && !n.proposed);
  const facts = fresh.filter((n) => EVIDENCE_KINDS.has(n.kind)).length;
  const claims = graph.nodes.filter((n) => n.meta?.new && n.kind === "hypothesis").length;
  const out: string[] = [];
  if (facts) out.push(`+${facts} fact${facts > 1 ? "s" : ""}`);
  if (claims) out.push(`+${claims} claim${claims > 1 ? "s" : ""}`);
  const since = graph.meta?.since ?? {};
  for (const [action, count] of Object.entries(since).sort((a, b) => b[1] - a[1])) {
    if (!count || SINCE_SKIP.has(action)) continue;
    const words = SINCE_WORDS[action];
    if (action === "hunch" && claims) continue; // already counted as new claims
    out.push(words ? `${count} ${count > 1 ? words[1] : words[0]}` : `${count} × ${action.replace(/_/g, " ")}`);
  }
  return out;
}
