// Brainmap board registry and per-kind card metadata. A board id picks the
// backend builder (`/v1/portal/brainmaps/{board}`) plus what is shown here,
// so a new board is one entry, not new rendering code.
import type { BoardKind, BrainGraph, BrainGraphMeta, BrainKind, BrainNode } from "@/api";
import { canTie, type TieVerdict } from "./rules";

export interface KindMeta {
  label: string;
  /** Push-pin and accent colour (a CSS colour; the board is always cyberpunk). */
  pin: string;
  w: number;
  h: number;
  stamp?: string;
}

export const KIND_META: Record<BrainKind, KindMeta> = {
  item: { label: "Lead", pin: "#ff3b5c", w: 230, h: 128 },
  thread: { label: "Thread", pin: "#5ce1ff", w: 270, h: 156, stamp: "DOSSIER" },
  question: { label: "Question", pin: "#ffd23f", w: 230, h: 136, stamp: "?" },
  decision: { label: "Decision", pin: "#3dffb0", w: 240, h: 146, stamp: "DECIDED" },
  commitment: { label: "Commitment", pin: "#b98cff", w: 230, h: 132, stamp: "IOU" },
  prediction: { label: "Prediction", pin: "#ff9e3d", w: 230, h: 132, stamp: "CALL" },
  hypothesis: { label: "Hunch", pin: "#ff4d9a", w: 250, h: 150, stamp: "HUNCH" },
  person: { label: "Person", pin: "#e8e8e8", w: 136, h: 158 },
  session: { label: "Tape", pin: "#8fa3b8", w: 190, h: 92 },
  scrap: { label: "Evidence", pin: "#ff3b5c", w: 190, h: 96 },
  note: { label: "Note", pin: "#f4f1de", w: 230, h: 132, stamp: "NOTE" },
  wire: { label: "Wire", pin: "#3dfff0", w: 240, h: 112, stamp: "WIRE" },
  web: { label: "Web", pin: "#7ab8ff", w: 240, h: 120, stamp: "WEB" },
  article: { label: "Article", pin: "#c9a3ff", w: 240, h: 124, stamp: "LIBRARY" },
};

export function kindMeta(kind: string): KindMeta {
  return KIND_META[kind as BrainKind] ?? KIND_META.item;
}

export interface LegendEntry {
  className: string;
  label: string;
}

export interface BoardDef {
  id: string;
  title: string;
  subtitle: string;
  defaultKinds: BrainKind[];
  legend: LegendEntry[];
  emptyText: string;
  tieRule: (graph: BrainGraph, a: BrainNode, b: BrainNode) => TieVerdict;
}

const ALL_KINDS = Object.keys(KIND_META) as BrainKind[];

export const BOARDS: Record<string, BoardDef> = {
  items: {
    id: "items",
    title: "Leads",
    subtitle: "Open items and the web around them",
    defaultKinds: ALL_KINDS,
    legend: [
      { className: "by-user", label: "You tied it" },
      { className: "by-pawn", label: "Pawn tied it" },
      { className: "by-goal", label: "Goal thread" },
      { className: "role-evidence_against", label: "Against" },
      { className: "role-contradicts", label: "Contradiction" },
      { className: "ghost", label: "Pawn suggests" },
    ],
    emptyText: "No open leads. When meetings are processed, their items get pinned here.",
    tieRule: canTie,
  },
};

const USER_LEGEND: LegendEntry[] = [
  { className: "by-user", label: "You tied it" },
  { className: "by-pawn", label: "Pawn tied it" },
  { className: "role-evidence_against", label: "Against" },
  { className: "ghost", label: "Pawn suggests" },
  { className: "new", label: "New since you looked" },
];

/** What each kind of user board says about itself. */
export const BOARD_KINDS: Record<Exclude<BoardKind, "items">, Omit<BoardDef, "id" | "title">> = {
  manual: {
    subtitle: "A corkboard of what you pinned",
    defaultKinds: ALL_KINDS,
    legend: USER_LEGEND,
    emptyText: "Nothing pinned yet. Pin cards from another board, or ask the board chat to propose some.",
    tieRule: canTie,
  },
  lens: {
    subtitle: "A saved query that keeps itself up to date",
    defaultKinds: ALL_KINDS,
    legend: USER_LEGEND,
    emptyText: "Nothing matches this lens yet. Edit the query, or pin cards by hand.",
    tieRule: canTie,
  },
  question: {
    subtitle: "A question Pawn works on overnight",
    defaultKinds: ALL_KINDS,
    legend: USER_LEGEND,
    emptyText: "No evidence yet. The night shift looks for it; meetings that touch the question add to it.",
    tieRule: canTie,
  },
};

export function boardDef(id: string, meta?: BrainGraphMeta | null): BoardDef {
  if (BOARDS[id]) return BOARDS[id];
  const kind = meta?.kind && meta.kind !== "items" ? meta.kind : "manual";
  return { ...BOARD_KINDS[kind], id, title: meta?.title || "Board" };
}

export const KIND_FILTERS: { kind: BrainKind; label: string }[] = ALL_KINDS.map((kind) => ({
  kind,
  label: KIND_META[kind].label,
}));
