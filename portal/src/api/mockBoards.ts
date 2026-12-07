// Mock user boards (VITE_PAWN_MOCK=1): CRUD, pins, note cards and proposals
// over the mock emergence web. A board's graph is the items-board graph cut
// down to its pins (plus one hop of strings), like the server's manual board.
import {
  HttpError,
  type Board,
  type BoardCreate,
  type BoardLogEntry,
  type BoardPatch,
  type BoardProposal,
  type BoardRead,
  type BoardShift,
  type BoardSources,
  type BoardWall,
  type BrainGraph,
  type BrainNode,
  type TrayCard,
} from "./types";

const iso = () => new Date().toISOString();
const short = () => Math.random().toString(16).slice(2, 12);

type MockEntry = { ref: string; state: TrayCard["state"]; why: string | null; added_by: string; at: string };

export class MockBoards {
  private boards = new Map<string, Board>();
  private proposals = new Map<string, BoardProposal>();
  /** The ledger: board → entries; and the activity log, newest last. */
  private entries = new Map<string, MockEntry[]>();
  private log: BoardLogEntry[] = [];
  /** Question boards: the question's title and its claims (hypotheses). */
  private questions = new Map<string, string>();
  private claims = new Map<string, BrainNode[]>();
  private shifts: BoardShift[] = [];
  /** Pages the mock shifts "read", and saved articles a shift brought in. */
  private reads: BoardRead[] = [];
  private articles = new Map<string, BrainNode>([
    [
      "lib:mock1",
      {
        id: "lib:mock1",
        kind: "article",
        title: "Why platform migrations slip: a field guide",
        body: "Freezes slip when one person carries the review load.",
        quote: "Freezes slip when one person carries the review load.",
        status: "live",
        origin: "library",
        proposed: false,
        meta: { url: "https://eng.example.com/migrations", host: "eng.example.com", source_kind: "library", at: "2026-11-02" },
        actions: ["pin", "remove"],
      },
    ],
  ]);

  constructor(private readonly base: () => BrainGraph) {
    const now = iso();
    const seed = this.base();
    const pins = seed.nodes.filter((n) => n.kind === "thread").slice(0, 2).map((n) => n.id);
    this.boards.set("b-mockvendor", {
      name: "b-mockvendor",
      title: "Vendor renewal risk",
      kind: "manual",
      spec: {},
      pins,
      hidden: [],
      notes: [],
      folder_id: null,
      tags: ["work"],
      pinned: false,
      archived: false,
      chat_id: null,
      subject_id: null,
      state: "draft",
      seen_at: new Date(Date.now() - 86_400_000).toISOString(),
      created_at: now,
      updated_at: now,
    });
    this.entries.set(
      "b-mockvendor",
      pins.map((ref) => ({ ref, state: "placed", why: null, added_by: "user", at: now })),
    );
    // Something waiting in the tray, as if a lens or a drop had put it there.
    const waiting = seed.nodes.filter((n) => n.kind === "item").slice(0, 3);
    for (const n of waiting) this.setState("b-mockvendor", n.id, "tray", { actor: "pawn", why: "matched the lens “renewal”" });

    // A question board with claims, for the Case and Matrix views.
    const evidence = seed.nodes.filter((n) => n.kind === "item" || n.kind === "scrap").slice(0, 8).map((n) => n.id);
    this.boards.set("b-mockcase", {
      name: "b-mockcase",
      title: "Will the platform migration slip?",
      kind: "question",
      spec: {},
      pins: evidence,
      hidden: [],
      notes: [],
      folder_id: null,
      tags: ["work"],
      pinned: false,
      archived: false,
      chat_id: null,
      subject_id: "mockq-case",
      state: "open",
      view: "case",
      seen_at: new Date(Date.now() - 3 * 86_400_000).toISOString(),
      created_at: now,
      updated_at: now,
    });
    this.entries.set(
      "b-mockcase",
      evidence.map((ref) => ({ ref, state: "placed", why: null, added_by: "user", at: now })),
    );
    this.questions.set("b-mockcase", "Will the platform migration slip past Q2?");
    for (const t of ["The API freeze slips because Mira is overloaded", "The vendor contract is the real blocker", "It ships on time: the risk is overstated"])
      this.addClaim("b-mockcase", t);
    this.addLog("b-mockcase", "link", { actor: "pawn", target_ref: evidence[0], why: "night shift" });
    // One card on both boards: the case wall ties them with a string.
    if (evidence[1]) this.ledger("b-mockvendor").push({ ref: evidence[1], state: "placed", why: null, added_by: "user", at: now });
  }

  // ── ledger ──────────────────────────────────────────────────────────────

  private ledger(name: string): MockEntry[] {
    if (!this.entries.has(name)) this.entries.set(name, []);
    return this.entries.get(name)!;
  }

  /** Board as the API returns it: pins / tray / hidden from the ledger. */
  private out(b: Board): Board {
    const rows = b.kind === "items" ? [] : this.ledger(b.name);
    const of = (st: string) => rows.filter((e) => e.state === st).map((e) => e.ref);
    const tray = of("tray");
    return { ...b, pins: of("placed"), tray, tray_count: tray.length, hidden: of("discarded"), state: b.state ?? (b.kind === "question" ? "open" : "draft") };
  }

  private setState(
    name: string,
    ref: string,
    state: TrayCard["state"],
    o: {
      actor?: string;
      why?: string | null;
      action?: string;
      keepPlaced?: boolean;
      keepDiscarded?: boolean;
      shiftId?: string;
    } = {},
  ): boolean {
    const rows = this.ledger(name);
    const row = rows.find((e) => e.ref === ref);
    const before = row ? { state: row.state, why: row.why, added_by: row.added_by } : null;
    if (row && (row.state === state || (o.keepPlaced && row.state === "placed") || (o.keepDiscarded && row.state === "discarded"))) return false;
    const now = iso();
    if (row) {
      row.state = state;
      row.why = o.why ?? (state === "tray" ? null : row.why);
      row.at = now;
    } else rows.push({ ref, state, why: o.why ?? null, added_by: o.actor ?? "user", at: now });
    const after = rows.find((e) => e.ref === ref)!;
    this.addLog(name, o.action ?? { tray: "drop", placed: "place", discarded: "discard" }[state], {
      actor: o.actor ?? "user",
      target_ref: ref,
      before,
      after: { state: after.state, why: after.why, added_by: after.added_by },
      why: o.why ?? null,
      shift_id: o.shiftId ?? null,
    });
    return true;
  }

  private addLog(name: string, action: string, f: Partial<BoardLogEntry>): BoardLogEntry {
    const e: BoardLogEntry = {
      id: short(),
      board: name,
      shift_id: null,
      at: iso(),
      actor: "user",
      action,
      target_ref: null,
      before: null,
      after: null,
      why: null,
      evidence_refs: [],
      url: null,
      undone_at: null,
      undone_by: null,
      undoable: ["drop", "place", "discard", "remove", "restore", "sources"].includes(action),
      ...f,
    };
    this.log.push(e);
    return e;
  }

  sort(name: string, ids: string[], to: "place" | "discard" | "tray", why?: string): Board {
    const b = this.get(name);
    const state = ({ place: "placed", discard: "discarded", tray: "tray" } as const)[to];
    if (!state) throw new HttpError(400, "to must be place, discard or tray");
    for (const id of ids) this.setState(name, id, state, { why: why ?? null, action: to === "tray" ? "restore" : undefined });
    b.updated_at = iso();
    return this.out(b);
  }

  tray(name: string, state: "tray" | "discarded", resolve: (id: string) => BrainNode | null): { cards: TrayCard[] } {
    this.get(name);
    const cards = this.ledger(name)
      .filter((e) => e.state === state)
      .sort((a, b) => b.at.localeCompare(a.at))
      .map((e) => ({ ref: e.ref, state: e.state, why: e.why, added_by: e.added_by, created_at: e.at, decided_at: state === "tray" ? null : e.at, node: this.webNode(e.ref) ?? resolve(e.ref) }));
    return { cards };
  }

  logList(name: string, limit = 100): { entries: BoardLogEntry[] } {
    this.get(name);
    return { entries: this.log.filter((e) => e.board === name).slice(-limit).reverse().map((e) => ({ ...e })) };
  }

  undo(name: string, id: string): { receipt: string; entry: BoardLogEntry } {
    const e = this.log.find((x) => x.id === id && x.board === name);
    if (!e) throw new HttpError(404, "No such action on this board.");
    if (e.undone_at) throw new HttpError(409, "Already undone.");
    if (!e.undoable) throw new HttpError(400, "This one is undone on the board itself (tie or cut the string).");
    const later = this.log.find((x) => x.board === name && x.target_ref === e.target_ref && x.at > e.at && !x.undone_at && x.undoable && x !== e && this.log.indexOf(x) > this.log.indexOf(e));
    if (later) throw new HttpError(409, `The card changed after this (${later.action} by ${later.actor}); undo that first.`);
    if (e.action === "sources") {
      this.get(name).sources = ((e.before as { sources?: BoardSources | null } | null)?.sources ?? null);
      e.undone_at = iso();
      e.undone_by = "user";
      e.undoable = false;
      return { receipt: "Undone: the board's sources are back.", entry: { ...e } };
    }
    const rows = this.ledger(name);
    const before = e.before as { state?: TrayCard["state"]; why?: string | null } | null;
    const i = rows.findIndex((r) => r.ref === e.target_ref);
    if (!before?.state) {
      if (i >= 0) rows.splice(i, 1);
    } else if (i >= 0) {
      rows[i].state = before.state;
      rows[i].why = before.why ?? null;
    }
    e.undone_at = iso();
    e.undone_by = "user";
    e.undoable = false;
    return { receipt: before?.state ? `Undone: back to the ${before.state === "placed" ? "wall" : before.state}.` : "Undone: it is off the board again.", entry: { ...e } };
  }

  private get(name: string): Board {
    const b = this.boards.get(name);
    if (!b) throw new HttpError(404, `no such board '${name}'`);
    return b;
  }

  list(archived = false): Board[] {
    const items: Board = {
      name: "items",
      title: "Items",
      kind: "items",
      spec: {},
      pins: [],
      hidden: [],
      notes: [],
      folder_id: null,
      tags: [],
      pinned: false,
      archived: false,
      chat_id: null,
      subject_id: null,
      seen_at: null,
      created_at: null,
      updated_at: null,
    };
    const rest = [...this.boards.values()]
      .filter((b) => b.archived === archived)
      .sort((a, b) => (b.updated_at ?? "").localeCompare(a.updated_at ?? ""));
    return (archived ? rest : [items, ...rest]).map((b) => this.out(b));
  }

  create(body: BoardCreate): Board {
    const title = (body.title || body.question || "").trim();
    if (!title) throw new HttpError(400, "Name the board.");
    const now = iso();
    const b: Board = {
      name: `b-${short()}`,
      title,
      kind: body.kind ?? "manual",
      spec: body.spec ?? {},
      pins: [],
      hidden: [],
      state: body.kind === "question" ? "open" : "draft",
      notes: [],
      folder_id: body.folder_id ?? null,
      tags: body.tags ?? [],
      pinned: false,
      archived: false,
      chat_id: body.chat_id ?? null,
      subject_id: body.kind === "question" ? `mockq-${short()}` : null,
      seen_at: now,
      created_at: now,
      updated_at: now,
    };
    this.boards.set(b.name, b);
    this.addLog(b.name, "create", { why: `${b.kind} board “${b.title}”` });
    for (const ref of new Set(body.nodes ?? [])) this.setState(b.name, ref, "placed");
    return this.out(b);
  }

  read(name: string): Board {
    return this.out(this.get(name));
  }

  patch(name: string, p: BoardPatch): Board {
    const b = this.get(name);
    if (p.title?.trim()) b.title = p.title.trim();
    if (p.unfile) b.folder_id = null;
    else if (p.folder_id) b.folder_id = p.folder_id;
    if (p.tags) b.tags = p.tags;
    if (p.pinned !== undefined) b.pinned = p.pinned;
    if (p.archived !== undefined) b.archived = p.archived;
    if (p.spec && b.kind === "lens") b.spec = p.spec;
    if (p.view) b.view = p.view;
    if (p.budget) b.budget = Object.keys(p.budget).length ? { ...p.budget } : null;
    if (p.autonomy !== undefined) {
      if (p.autonomy && !["full", "propose", "off"].includes(p.autonomy)) throw new HttpError(400, "autonomy must be one of full, propose, off");
      b.autonomy = p.autonomy || null;
    }
    b.updated_at = iso();
    return this.out(b);
  }

  setQuestion(name: string, question: string): Board {
    const b = this.get(name);
    const text = question.trim().replace(/\s+/g, " ");
    if (!text) throw new Error("Type the question.");
    if (b.kind === "lens") throw new Error("A lens follows its query. Start a question board from its cards instead.");
    if (b.subject_id) {
      this.addLog(name, "question_edit", { target_ref: `subject:${b.subject_id}`, before: { question: this.questions.get(name) ?? b.title }, after: { question: text } });
    } else {
      b.subject_id = `mockq-${short()}`;
      b.kind = "question";
      b.state = "open";
      this.addLog(name, "question_set", { target_ref: `subject:${b.subject_id}`, why: "the board has a question now" });
    }
    this.questions.set(name, text);
    b.updated_at = iso();
    return this.out(b);
  }

  addClaim(name: string, title: string): { claim: BrainNode; board: Board } {
    const b = this.get(name);
    if (!b.subject_id) throw new Error("Set the board's question first: claims answer it.");
    const id = short();
    const claim: BrainNode = {
      id: `subject:${id}`,
      kind: "hypothesis",
      title: title.trim(),
      status: "active",
      origin: "user",
      proposed: false,
      meta: { subject_id: id },
      actions: ["dismiss"],
    };
    this.claims.set(name, [...(this.claims.get(name) ?? []), claim]);
    this.addLog(name, "claim_add", { target_ref: claim.id, after: { title: claim.title } });
    return { claim, board: this.out(b) };
  }

  remove(name: string): { deleted: string } {
    this.get(name);
    this.boards.delete(name);
    this.entries.delete(name);
    this.log = this.log.filter((e) => e.board !== name);
    for (const [id, p] of this.proposals) if (p.board === name) this.proposals.delete(id);
    return { deleted: name };
  }

  pin(name: string, ids: string[], place = false): Board {
    const b = this.get(name);
    for (const id of ids.filter((i) => !i.startsWith("note:") && !i.startsWith("prop:")))
      this.setState(name, id, place ? "placed" : "tray", { keepPlaced: !place });
    b.updated_at = iso();
    return this.out(b);
  }

  unpin(name: string, ids: string[]): Board {
    const b = this.get(name);
    for (const id of ids.filter((i) => i.startsWith("prop:"))) {
      const p = this.proposals.get(id.slice(5));
      if (p) p.status = "rejected";
    }
    b.notes = b.notes.filter((n) => !ids.includes(`note:${n.id}`));
    for (const id of ids.filter((i) => !i.startsWith("note:") && !i.startsWith("prop:")))
      this.setState(name, id, "discarded", { action: "remove", why: "taken off by you" });
    return this.out(b);
  }

  seen(name: string): Board {
    const b = this.get(name);
    b.seen_at = iso();
    return this.out(b);
  }

  setChat(name: string, chatId: string): void {
    this.get(name).chat_id = chatId;
  }

  chatId(name: string): string | null {
    return this.get(name).chat_id;
  }

  propose(name: string, kind: BoardProposal["kind"], payload: Record<string, unknown>, origin = "chat"): BoardProposal {
    const p: BoardProposal = {
      id: short(),
      board: name,
      chat_id: this.get(name).chat_id,
      run_id: null,
      origin,
      kind,
      payload,
      status: "proposed",
      created_at: iso(),
      decided_at: null,
    };
    this.proposals.set(p.id, p);
    return p;
  }

  decide(name: string, id: string, verdict: "accept" | "reject"): { receipt: string; proposal: BoardProposal } {
    const p = this.proposals.get(id);
    if (!p || p.board !== name) throw new HttpError(404, "no such proposal");
    if (p.status !== "proposed") throw new HttpError(409, `Already ${p.status}.`);
    p.status = verdict === "accept" ? "accepted" : "rejected";
    p.decided_at = iso();
    const b = this.get(name);
    if (verdict === "accept") {
      if (p.kind === "card")
        b.notes.push({
          id: p.id,
          title: String(p.payload.title ?? "Note"),
          body: String(p.payload.body ?? ""),
          sources: (p.payload.sources as string[]) ?? [],
          created_at: iso(),
        });
      if (p.kind === "pin") this.setState(name, String(p.payload.node), "placed");
    }
    return { receipt: verdict === "accept" ? "Accepted." : "Burned. Pawn will learn from it.", proposal: { ...p } };
  }

  // ── shifts (the mock sorts the tray and keeps a verdict) ────────────────

  startShift(name: string): BoardShift {
    const b = this.get(name);
    if (b.autonomy === "off") throw new HttpError(409, "Autonomy is off on this board: turn it on to let Pawn work it.");
    const id = short();
    const now = iso();
    const verdictBefore = b.verdict ?? null;
    const stateBefore = b.state ?? "draft";
    let placed = 0;
    for (const e of this.ledger(name).filter((x) => x.state === "tray"))
      if (this.setState(name, e.ref, "placed", { actor: "pawn", why: "sorted by the mock shift", shiftId: id })) placed++;
    const claims = this.claims.get(name) ?? [];
    let pages = 0;
    let webFound = 0;
    if (b.subject_id && b.autonomy !== "propose" && (b.budget?.max_pages ?? 40) > 0) {
      const rules = b.sources ?? { mode: "open", allow: [], deny: [] };
      const host = (u: string) => new URL(u).hostname.replace(/^www\./, "");
      const ok = (u: string) =>
        !rules.deny.some((d) => host(u) === d || host(u).endsWith(`.${d}`)) &&
        (rules.mode !== "allow_only" || rules.allow.some((a) => host(u) === a || host(u).endsWith(`.${a}`)));
      const opened = [
        { url: "https://status.vendor.example.com/sla-2026", title: "Vendor SLA terms 2026", quote: "Renewals need 60 days' notice." },
        { url: "https://forum.spamhub.net/migration", title: "Migration rumours", quote: null },
      ];
      for (const page of opened) {
        pages++;
        const cited = page.quote !== null && ok(page.url) && !this.reads.some((r) => r.board === name && r.url === page.url);
        const r: BoardRead = {
          id: short(),
          board: name,
          shift_id: id,
          url: page.url,
          host: host(page.url),
          title: page.title,
          quote: page.quote,
          why: cited ? "the SLA notice period decides whether the freeze can slip" : null,
          status: cited ? "cited" : ok(page.url) ? "read" : "refused",
          note_key: "Pawn/Reads/2026-12-07 Who signs off the vendor contract.md",
          created_at: now,
        };
        this.reads.push(r);
        this.addLog(name, ok(page.url) ? "page_read" : "page_refused", {
          actor: "pawn",
          target_ref: cited ? `read:${r.id}` : null,
          url: page.url,
          why: cited ? r.why : "read looking into: Who signs off the vendor contract?",
          shift_id: id,
        });
        if (cited && this.setState(name, `read:${r.id}`, "placed", { actor: "pawn", why: r.why, shiftId: id })) webFound++;
      }
      if (!this.ledger(name).some((e) => e.ref === "lib:mock1"))
        this.setState(name, "lib:mock1", "placed", { actor: "pawn", why: "saved article on: Will the platform migration slip past Q2?", shiftId: id });
    }
    if (b.subject_id && claims.length) {
      b.verdict = {
        claim_id: String(claims[0].meta.subject_id),
        leading_title: claims[0].title,
        confidence: "medium",
        summary: "Most of the evidence fits the first claim; nothing on the board goes against it yet.",
        changed: placed ? `${placed} new card(s) from the tray` : "nothing new",
        gaps: ["Who signs off the vendor contract?", "Is Mira's load already rebalanced?"],
        quiet: placed ? 0 : (verdictBefore?.quiet ?? 0) + 1,
        stale: placed ? 0 : (verdictBefore?.stale ?? 0) + 1,
        updated_shift: id,
      };
    } else if (!b.subject_id) {
      b.verdict = {
        themes: [{ name: "Renewal", cards: [] }],
        candidates: [{ question: `Will “${b.title}” go through before the deadline?`, cards: [], coverage: 0.4 }],
        updated_shift: id,
      };
    }
    const v = b.verdict;
    const lines = [`**Shift** (you asked) · done`];
    if (placed) lines.push(`- Sorted ${placed} card(s): ${placed} placed, 0 merged into existing facts, 0 discarded.`);
    if (pages) lines.push(`- Read ${pages} web page(s); ${webFound} became evidence. Brief: [[Pawn/Reads/2026-12-07 Who signs off the vendor contract.md]].`);
    if (v?.leading_title) lines.push(`- Leaning: **${v.leading_title}** (${v.confidence} confidence).`, `- ${v.summary}`);
    if (v?.gaps?.length) lines.push(`- Gaps: ${v.gaps.map((g, i) => `${i + 1}. ${g}`).join(" ")}`);
    for (const c of v?.candidates ?? []) lines.push(`- Could be asking: “${c.question}” (${Math.round(c.coverage * 100)}% of cards)`);
    if (lines.length === 1) lines.push("- Nothing new to sort or weigh.");
    const shift: BoardShift = {
      id,
      board: name,
      trigger: "manual",
      status: "done",
      progress: null,
      job_id: null,
      started_at: now,
      ended_at: iso(),
      budget_used: { llm_calls: 3 },
      stats: { placed, merged: 0, discarded: 0, rated: 0, pages, web_found: webFound },
      report_md: lines.join("\n"),
      verdict_before: verdictBefore,
      verdict_after: b.verdict ?? null,
      state_before: stateBefore,
      state_after: b.state ?? "draft",
      error: null,
    };
    this.shifts.unshift(shift);
    this.addLog(name, "verdict", { actor: "pawn", target_ref: "board", why: v?.changed ?? null, shift_id: id });
    b.updated_at = iso();
    return { ...shift };
  }

  shiftList(name: string, limit = 20): { shifts: BoardShift[]; running: boolean } {
    this.get(name);
    return { shifts: this.shifts.filter((s) => s.board === name).slice(0, limit).map((s) => ({ ...s })), running: false };
  }

  undoShift(name: string, id: string): { undone: number; kept: string[]; shift: BoardShift } {
    const b = this.get(name);
    const shift = this.shifts.find((s) => s.id === id && s.board === name);
    if (!shift) throw new HttpError(404, "No such shift on this board.");
    if (shift.status === "undone") throw new HttpError(409, "This shift is already undone.");
    let undone = 0;
    const kept: string[] = [];
    for (const e of [...this.log].reverse().filter((x) => x.board === name && x.shift_id === id && x.undoable && !x.undone_at)) {
      try {
        this.undo(name, e.id);
        undone++;
      } catch (err) {
        kept.push(`${e.action} ${e.target_ref ?? ""}: ${(err as Error).message}`);
      }
    }
    b.verdict = shift.verdict_before;
    if (shift.state_before) b.state = shift.state_before;
    shift.status = "undone";
    return { undone, kept, shift: { ...shift } };
  }

  reopen(name: string): Board {
    const b = this.get(name);
    if (["concluded", "stalled", "dropped"].includes(b.state ?? "")) {
      this.addLog(name, "reopen", { target_ref: "board", before: { state: b.state }, after: { state: b.subject_id ? "open" : "draft" } });
      b.state = b.subject_id ? "open" : "draft";
    }
    return this.out(b);
  }

  setSources(name: string, src: BoardSources): Board {
    const b = this.get(name);
    const clean = (xs: string[]) => [...new Set(xs.map((x) => x.trim().toLowerCase().replace(/^https?:\/\//, "").replace(/^www\./, "").split("/")[0]).filter((x) => x.includes(".")))];
    const next: BoardSources = { mode: src.mode === "allow_only" ? "allow_only" : "open", allow: clean(src.allow), deny: clean(src.deny) };
    this.addLog(name, "sources", { target_ref: "board", before: { sources: b.sources ?? null }, after: { sources: next } });
    b.sources = next;
    return this.out(b);
  }

  denySource(name: string, site: string): Board {
    const cur = this.get(name).sources ?? { mode: "open", allow: [], deny: [] };
    return this.setSources(name, { ...cur, deny: [...cur.deny, site] });
  }

  allowOnly(name: string): Board {
    const hosts = this.readList(name).hosts;
    if (!hosts.length) throw new HttpError(409, "No web evidence on this board yet: nothing to keep.");
    const cur = this.get(name).sources ?? { mode: "open", allow: [], deny: [] };
    return this.setSources(name, { mode: "allow_only", allow: hosts, deny: cur.deny });
  }

  readList(name: string, shiftId?: string): { reads: BoardRead[]; hosts: string[] } {
    this.get(name);
    const placed = new Set(this.ledger(name).filter((e) => e.state === "placed").map((e) => e.ref));
    const reads = this.reads.filter((r) => r.board === name && (!shiftId || r.shift_id === shiftId));
    const hosts = [...new Set(reads.filter((r) => placed.has(`read:${r.id}`)).map((r) => r.host))];
    return { reads: [...reads].reverse(), hosts };
  }

  /** A web or article card the mock knows (`read:` / `lib:`). */
  webNode(ref: string): BrainNode | null {
    if (ref.startsWith("lib:")) return this.articles.get(ref) ?? null;
    if (!ref.startsWith("read:")) return null;
    const r = this.reads.find((x) => `read:${x.id}` === ref);
    if (!r) return null;
    return {
      id: ref,
      kind: "web",
      title: r.title || r.host,
      body: r.why,
      quote: r.quote,
      status: "live",
      origin: "web",
      proposed: false,
      meta: { url: r.url, host: r.host, note_key: r.note_key, at: r.created_at, source_kind: "web", shift_id: r.shift_id },
      actions: ["pin", "remove"],
    };
  }

  wall(): BoardWall {
    const live = [...this.boards.values()].filter((b) => !b.archived);
    const refs = new Map(live.map((b) => [b.name, new Set(this.ledger(b.name).filter((e) => e.state === "placed").map((e) => e.ref))]));
    const links: BoardWall["links"] = [];
    live.forEach((a, i) =>
      live.slice(i + 1).forEach((b) => {
        const common = [...refs.get(a.name)!].filter((r) => refs.get(b.name)!.has(r));
        if (common.length) links.push({ a: a.name, b: b.name, count: common.length, refs: common.slice(0, 8) });
      }),
    );
    return {
      boards: live.map((b) => {
        const last = this.shifts.find((s) => s.board === b.name);
        return {
          name: b.name,
          title: b.title,
          kind: b.kind,
          state: this.out(b).state ?? "draft",
          autonomy: b.autonomy ?? "full",
          question: b.subject_id ? (this.questions.get(b.name) ?? b.title) : null,
          leading: b.verdict?.leading_title ?? null,
          confidence: b.verdict?.confidence ?? null,
          summary: b.verdict?.summary ?? null,
          ask: b.state === "stalled" ? (b.verdict?.ask ?? null) : null,
          cards: refs.get(b.name)!.size,
          tray_count: this.out(b).tray_count ?? 0,
          last_shift: last ? { status: last.status, trigger: last.trigger, at: last.ended_at } : null,
          updated_at: b.updated_at,
          pinned: b.pinned,
        };
      }),
      links,
      learning: { accept: 14, reject: 3, ranker: { status: "too_few_labels", labels: 17, auc: null, needed: 20 } },
    };
  }

  /** What Pawn (or a lens) did after *seen*, by action. */
  private since(name: string, seen: string): Record<string, number> {
    const out: Record<string, number> = {};
    for (const e of this.log)
      if (e.board === name && e.actor !== "user" && !e.undone_at && seen && e.at > seen) out[e.action] = (out[e.action] ?? 0) + 1;
    return out;
  }

  /** Graph of one user board: pins, their strings, note cards, ghosts. */
  graph(name: string): BrainGraph {
    const b = this.out(this.get(name));
    const base = this.base();
    const byId = new Map(base.nodes.map((n) => [n.id, n]));
    const keep = new Set(b.pins.filter((p) => byId.has(p)));
    // One hop: what the pinned cards are tied to.
    for (const e of base.edges) {
      if (keep.has(e.from) && byId.has(e.to)) keep.add(e.to);
      else if (keep.has(e.to) && byId.has(e.from)) keep.add(e.from);
    }
    for (const h of [...b.hidden, ...(b.tray ?? [])]) keep.delete(h);
    const seen = b.seen_at ?? "";
    const nodes: BrainNode[] = [...keep].map((id) => byId.get(id)!);
    for (const ref of b.pins) {
      const web = this.webNode(ref);
      if (web) {
        nodes.push({ ...web, meta: { ...web.meta } });
        keep.add(ref);
      }
    }
    // A card on other boards' walls says where else it is.
    for (const n of nodes) {
      const also = [...this.boards.values()]
        .filter((o) => o.name !== name && !o.archived && this.ledger(o.name).some((e) => e.ref === n.id && e.state === "placed"))
        .map((o) => ({ name: o.name, title: o.title }));
      if (also.length) n.meta = { ...n.meta, also_on: also };
    }
    for (const n of b.notes) {
      nodes.push({
        id: `note:${n.id}`,
        kind: "note",
        title: n.title,
        body: n.body,
        status: "active",
        proposed: false,
        meta: { note_id: n.id, sources: n.sources, new: (n.created_at ?? "") > seen },
        actions: ["remove"],
      });
    }
    const edges = base.edges.filter((e) => keep.has(e.from) && keep.has(e.to));
    if (b.subject_id) {
      // The question and its claims; the mock spreads the wall's evidence
      // over the claims (for, mostly) as if a shift had sorted it.
      const qid = `subject:${b.subject_id}`;
      nodes.push({
        id: qid,
        kind: "question",
        title: this.questions.get(name) ?? b.title,
        status: "active",
        proposed: false,
        meta: { subject_id: b.subject_id },
        actions: [],
      });
      const claims = this.claims.get(name) ?? [];
      const evidence = nodes.filter((n) => ["item", "scrap", "web", "article"].includes(n.kind));
      claims.forEach((c) => {
        nodes.push({ ...c, meta: { ...c.meta, new: false } });
        edges.push({ id: `parent:${c.id}`, from: c.id, to: qid, role: "parent", by: "user", cuttable: true });
      });
      evidence.forEach((n, j) => {
        if (!claims.length) return;
        const c = claims[j % claims.length];
        const role = j % 4 === 1 ? "evidence_against" : "evidence_for";
        edges.push({ id: `link:mock-${j}`, from: n.id, to: c.id, role, by: "pawn", cuttable: true, why: "sorted by the mock shift" });
      });
    }
    for (const n of b.notes)
      for (const s of n.sources)
        if (keep.has(s))
          edges.push({ id: `notesrc:${n.id}:${s}`, from: `note:${n.id}`, to: s, role: "mentions", by: "user", cuttable: true });
    const open = [...this.proposals.values()].filter((p) => p.board === name && p.status === "proposed");
    const suggestions = base.suggestions.filter((s) => keep.has(s.from) && keep.has(s.to));
    for (const p of open) {
      if (p.kind === "card" || p.kind === "group") {
        nodes.push({
          id: `prop:${p.id}`,
          kind: p.kind === "card" ? "note" : "thread",
          title: String(p.payload.title ?? "Proposal"),
          body: String(p.payload.body ?? "") || null,
          status: "proposed",
          origin: p.origin,
          proposed: true,
          meta: { proposal_id: p.id, reason: p.payload.reason },
          actions: ["accept", "dismiss"],
        });
        const members = ((p.payload.sources ?? p.payload.nodes) as string[] | undefined) ?? [];
        for (const m of members)
          if (keep.has(m))
            edges.push({ id: `propsrc:${p.id}:${m}`, from: `prop:${p.id}`, to: m, role: "mentions", by: "pawn", cuttable: false });
      } else if (p.kind === "pin") {
        const n = byId.get(String(p.payload.node));
        if (n && !keep.has(n.id))
          nodes.push({ ...n, proposed: true, meta: { ...n.meta, proposal_id: p.id }, actions: ["accept", "dismiss"] });
      } else if (p.kind === "string") {
        const from = String(p.payload.from ?? "");
        const to = String(p.payload.to ?? "");
        if (keep.has(from) && keep.has(to))
          suggestions.push({
            id: `prop:${p.id}`,
            from,
            to,
            role: String(p.payload.role ?? "mentions"),
            reason: String(p.payload.reason ?? "Proposed in the board chat"),
            score: null,
            by: p.origin,
          });
      }
    }
    return {
      board: name,
      meta: {
        name,
        title: b.title,
        kind: b.kind,
        chat_id: b.chat_id,
        subject_id: b.subject_id,
        seen_at: b.seen_at,
        spec: b.spec,
        state: b.state,
        tray_count: b.tray_count,
        view: b.view ?? null,
        verdict: b.verdict ?? null,
        autonomy: b.autonomy ?? null,
        since: this.since(name, seen),
      },
      nodes,
      edges,
      suggestions,
      proposals: open,
      emergence_enabled: base.emergence_enabled,
      truncated: false,
    };
  }
}
