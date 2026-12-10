// Mock skills (VITE_PAWN_MOCK=1): built-in modes, two user skills (one
// waiting for approval) and the templates, for Settings → Skills and the
// composer's slash menu.
import {
  HttpError,
  type SkillAutonomy,
  type SkillBody,
  type SkillProposal,
  type SkillRow,
  type SkillsPayload,
  type SlashPayload,
  type DemoCommand,
  type DemoCommandView,
  type RecordedStep,
  type RecordedUse,
  type WorkflowAction,
  type WorkflowBody,
  type WorkflowDraft,
  type WorkflowMark,
  type WorkflowRow,
  type WorkflowSlot,
} from "./types";

/** A canned Watch me recording (the shape contracts/browse/demonstrate/ has). */
const MOCK_RECORDED: Omit<RecordedStep, "use">[] = [
  { kind: "click", selector: '[data-tid="search-box"]', role: "button", name: "Search" },
  { kind: "fill", selector: 'input[aria-label="Search"]', value: "Marco" },
  { kind: "click", selector: '[data-tid="people-result"]', role: "button", name: "Marco Rossi" },
  { kind: "navigate", url: "https://teams.example.com/v2/chat/19:abc" },
  { kind: "fill", selector: '[data-tid="ckeditor"]', value: "the deck is ready", submitted: true },
];

const hash = (s: string) => {
  let h = 0;
  for (let i = 0; i < s.length; i += 1) h = (h * 31 + s.charCodeAt(i)) | 0;
  return (h >>> 0).toString(16).padStart(8, "0").repeat(8);
};

const TOOLS = [
  "sessions_list", "session_transcript", "session_analyze", "people_show", "planner_day",
  "note_read", "note_write", "note_search", "knowledge_search", "browser_open", "browser_read",
  "browser_act", "browser_close", "library_search",
].map((name) => ({ name, summary: `${name.replace(/_/g, " ")} (mock)` }));

const BUILTIN: [string, string, string[] | null][] = [
  ["converse", "Default chat and general requests.", null],
  ["sessions", "List, inspect, summarize diarization sessions.", ["sessions_list", "session_transcript"]],
  ["notes", "Save or update a prose vault note.", ["note_read", "note_write"]],
  ["browse", "Using the web: open, read, extract, watch.", ["browser_open", "browser_read", "browser_act"]],
  ["library", "Saved articles and audio.", ["library_search"]],
];

export class MockSkills {
  private user = new Map<string, SkillRow>();
  private builtinOff = new Set<string>();
  private builtinManual = new Set<string>();
  private proposals = new Map<string, SkillProposal>();
  private workflows = new Map<string, WorkflowRow>([
    [
      "teams-send-message",
      {
        slug: "teams-send-message",
        path: "Pawn/Recipes/teams-send-message.md",
        name: "Send a Teams message",
        status: "approved",
        sha256: hash("teams"),
        start_url: "https://teams.microsoft.com/v2/",
        origins: ["teams.microsoft.com"],
        read_only: false,
        params: [
          { name: "recipient", description: "Colleague's name as Teams shows it", required: true, example: "Marco Rossi" },
          { name: "text", description: "The message", required: true },
        ],
        slots: {
          message: { selector: "div[role=textbox][data-tid=ckeditor]", role: "write", method: "fill" },
          sent: { selector: "div[data-tid=chat-pane-message]", role: "read", mode: "last" },
        },
        run: [{ write: "message", from: "text", submit: true }, { read: "sent", new: true }],
        steps: "Open the chat with the recipient, type the text, press Enter.",
        script: "await page.getByPlaceholder('Search').fill(params.recipient);\nawait page.keyboard.press('Enter');\nreturn { opened: params.recipient };",
        acts: true,
        autonomy: "confirm",
        runs_on: "server",
        approved_at: new Date(Date.now() - 86_400_000).toISOString(),
        last_run_at: null,
      },
    ],
    [
      "copilot-ask",
      {
        slug: "copilot-ask",
        path: "Pawn/Recipes/copilot-ask.md",
        name: "Ask the office copilot",
        status: "needs_approval",
        sha256: hash("copilot"),
        start_url: "https://m365.cloud.microsoft/chat",
        origins: ["m365.cloud.microsoft"],
        read_only: false,
        params: [{ name: "question", description: "What to ask", required: true, example: "Summarise my week" }],
        slots: {
          input: { selector: "textarea#m365-chat-editor", role: "write", method: "type" },
          answer: { selector: "div[data-testid=copilot-message]", role: "read", mode: "stable" },
        },
        run: [{ write: "input", from: "question", submit: true }, { read: "answer", new: true }],
        steps: "",
        script: "",
        acts: true,
        autonomy: "confirm",
        runs_on: "",
        approved_at: null,
        last_run_at: null,
      },
    ],
  ]);
  private actions = new Map<string, WorkflowAction>();
  private commands = new Map<string, { at: number; op: string; role?: string; url: string }>();

  constructor() {
    this.put(
      {
        name: "standup",
        title: "Daily standup",
        description: "Prepare the user's standup update from planner, sessions and notes.",
        instructions: "## Instructions\nWrite Yesterday / Today / Blockers from planner_day and sessions_list.",
        tools: ["planner_day", "sessions_list", "knowledge_search"],
        slash: "/standup",
        voice: true,
      },
      "template",
      true,
    );
    const instructions = "## Instructions\n1. session_transcript for the session.\n2. List user-facing changes.\n3. note_write the release notes under Pawn/Releases/.";
    this.proposals.set("release_notes", {
      slug: "release_notes",
      title: "Release notes",
      description: "Turn merged work from a meeting into release notes.",
      instructions,
      tools: ["session_transcript", "note_write"],
      workflows: [],
      slash: "/relnotes",
      auto_select: true,
      autonomy: "confirm",
      voice: false,
      sha256: hash(instructions),
      errors: [],
      commands: ["/release_notes", "/relnotes"],
      draft: "Pawn/Skills/Proposals/release_notes.md",
      change: false,
      diff: ["--- live", "+++ proposed", "@@ -0,0 +1,6 @@", ...instructions.split("\n").map((l) => "+" + l)].join("\n"),
      item_id: "mock-skill-item",
    });
  }

  proposal(slug: string): SkillProposal {
    const p = this.proposals.get(slug);
    if (!p) throw new HttpError(404, "no proposal");
    return p;
  }

  approveProposal(slug: string, sha256: string): SkillRow {
    const p = this.proposal(slug);
    if (p.sha256 !== sha256) throw new HttpError(409, "the proposal changed since you reviewed it");
    this.proposals.delete(slug);
    return this.put({ name: slug, title: p.title, description: p.description, instructions: p.instructions, tools: p.tools, slash: p.slash }, "agent", true);
  }

  rejectProposal(slug: string): { slug: string; rejected: boolean } {
    return { slug, rejected: this.proposals.delete(slug) };
  }

  private put(body: SkillBody, origin: SkillRow["origin"], approve: boolean): SkillRow {
    const slug = body.name.toLowerCase().replace(/[^a-z0-9_]+/g, "_");
    const sha = hash(JSON.stringify([body.instructions, body.tools, body.slash, body.autonomy, body.description]));
    const prev = this.user.get(slug);
    const row: SkillRow = {
      slug,
      kind: "user",
      origin: prev?.origin ?? origin,
      title: body.title || slug,
      description: body.description,
      tools: body.tools,
      instructions: body.instructions,
      slash: body.slash ?? "",
      workflows: body.workflows ?? [],
      autonomy: body.autonomy ?? "confirm",
      requested_autonomy: body.autonomy ?? "confirm",
      voice: !!body.voice,
      auto_select: body.auto_select ?? true,
      path: `Pawn/Skills/${slug}.md`,
      sha256: sha,
      sha256_approved: approve ? sha : (prev?.sha256_approved ?? ""),
      approved_at: approve ? new Date().toISOString() : (prev?.approved_at ?? null),
      enabled: approve ? (body.enabled ?? true) : (prev?.enabled ?? false),
      status: "active",
      errors: [],
      commands: [`/${slug}`, ...(body.slash && body.slash !== `/${slug}` ? [body.slash] : [])],
    };
    row.status = !row.sha256_approved ? "needs_approval" : row.sha256_approved !== sha ? "changed" : row.enabled ? "active" : "disabled";
    this.user.set(slug, row);
    return row;
  }

  list(): SkillsPayload {
    return {
      dir: "Pawn/Skills",
      user: [...this.user.values()],
      proposals: [...this.proposals.values()],
      workflows: [...this.workflows.values()],
      builtin: BUILTIN.map(([slug, description, tools]) => ({
        slug,
        kind: "builtin",
        origin: "builtin",
        title: slug[0].toUpperCase() + slug.slice(1),
        description,
        tools,
        instructions: `Active skill: ${slug}.`,
        status: this.builtinOff.has(slug) ? "disabled" : "active",
        enabled: !this.builtinOff.has(slug),
        auto_select: !this.builtinManual.has(slug),
        locked: slug === "converse",
        commands: [],
      })),
      tools: TOOLS,
      templates: [
        { id: "standup", title: "Daily standup", description: "Yesterday / today / blockers.", slash: "/standup", tools: ["planner_day"], workflows: [] },
        { id: "follow_up", title: "Meeting follow-up", description: "Draft a follow-up for a meeting.", slash: "/followup", tools: ["session_transcript"], workflows: [] },
      ],
    };
  }

  private flow(slug: string): WorkflowRow {
    const row = this.workflows.get(slug);
    if (!row) throw new HttpError(404, `workflow ${slug} not found`);
    return row;
  }

  approveWorkflow(slug: string, sha256: string): WorkflowRow {
    const row = this.flow(slug);
    if (sha256 !== row.sha256) throw new HttpError(409, "the workflow changed since you opened it");
    Object.assign(row, { status: "approved", approved_at: new Date().toISOString() });
    return row;
  }

  patchWorkflow(slug: string, body: { autonomy?: SkillAutonomy; runs_on?: string; approved?: false }): WorkflowRow {
    const row = this.flow(slug);
    if (body.autonomy) row.autonomy = body.autonomy;
    if (body.runs_on !== undefined) row.runs_on = body.runs_on;
    if (body.approved === false) Object.assign(row, { status: "needs_approval", approved_at: null });
    return row;
  }

  /** A pending action for the mock chat to show. */
  queueAction(slug = "teams-send-message", text = "the deck is ready"): WorkflowAction {
    const id = Math.random().toString(16).slice(2, 18);
    const action: WorkflowAction = {
      id,
      workflow: slug,
      op: "run",
      status: "awaiting_approval",
      summary: `Run ${this.flow(slug).name}: send text into message (recipient='Marco Rossi', text='${text}')`,
      args: { params: { recipient: "Marco Rossi", text } },
      result: null,
      error: null,
      device: "server",
      tab: null,
      conversation: null,
      item_id: null,
      created_at: new Date().toISOString(),
      finished_at: null,
    };
    this.actions.set(id, action);
    return action;
  }

  getAction(id: string): WorkflowAction {
    const a = this.actions.get(id);
    if (!a) throw new HttpError(404, `no workflow action ${id}`);
    return a;
  }

  resolveAction(id: string, verb: "approve" | "reject"): WorkflowAction {
    const a = this.getAction(id);
    if (a.status !== "awaiting_approval") throw new HttpError(409, `this action is already ${a.status}`);
    Object.assign(a, {
      status: verb === "approve" ? "ok" : "rejected",
      finished_at: new Date().toISOString(),
      result: verb === "approve" ? { steps: [{ write: "message", submit: true }, { read: "sent", count: 12, text: a.args.params && (a.args.params as Record<string, string>).text }] } : null,
    });
    return a;
  }

  // ── Watch me (mock: a recording finishes after 4 s, a pick after 1.5 s) ──

  startCommand(op: string, url: string, role?: string): DemoCommand {
    const id = Math.random().toString(16).slice(2, 18);
    this.commands.set(id, { at: Date.now(), op, role, url });
    return { command_id: id, device: "server", device_id: "mock-server" };
  }

  command(id: string): DemoCommandView {
    const c = this.commands.get(id);
    if (!c) throw new HttpError(404, "no such recording");
    const age = Date.now() - c.at;
    const args = { op: c.op, role: c.role };
    if (c.op === "record") {
      if (age < 600) return { id, status: "pending", args, result: null };
      if (age < 4000) return { id, status: "delivered", args, result: { phase: "recording", tab: "11", url: c.url } };
      return {
        id,
        status: "ok",
        args,
        result: { phase: "done", tab: "11", url: c.url, started_url: c.url, steps: MOCK_RECORDED, summary: "clicked Search\ntyped Marco\nclicked Marco Rossi\ntyped the deck is ready" },
      };
    }
    if (c.op === "pick") {
      if (age < 1500) return { id, status: "delivered", args, result: { phase: "picking", tab: "11" } };
      const sel: Record<string, string> = { write: '[data-tid="ckeditor"]', read: 'div[data-tid="chat-pane-message"]', click: 'button[name="send"]', ready: '[data-tid="chat-title"]' };
      const s = sel[c.role ?? "read"];
      return { id, status: "ok", args, result: { tab: "11", pick: { selector: s, group: s, group_count: c.role === "read" ? 12 : 1, tag: "div", text: "Sample text", use_selector: s } } };
    }
    return { id, status: "ok", args, result: { tab: "11" } };
  }

  draft(body: { url?: string; name?: string; uses?: RecordedUse[]; param_names?: Record<number, string>; marks?: WorkflowMark[] }): WorkflowDraft {
    const defaults: RecordedUse[] = ["setup", "setup", "setup", "setup", "write"];
    const uses = body.uses?.length === MOCK_RECORDED.length ? body.uses : defaults;
    const names = body.param_names ?? {};
    const recorded: RecordedStep[] = MOCK_RECORDED.map((s, i) => {
      const param = s.kind === "fill" && uses[i] !== "skip" && uses[i] !== "click" ? names[i] || (uses[i] === "write" ? "text" : "search") : undefined;
      return { ...s, use: uses[i], ...(param ? { param } : {}) };
    });
    const params = recorded.filter((r) => r.param).map((r) => ({ name: r.param as string, description: "", required: true, example: r.value }));
    const slots: Record<string, WorkflowSlot> = {};
    const run: Record<string, string | boolean>[] = [];
    const write = recorded.find((r) => r.use === "write" && r.param);
    if (write) {
      slots.message = { selector: write.selector as string, role: "write" };
      run.push({ write: "message", from: write.param as string, submit: true });
    }
    for (const m of body.marks ?? []) {
      slots[m.name] = { selector: m.selector, role: m.role, ...(m.role === "read" ? { mode: m.mode ?? "last" } : {}) };
      if (m.role === "read") run.push({ read: m.name, new: !!write });
      if (m.role === "ready") run.unshift({ wait: m.name });
    }
    const setup = recorded
      .filter((r) => r.use === "setup" && r.kind !== "navigate")
      .map((r) => (r.kind === "fill" ? `await page.locator(${JSON.stringify(r.selector)}).fill(params.${r.param});` : `await page.locator(${JSON.stringify(r.selector)}).click();  // ${r.name ?? ""}`));
    return {
      body: {
        name: body.name || "Teams message",
        start_url: body.url || "https://teams.example.com/v2/",
        origins: ["teams.example.com"],
        script: ["// Recorded with Watch me (mock).", ...setup, "return { ready: true };"].join("\n"),
        params,
        slots,
        run,
        steps: "clicked Search\ntyped Marco\nclicked Marco Rossi",
      },
      recorded,
    };
  }

  saveWorkflow(slug: string | null, body: WorkflowBody): WorkflowRow {
    const id = slug ?? body.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    if (!slug && this.workflows.has(id)) throw new HttpError(409, `a recipe or workflow '${id}' already exists`);
    const sha = hash(JSON.stringify(body));
    const prev = this.workflows.get(id);
    const row: WorkflowRow = {
      slug: id,
      path: `Pawn/Recipes/${id}.md`,
      name: body.name,
      status: body.approve ? "approved" : prev?.status === "approved" ? "changed" : "needs_approval",
      sha256: sha,
      start_url: body.start_url,
      origins: body.origins,
      read_only: false,
      params: body.params,
      slots: body.slots,
      run: body.run,
      steps: body.steps,
      script: body.script,
      acts: body.run.some((s) => !!s.click || (!!s.write && !!s.submit)),
      autonomy: prev?.autonomy ?? "confirm",
      runs_on: body.runs_on ?? prev?.runs_on ?? "",
      approved_at: body.approve ? new Date().toISOString() : prev?.approved_at ?? null,
      last_run_at: prev?.last_run_at ?? null,
    };
    this.workflows.set(id, row);
    return row;
  }

  deleteWorkflow(slug: string): { deleted: string } {
    this.flow(slug);
    this.workflows.delete(slug);
    return { deleted: slug };
  }

  dryRun(slug: string): WorkflowAction & { text: string } {
    const row = this.flow(slug);
    const counts = Object.keys(row.slots ?? {}).map((k) => `${k}: 1`).join(", ");
    return {
      id: "dry",
      workflow: slug,
      op: "run",
      status: "ok",
      summary: `Run ${row.name}`,
      args: {},
      result: { dry_run: true },
      error: null,
      device: "server",
      tab: "11",
      conversation: null,
      item_id: null,
      created_at: new Date().toISOString(),
      finished_at: new Date().toISOString(),
      text: `run on ${slug} OK (tab 11).\nDry run: nothing was written.\nSlots found on the page (matches): ${counts}.`,
    };
  }

  skillFor(slug: string, body: { slash?: string; title?: string; description?: string }): SkillRow {
    const row = this.flow(slug);
    const name = slug.replace(/-/g, "_");
    return this.create({
      name,
      title: body.title || row.name || slug,
      description: body.description || `${row.name} in the browser.`,
      instructions: `## Instructions\nUse the browser workflow \`${slug}\`.`,
      tools: [],
      workflows: [slug],
      slash: body.slash || "/" + name.replace(/_/g, ""),
      auto_select: true,
      autonomy: "confirm",
      voice: false,
    });
  }

  create(body: SkillBody): SkillRow {
    if (this.user.has(body.name)) throw new HttpError(409, "skill already exists");
    return this.put(body, "user", body.approve ?? true);
  }

  update(slug: string, body: SkillBody): SkillRow {
    if (!this.user.has(slug)) throw new HttpError(404, "not found");
    return this.put({ ...body, name: slug }, "user", body.approve ?? true);
  }

  patch(slug: string, body: { enabled?: boolean; auto_select?: boolean | null; autonomy?: SkillAutonomy }): SkillRow {
    const row = this.user.get(slug);
    if (!row) {
      if (body.enabled === false) this.builtinOff.add(slug);
      if (body.enabled === true) this.builtinOff.delete(slug);
      if (body.auto_select === false) this.builtinManual.add(slug);
      if (body.auto_select === true) this.builtinManual.delete(slug);
      return this.list().builtin.find((b) => b.slug === slug)!;
    }
    if (body.enabled !== undefined) row.enabled = body.enabled;
    if (body.auto_select !== undefined && body.auto_select !== null) row.auto_select = body.auto_select;
    if (body.autonomy) {
      if (body.autonomy === "auto" && row.requested_autonomy !== "auto") throw new HttpError(422, "the skill note asks for confirm");
      row.autonomy = body.autonomy;
    }
    if (row.status === "active" || row.status === "disabled") row.status = row.enabled ? "active" : "disabled";
    return row;
  }

  approve(slug: string, sha256: string): SkillRow {
    const row = this.user.get(slug);
    if (!row) throw new HttpError(404, "not found");
    if (row.sha256 !== sha256) throw new HttpError(409, "the note changed since you reviewed it");
    Object.assign(row, { sha256_approved: sha256, approved_at: new Date().toISOString(), enabled: true, status: "active" });
    return row;
  }

  remove(slug: string): { deleted: string } {
    this.user.delete(slug);
    return { deleted: slug };
  }

  install(id: string): SkillRow {
    const t = this.list().templates.find((x) => x.id === id);
    if (!t) throw new HttpError(404, "template not found");
    return this.put({ name: id, title: t.title, description: t.description, instructions: `## Instructions\n${t.description}`, tools: t.tools, slash: t.slash }, "template", true);
  }

  slash(): SlashPayload {
    return {
      builtin: [
        { command: "/idea", usage: "/idea <one line>", help: "Write an idea note (no model turn)." },
        { command: "/research", usage: "/research <question or URL>", help: "Background web read with a cited brief." },
        { command: "/goal", usage: "/goal <line>", help: "Add an active goal thread." },
        { command: "/skills", usage: "/skills", help: "List your skills." },
        { command: "/reset", usage: "/reset", help: "Clear this conversation." },
      ],
      skills: [...this.user.values()]
        .filter((r) => r.status === "active")
        .map((r) => ({ command: r.commands[r.commands.length - 1], aliases: r.commands.slice(0, -1), usage: `${r.commands[r.commands.length - 1]} <request>`, help: `${r.title}: ${r.description}`, skill: r.slug })),
    };
  }
}
