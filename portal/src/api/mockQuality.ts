// Mock of the quality loop: two seeded faults, plus whatever gets flagged.
import type {
  AnswerFlag,
  FlagReason,
  QualityHit,
  QualityIssue,
  QualityIssueDetail,
  QualityStatus,
} from "./types";

const ago = (min: number): string => new Date(Date.now() - min * 60_000).toISOString();
const BAD = '{"name"""note_read","args":{"path":"Pawn/Library/2026-12-26 Everyone is building.md"}}';

function issue(id: string, check: string, title: string, over: Partial<QualityIssue> = {}): QualityIssue {
  return {
    id,
    code: `F-${id.slice(0, 4).toUpperCase()}`,
    chat_id: `sys-${id}`,
    check,
    title,
    status: "open",
    count: 1,
    models: ["ollama@gemma4:26b"],
    regressed: false,
    unseen: true,
    first_seen: ago(1),
    last_seen: ago(1),
    ...over,
  };
}

const LABELS: Record<FlagReason, string> = {
  broken: "Broken output",
  wrong: "Wrong answer",
  undone: "Didn't do it",
  tool: "Wrong tool",
  other: "Bad answer",
};

export class MockQuality {
  private issues: QualityIssue[] = [
    issue("3a9c51d07b22", "tool_syntax", "Tool call shown as the answer", {
      count: 4,
      models: ["ollama@neutrino-2:latest", "ollama@bonsai-2:27b"],
      first_seen: ago(60 * 70),
      last_seen: ago(12),
    }),
    issue("c07e88124f10", "empty", "Empty answer (pulse)", {
      count: 9,
      unseen: false,
      regressed: true,
      first_seen: ago(60 * 24 * 9),
      last_seen: ago(140),
    }),
  ];
  private hits = new Map<string, QualityHit[]>([
    [
      "3a9c51d07b22",
      [
        {
          run_id: "r1",
          message_id: null,
          reason: "broken",
          note: "It printed JSON instead of a memo",
          flagged: true,
          at: ago(12),
          source_chat: null,
          turn: {
            run_id: "r1",
            source: "portal",
            model: "ollama@neutrino-2:latest",
            skill: "library",
            prompt: "create a memo -- I want to write an article about this, I have an opinion",
            answer: BAD,
            stopped: null,
            error: null,
            steps: [
              { kind: "rejected", raw: "<tool_call>{broken", nudge: "Your reply had a JSON tool call, but no command." },
              { kind: "action", raw: "```run\nnote_search --query building\n```", calls: [{ tool: "note_search", input: "--query building", output: "3 notes", returncode: 0 }] },
              { kind: "final", raw: BAD },
            ],
            info: { pawn: "9d1e0eb", sallm: "3b4b31f" },
            created_at: ago(12),
          },
        },
      ],
    ],
  ]);
  private marks = new Map<string, AnswerFlag>();

  private find(id: string): QualityIssue {
    const found = this.issues.find((i) => i.id === id);
    if (!found) throw new Error("This issue no longer exists");
    return found;
  }

  mark(messageId: string): AnswerFlag | null {
    return this.marks.get(messageId) ?? null;
  }

  list(): { data: QualityIssue[]; unseen: number } {
    const data = [...this.issues].sort((a, b) => (b.last_seen ?? "").localeCompare(a.last_seen ?? ""));
    return { data: data.map((i) => ({ ...i })), unseen: data.filter((i) => i.unseen).length };
  }

  detail(id: string): QualityIssueDetail {
    return { ...this.find(id), hits: this.hits.get(id) ?? [] };
  }

  open(id: string): QualityIssue {
    const it = this.find(id);
    it.unseen = false;
    return it;
  }

  status(id: string, status: QualityStatus): QualityIssue {
    const it = this.open(id);
    it.status = status;
    return { ...it };
  }

  merge(id: string, into: string): QualityIssue {
    const src = this.find(id);
    const dst = this.find(into);
    dst.count += src.count;
    dst.models = [...new Set([...dst.models, ...src.models])];
    this.hits.set(into, [...(this.hits.get(into) ?? []), ...(this.hits.get(id) ?? [])]);
    this.issues = this.issues.filter((i) => i.id !== id);
    return { ...dst };
  }

  flag(messageId: string, chat: { id: string; title: string }, reason: FlagReason | null, note: string | null): AnswerFlag {
    const title = `${reason ? LABELS[reason] : "Flagged answer"}${note ? `: ${note}` : ""}`;
    let mark = this.marks.get(messageId);
    if (!mark) {
      const id = Math.random().toString(16).slice(2, 14).padEnd(12, "0");
      this.issues.push(issue(id, "user", title));
      mark = { issue_id: id, chat_id: `sys-${id}`, by_user: true, reason, note };
      this.marks.set(messageId, mark);
    }
    Object.assign(mark, { reason, note });
    this.find(mark.issue_id).title = title;
    this.hits.set(mark.issue_id, [
      { run_id: null, message_id: messageId, reason, note, flagged: true, at: ago(0), turn: null, source_chat: chat },
    ]);
    return { ...mark };
  }

  unflag(messageId: string): null {
    const mark = this.marks.get(messageId);
    if (mark) this.issues = this.issues.filter((i) => i.id !== mark.issue_id);
    this.marks.delete(messageId);
    return null;
  }
}
