// Mock drops (VITE_PAWN_MOCK=1): create, nest, and a fake background proposal
// that shows up a moment after a drop, so the accept/reject ghost can be tried.
import { HttpError, type Drop, type DropCreate, type DropPatch, type DropReceipt, type DropsTimeline } from "./types";

const short = () => Math.random().toString(16).slice(2, 12);

function localDay(iso: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function addDay(day: string, n: number): string {
  const d = new Date(`${day}T12:00:00`);
  d.setDate(d.getDate() + n);
  return localDay(d.toISOString());
}

export class MockDrops {
  private rows = new Map<string, Drop>();

  constructor() {
    const t = (h: number, m: number) => {
      const d = new Date();
      d.setHours(h, m, 0, 0);
      return d.toISOString();
    };
    const thread = this.row({ kind: "thread", title: "Kitchen renovation", status: "nested", captured_at: t(8, 0) });
    const a = this.row({ text: "Kitchen: pick tiles before Friday", thread_id: thread.id, status: "nested", captured_at: t(8, 40) });
    this.row({
      text: "Ask the contractor for three quotes, not two",
      thread_id: thread.id,
      parent_id: a.id,
      status: "nested",
      source: "voice",
      device: "phone",
      captured_at: t(9, 5),
    });
    this.row({ text: "Idea: weekly review could start from yesterday's drops", captured_at: t(10, 15), pinned: true });
    const inHours = (h: number) => new Date(Date.now() + h * 3600_000).toISOString();
    this.row({
      text: "chiamare Anna per il preventivo",
      source: "voice",
      device: "desk",
      captured_at: t(11, 0),
      remind_at: inHours(2),
      remind_state: "pending",
      when_text: "tra qualche ora",
    });
  }

  private row(p: Partial<Drop>): Drop {
    const row: Drop = {
      id: `d-${short()}`,
      kind: "drop",
      note_key: null,
      source: "portal",
      device: null,
      title: "",
      text: null,
      thread_id: null,
      parent_id: null,
      status: "raw",
      proposal: null,
      extract: false,
      pinned: false,
      captured_at: new Date().toISOString(),
      ...p,
    };
    if (row.kind === "drop") row.note_key = `Pawn/Drops/${localDay(row.captured_at)}/${row.id}.md`;
    this.rows.set(row.id, row);
    return row;
  }

  private need(id: string): Drop {
    const row = this.rows.get(id);
    if (!row) throw new HttpError(404, "drop not found");
    return row;
  }

  list(day: string, days: number, reminders = false): DropsTimeline {
    const last = addDay(day, Math.max(1, days) - 1);
    const drops = [...this.rows.values()]
      .filter((r) => r.kind === "drop" && localDay(r.captured_at) >= day && localDay(r.captured_at) <= last)
      .sort((a, b) => (a.captured_at ?? "").localeCompare(b.captured_at ?? ""));
    const ids = new Set(drops.map((d) => d.thread_id).filter(Boolean));
    const threads = [...this.rows.values()].filter((r) => r.kind === "thread" && ids.has(r.id));
    const out: DropsTimeline = {
      date: day,
      days,
      drops: drops.map((d) => ({ ...d })),
      threads: threads.map((t) => ({ ...t })),
    };
    if (reminders) {
      const since = new Date(Date.now() - 86400_000).toISOString();
      out.reminders = [...this.rows.values()]
        .filter(
          (r) =>
            r.remind_at &&
            (r.remind_state === "pending" ||
              r.remind_state === "failed" ||
              (r.remind_state === "fired" && (r.fired_at ?? "") >= since)),
        )
        .sort((a, b) => (a.remind_at ?? "").localeCompare(b.remind_at ?? ""))
        .map((r) => ({ ...r }));
    }
    return out;
  }

  done(id: string): Drop {
    const row = this.need(id);
    if (!row.remind_at) throw new HttpError(409, "this drop is not a reminder");
    row.remind_state = "done";
    return { ...row };
  }

  snooze(id: string, body: { minutes?: number; remind_at?: string }): Drop {
    const row = this.need(id);
    const at = body.remind_at ? new Date(body.remind_at) : new Date(Date.now() + (body.minutes ?? 60) * 60_000);
    if (Number.isNaN(at.getTime()) || at.getTime() <= Date.now()) throw new HttpError(400, "snooze time must be in the future");
    Object.assign(row, { remind_at: at.toISOString(), remind_state: "pending", fired_at: null, remind_guess: false });
    return { ...row };
  }

  create(body: DropCreate): DropReceipt {
    const text = body.text.replace(/^\s*!task\b[:\s]*/i, "").trim();
    if (!text) throw new HttpError(422, "A drop needs some text.");
    const at = body.remind_at ? new Date(body.remind_at) : body.when !== undefined ? new Date(Date.now() + 3 * 3600_000) : null;
    const row = this.row({
      text,
      extract: Boolean(body.extract) || /^\s*!task\b/i.test(body.text),
      ...(at ? { remind_at: at.toISOString(), remind_state: "pending" as const, when_text: body.when ?? null } : {}),
    });
    setTimeout(() => this.propose(row.id), 1200);
    return { id: row.id, note_key: row.note_key ?? "", status: "raw", duplicate: false, remind_at: row.remind_at ?? null };
  }

  /** Fake background model: attach to the first thread, or start a new one. */
  private propose(id: string): void {
    const row = this.rows.get(id);
    if (!row || row.status !== "raw") return;
    const thread = [...this.rows.values()].find((r) => r.kind === "thread");
    row.status = "proposed";
    row.proposal = thread
      ? { action: "attach", thread_id: thread.id, title: thread.title, confidence: 0.72 }
      : { action: "new_thread", title: (row.text ?? "").slice(0, 40), confidence: 0.55 };
  }

  patch(id: string, body: DropPatch): Drop {
    const row = this.need(id);
    if (body.title !== undefined) row.title = body.title;
    if ("thread_id" in body) {
      if (body.thread_id === "new") {
        row.thread_id = this.row({ kind: "thread", title: row.title || "Thread", status: "nested" }).id;
      } else {
        row.thread_id = body.thread_id ?? null;
      }
      if (row.thread_id) row.status = "nested";
    }
    if ("parent_id" in body) {
      if (body.parent_id === id) throw new HttpError(400, "a drop cannot be its own parent");
      row.parent_id = body.parent_id ?? null;
    }
    if (body.pinned !== undefined) row.pinned = body.pinned;
    if (body.extract !== undefined) row.extract = body.extract;
    if ("remind_at" in body) {
      row.remind_at = body.remind_at ? new Date(body.remind_at).toISOString() : null;
      row.remind_state = body.remind_at ? "pending" : null;
      row.fired_at = null;
    }
    return { ...row };
  }

  accept(id: string): Drop {
    const row = this.need(id);
    const p = row.proposal;
    if (row.status !== "proposed" || !p) throw new HttpError(409, "no proposal to accept");
    const fields: DropPatch = {};
    if (p.title) fields.title = p.title;
    if (p.action === "attach" && p.thread_id) fields.thread_id = p.thread_id;
    else if (p.action === "new_thread") fields.thread_id = "new";
    this.patch(id, fields);
    row.proposal = null;
    row.status = row.thread_id ? "nested" : "raw";
    return { ...row };
  }

  reject(id: string): Drop {
    const row = this.need(id);
    row.proposal = null;
    row.status = "raw";
    return { ...row };
  }

  remove(id: string): { deleted: string } {
    const row = this.need(id);
    for (const r of this.rows.values()) {
      if (row.kind === "thread" && r.thread_id === id) {
        r.thread_id = null;
        r.parent_id = null;
        r.status = "raw";
      } else if (r.parent_id === id) r.parent_id = row.parent_id;
    }
    this.rows.delete(id);
    return { deleted: id };
  }
}
