// Source saves (docs/plans/SOURCES.md): what a running `source_save` job is
// doing, for the source card's progress bar.
import type { Job } from "@/api";

export interface SaveProgress {
  /** Short line under the card: "downloading 64 of 157 MB". */
  label: string;
  /** 0..1 when known (downloads with a size), else null (indeterminate). */
  fraction: number | null;
  state: "running" | "done" | "failed";
}

const MB = 1048576;

function mb(n: unknown): number {
  return Math.round(Number(n || 0) / MB);
}

export function saveProgress(job: Pick<Job, "status" | "payload" | "result"> | null): SaveProgress {
  if (!job) return { label: "starting…", fraction: null, state: "running" };
  if (job.status === "done") return { label: "saved", fraction: 1, state: "done" };
  if (job.status === "blocked" || job.status === "deleted") {
    return { label: job.result || "the save failed", fraction: null, state: "failed" };
  }
  const p = (job.payload?.progress ?? {}) as { step?: string; done?: number; total?: number | null };
  switch (p.step) {
    case "downloading": {
      const total = Number(p.total || 0);
      if (total > 0) {
        const fraction = Math.min(1, Number(p.done || 0) / total);
        return { label: `downloading ${mb(p.done)} of ${mb(total)} MB`, fraction, state: "running" };
      }
      return { label: p.done ? `downloading · ${mb(p.done)} MB` : "downloading…", fraction: null, state: "running" };
    }
    case "extras":
      return { label: "fetching chapters and transcript…", fraction: 1, state: "running" };
    case "storing":
      return { label: "storing in the library…", fraction: 1, state: "running" };
    case "enriching":
      return { label: "tagging and summarising…", fraction: 1, state: "running" };
    case "resolving":
      return { label: "finding the episode…", fraction: null, state: "running" };
    default:
      return { label: job.status === "queued" ? "queued…" : "starting…", fraction: null, state: "running" };
  }
}

/** A chapter or position stamp: `2:26`, `1:00:17`. */
export function stamp(seconds: number | null | undefined): string {
  const s = Math.max(0, Math.round(seconds ?? 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

/** An episode's length: `3 h 48 min`, `42 min`. */
export function lengthLabel(seconds: number | null | undefined): string {
  const m = Math.round((seconds ?? 0) / 60);
  if (!m) return "";
  return m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min` : `${m} min`;
}
