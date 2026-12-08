// Rename, move to trash (with Undo), restore and delete-forever for diarization
// sessions. Shared by the Sessions list and the session tab.

import { Dialog, Notify } from "quasar";
import { api } from "@/api";
import { notifyError } from "@/lib/errors";

/** Days until *iso*, rounded up; null when unknown. */
export function daysUntil(iso: string | null | undefined, now = Date.now()): number | null {
  if (!iso) return null;
  const at = Date.parse(iso);
  if (Number.isNaN(at)) return null;
  return Math.max(0, Math.ceil((at - now) / 86_400_000));
}

/** "purged in 3 days" / "purged today". */
export function purgeLabel(iso: string | null | undefined, now = Date.now()): string {
  const days = daysUntil(iso, now);
  if (days === null) return "";
  if (days === 0) return "deleted for good on the next pass";
  return `deleted for good in ${days} day${days === 1 ? "" : "s"}`;
}

/** Ask for a new title. Resolves true when the title changed. */
export function renameSessionDialog(id: string, current: string, autoTitle?: string | null): Promise<boolean> {
  return new Promise((resolve) => {
    Dialog.create({
      title: "Rename session",
      message: autoTitle && autoTitle !== current ? `Automatic title: ${autoTitle}. Leave blank to use it.` : "Leave blank to use the automatic title.",
      prompt: { model: current === id ? "" : current, type: "text", isValid: (v: string) => v.length <= 200 },
      cancel: true,
    })
      .onOk(async (next: string) => {
        try {
          await api().renameSession(id, next.trim() || null);
          resolve(true);
        } catch (e) {
          notifyError(e, "Rename failed");
          resolve(false);
        }
      })
      .onCancel(() => resolve(false));
  });
}

/** Restore one session from the trash. */
export async function restoreSession(id: string, after?: () => void): Promise<boolean> {
  try {
    await api().restoreSession(id);
    after?.();
    return true;
  } catch (e) {
    notifyError(e, "Restore failed");
    return false;
  }
}

/** Move sessions to the trash and offer Undo. *after* runs after trash and after undo. */
export async function trashSessions(ids: string[], label: string, after?: () => void): Promise<boolean> {
  if (!ids.length) return false;
  try {
    const res = ids.length === 1 ? { trashed: [(await api().trashSession(ids[0])).session_id] } : await api().trashSessions(ids);
    const done = res.trashed;
    after?.();
    Notify.create({
      message: done.length === 1 ? `Moved “${label}” to the trash.` : `Moved ${done.length} sessions to the trash.`,
      position: "bottom-right",
      timeout: 8000,
      actions: [
        {
          label: "Undo",
          color: "primary",
          handler: () => {
            void Promise.all(done.map((id) => api().restoreSession(id)))
              .then(() => after?.())
              .catch((e) => notifyError(e, "Undo failed"));
          },
        },
      ],
    });
    return done.length > 0;
  } catch (e) {
    notifyError(e, "Could not move to the trash");
    return false;
  }
}

/** Confirm by typing the session id, then delete for good. */
export function purgeSessionDialog(id: string, title: string): Promise<boolean> {
  return new Promise((resolve) => {
    Dialog.create({
      title: "Delete forever",
      message:
        `“${title}” will be deleted for good: transcript, analyses, items, the vault transcript note and the audio. ` +
        `This cannot be undone. Type the session id <b>${escapeHtml(id)}</b> to confirm.`,
      html: true,
      prompt: { model: "", type: "text", isValid: (v: string) => v.trim() === id },
      ok: { label: "Delete forever", color: "negative", flat: true },
      cancel: true,
    })
      .onOk(async (typed: string) => {
        try {
          const res = await api().purgeSession(id, typed.trim());
          if (res.errors?.length) {
            Notify.create({ type: "warning", message: `Deleted, with warnings: ${res.errors.join("; ")}`, position: "bottom-right" });
          } else {
            Notify.create({ message: `Deleted “${title}” for good.`, position: "bottom-right" });
          }
          resolve(true);
        } catch (e) {
          notifyError(e, "Delete failed");
          resolve(false);
        }
      })
      .onCancel(() => resolve(false));
  });
}

/** Confirm, then purge every trashed session. */
export function emptyTrashDialog(count: number): Promise<boolean> {
  return new Promise((resolve) => {
    Dialog.create({
      title: "Empty trash",
      message: `Delete ${count} session${count === 1 ? "" : "s"} for good? This cannot be undone.`,
      ok: { label: "Empty trash", color: "negative", flat: true },
      cancel: true,
    })
      .onOk(async () => {
        try {
          const res = await api().emptySessionTrash();
          Notify.create({ message: `Deleted ${res.purged.length} session(s) for good.`, position: "bottom-right" });
          resolve(true);
        } catch (e) {
          notifyError(e, "Empty trash failed");
          resolve(false);
        }
      })
      .onCancel(() => resolve(false));
  });
}

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] ?? c);
}
