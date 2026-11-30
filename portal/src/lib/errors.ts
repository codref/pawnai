import { Notify } from "quasar";
import { HttpError } from "@/api/types";

export function errorText(e: unknown): string {
  if (e instanceof HttpError) return e.detail || e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

/** Show a failed request as a toast. Returns the message. */
export function notifyError(e: unknown, prefix = ""): string {
  const msg = (prefix ? `${prefix}: ` : "") + errorText(e);
  Notify.create({ type: "negative", message: msg, position: "bottom-right", timeout: 5000 });
  return msg;
}

export function isAbort(e: unknown): boolean {
  return e instanceof DOMException && e.name === "AbortError";
}
