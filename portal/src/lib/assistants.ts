// Pure helpers for the Assistants tab (presence, labels, config snippets).
import type { AssistantCommand, AssistantSummary, PresenceState } from "@/api";
import { parseIso } from "@/lib/time";

export type PresenceLevel = PresenceState | "offline";

/** What the dot next to an assistant shows. A stale report counts as offline. */
export function presenceLevel(
  a: Pick<AssistantSummary, "presence" | "presence_at" | "last_seen">,
  freshSeconds = 600,
  now: number = Date.now(),
): PresenceLevel {
  const at = parseIso(a.presence_at);
  if (!Number.isNaN(at) && now - at <= freshSeconds * 1000) {
    const state = a.presence?.state;
    return state === "active" || state === "idle" || state === "away" ? state : "active";
  }
  // No fresh presence: a device that talked to the server recently is idle.
  const seen = parseIso(a.last_seen);
  if (!Number.isNaN(seen) && now - seen <= freshSeconds * 1000) return "idle";
  return "offline";
}

export const PRESENCE_LABEL: Record<PresenceLevel, string> = {
  active: "Active",
  idle: "Idle",
  away: "Away",
  offline: "Offline",
};

export const TOOL_LABEL: Record<string, string> = {
  location_now: "Location",
  status_now: "Status",
  sms_send: "Send SMS",
  notify: "Notify",
  speak: "Speak",
  timer_set: "Timer",
  access_approve: "Approve access",
};

export const CATEGORY_LABEL: Record<string, string> = {
  call: "Calls",
  sms: "SMS",
  notification: "Notifications",
  location: "Location",
  status: "Battery & network",
  trace: "Movement",
  place: "Parking & places",
};

export function toolLabel(tool: string): string {
  return TOOL_LABEL[tool] ?? tool;
}

export function kindIcon(kind: string): string {
  if (kind === "reader") return "menu_book";
  return kind === "desktop" ? "laptop" : "smartphone";
}

/** Presence flags worth a chip (headset, on a call, in a session). */
export function presenceFlags(a: Pick<AssistantSummary, "presence">): string[] {
  const out: string[] = [];
  if (a.presence?.headset) out.push("headset");
  if (a.presence?.on_call) out.push("on a call");
  if (a.presence?.in_session) out.push("in a session");
  return out;
}

/** One-line description of a queued/finished command for the history list. */
export function commandSummary(c: Pick<AssistantCommand, "tool" | "args">): string {
  const a = c.args ?? {};
  if (c.tool === "speak" || c.tool === "notify") return a.text ?? "";
  if (c.tool === "timer_set") {
    const s = Number(a.seconds ?? 0);
    const span = s >= 3600 ? `${Math.round(s / 360) / 10} h` : s >= 60 ? `${Math.round(s / 6) / 10} min` : `${s} s`;
    return a.label ? `${span} · ${a.label}` : span;
  }
  if (c.tool === "sms_send") return `to ${a.to ?? "?"}`;
  if (c.tool === "access_approve") return `${a.requester ?? "?"} for ${a.minutes ?? "?"} min`;
  return "";
}

/** Total clips across labels. */
export function clipTotal(counts: Record<string, number>): number {
  return Object.values(counts).reduce((n, v) => n + v, 0);
}

/** Snippet the user pastes into the Linux assistant after registering it. */
export function linuxConfigSnippet(serverUrl: string, deviceId: string, token: string): string {
  return [
    "# ~/.local/state/pawn-assistant/device.json is written by:",
    `pawn-assistant device register --server ${serverUrl} --device-id ${deviceId} --device-token ${token}`,
    "",
    "# or in pawn-assistant.yaml:",
    "device:",
    "  enabled: true",
    `  server_url: ${serverUrl}`,
    `  device_id: ${deviceId}`,
    `  device_token: ${token}`,
  ].join("\n");
}
