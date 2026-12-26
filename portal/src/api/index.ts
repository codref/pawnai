// Single PortalApi instance for the app: the HTTP client, or the in-browser
// mock when the build sets VITE_PAWN_MOCK=1, or the recorded website demo when
// it sets VITE_PAWN_SEED=demo.

import { HttpApi } from "./client";
import type { PortalApi } from "./types";

let current: PortalApi | null = null;

/** The recorded demo on the website (demo.ts): no server, no token. */
export const DEMO_ENABLED = import.meta.env.VITE_PAWN_SEED === "demo";
export const MOCK_ENABLED = DEMO_ENABLED || import.meta.env.VITE_PAWN_MOCK === "1";

export async function initApi(token: () => string, onUnauthorized: () => void): Promise<PortalApi> {
  if (import.meta.env.VITE_PAWN_SEED === "demo") {
    const { installDemo } = await import("./demo");
    await installDemo();
    current = new HttpApi(() => "", onUnauthorized);
  } else if (import.meta.env.VITE_PAWN_MOCK === "1") {
    const { MockApi } = await import("./mock");
    const mock = new MockApi();
    (window as unknown as { pawnMock: unknown }).pawnMock = mock;
    current = mock;
  } else {
    current = new HttpApi(token, onUnauthorized);
  }
  return current;
}

export function api(): PortalApi {
  if (!current) throw new Error("Portal API used before initApi()");
  return current;
}

export * from "./types";
