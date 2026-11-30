// Geometry helpers for the center workspace (floating windows are positioned
// relative to it).

export function workspaceEl(): HTMLElement | null {
  return document.querySelector<HTMLElement>(".workspace");
}

/** Convert viewport coordinates to workspace-relative ones. */
export function toWorkspace(clientX: number, clientY: number): { x: number; y: number } {
  const r = workspaceEl()?.getBoundingClientRect();
  if (!r) return { x: clientX, y: clientY };
  return { x: Math.max(0, clientX - r.left), y: Math.max(0, clientY - r.top) };
}
