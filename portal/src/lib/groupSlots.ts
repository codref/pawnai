import { shallowReactive } from "vue";

// Body element of each mounted tab group. Workspace teleports panels into
// these *elements* (not `#id` selectors): when a group view remounts (e.g. a
// single group becomes part of a split) the new element replaces the old one
// here, the Teleport target changes, and Vue moves the panel instead of
// leaving it in the detached old element.
export const groupSlots = shallowReactive(new Map<string, HTMLElement>());

export function registerSlot(groupId: string, el: HTMLElement | null, prev: HTMLElement | null): void {
  if (el) groupSlots.set(groupId, el);
  else if (prev && groupSlots.get(groupId) === prev) groupSlots.delete(groupId);
}
