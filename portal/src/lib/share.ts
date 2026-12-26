// Which thing the share dialog is about; set from menus, read by ShareDialog.
import { shallowRef } from "vue";
import type { ShareKind } from "@/api";

export interface ShareRequest {
  kind: ShareKind;
  ref: string;
  title: string;
}

export const shareRequest = shallowRef<ShareRequest | null>(null);

export function openShare(kind: ShareKind, ref: string, title: string): void {
  shareRequest.value = { kind, ref, title };
}
