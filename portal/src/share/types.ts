// The shared document, as pawn_server/core/share_docs.py builds it.

export type ShareKind = "chat" | "file" | "library" | "session" | "item";

export interface ShareAsset {
  id: string;
  name: string;
  mime: string;
  size: number;
  /** Signed URL; absent in the owner's preview. */
  url?: string;
}

export interface ShareDoc {
  kind: ShareKind;
  title: string;
  meta: { url?: string; site?: string; author?: string; published?: string };
  sections: { heading: string; markdown: string }[];
  messages: { role: "user" | "assistant"; text: string; assets: string[] }[];
  turns: { speaker: string; start: number; text: string }[];
  assets: ShareAsset[];
}
