import type { ChatImage } from "@/api";

/** Mirrors the server limits (pawn_agent/core/vision.py, portal MessageCreate). */
export const MAX_IMAGES = 4;
export const MAX_IMAGE_BYTES = 4 * 1024 * 1024;

const IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/gif", "image/webp"]);

export interface PendingImage {
  id: string;
  file: File;
  /** Object URL for the thumbnail; revoke with `releaseImage`. */
  url: string;
}

export function isImageFile(file: File): boolean {
  if (IMAGE_TYPES.has(file.type)) return true;
  return !file.type && /\.(png|jpe?g|gif|webp)$/i.test(file.name);
}

/** Why a file can't be attached as an image, or "" when it can. */
export function imageProblem(file: File, already: number): string {
  if (already >= MAX_IMAGES) return `At most ${MAX_IMAGES} images per message`;
  if (!isImageFile(file)) return `${file.name || "File"} is not a PNG, JPEG, GIF or WebP image`;
  if (file.size > MAX_IMAGE_BYTES) return `${file.name || "Image"} is larger than 4 MB`;
  return "";
}

let seq = 0;
export function pendingImage(file: File): PendingImage {
  return { id: `img-${seq++}`, file, url: URL.createObjectURL(file) };
}

export function releaseImage(img: PendingImage): void {
  URL.revokeObjectURL(img.url);
}

function mediaType(file: File): string {
  if (file.type) return file.type;
  const ext = file.name.split(".").pop()?.toLowerCase();
  return ext === "jpg" || ext === "jpeg" ? "image/jpeg" : `image/${ext ?? "png"}`;
}

/** File → the base64 payload the chat endpoint takes. */
export async function toChatImage(file: File): Promise<ChatImage> {
  const buf = new Uint8Array(await file.arrayBuffer());
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < buf.length; i += step) bin += String.fromCharCode(...buf.subarray(i, i + step));
  const type = mediaType(file);
  const name = file.name || `pasted.${type.split("/")[1] ?? "png"}`;
  return { filename: name, media_type: type, data_base64: btoa(bin), role: "question" };
}
