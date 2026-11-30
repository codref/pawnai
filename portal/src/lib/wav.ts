// A generated silent WAV so the mock audio player has a real media source.
// No server-side transcoding: the portal plays wav natively.

export function silentWav(seconds = 1, sampleRate = 8000): Uint8Array {
  const frames = Math.max(1, Math.floor(seconds * sampleRate));
  const dataSize = frames * 2;
  const bytes = new Uint8Array(44 + dataSize);
  const view = new DataView(bytes.buffer);
  const write = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) bytes[offset + i] = text.charCodeAt(i);
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, dataSize, true);
  return bytes;
}

export function wavBlob(bytes: Uint8Array): Blob {
  return new Blob([Uint8Array.from(bytes)], { type: "audio/wav" });
}

export interface ByteRange {
  status: number;
  body: Uint8Array;
  contentRange: string | null;
}

/** Apply an HTTP ``Range: bytes=start-end`` header. Unsatisfiable ranges are 416. */
export function applyByteRange(data: Uint8Array, range?: string): ByteRange {
  if (!range) return { status: 200, body: data, contentRange: null };
  const match = /^bytes=(\d+)-(\d*)$/.exec(range.trim());
  if (!match) return { status: 416, body: new Uint8Array(), contentRange: `bytes */${data.byteLength}` };
  const start = Number(match[1]);
  const end = match[2] === "" ? data.byteLength - 1 : Math.min(Number(match[2]), data.byteLength - 1);
  if (!Number.isFinite(start) || start >= data.byteLength || start > end) {
    return { status: 416, body: new Uint8Array(), contentRange: `bytes */${data.byteLength}` };
  }
  return {
    status: 206,
    body: data.slice(start, end + 1),
    contentRange: `bytes ${start}-${end}/${data.byteLength}`,
  };
}
