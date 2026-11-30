import { describe, expect, it } from "vitest";
import { applyByteRange, silentWav } from "./wav";

describe("silentWav", () => {
  it("is a PCM wav of silence", () => {
    const wav = silentWav(1, 8000);
    expect(String.fromCharCode(...wav.slice(0, 4))).toBe("RIFF");
    expect(String.fromCharCode(...wav.slice(8, 12))).toBe("WAVE");
    expect(wav.length).toBe(44 + 8000 * 2);
    expect(wav.slice(44).every((b) => b === 0)).toBe(true);
  });
});

describe("applyByteRange", () => {
  const data = silentWav(0.01, 8000);

  it("returns the whole body when there is no range", () => {
    const out = applyByteRange(data);
    expect(out.status).toBe(200);
    expect(out.body.byteLength).toBe(data.byteLength);
    expect(out.contentRange).toBeNull();
  });

  it("returns 206 with Content-Range for a byte window", () => {
    const out = applyByteRange(data, "bytes=0-10");
    expect(out.status).toBe(206);
    expect(out.body.byteLength).toBe(11);
    expect(out.contentRange).toBe(`bytes 0-10/${data.byteLength}`);
    expect(Array.from(out.body)).toEqual(Array.from(data.slice(0, 11)));
  });

  it("returns 416 when the range starts past the end", () => {
    const out = applyByteRange(data, `bytes=${data.byteLength}-`);
    expect(out.status).toBe(416);
    expect(out.contentRange).toBe(`bytes */${data.byteLength}`);
  });
});
