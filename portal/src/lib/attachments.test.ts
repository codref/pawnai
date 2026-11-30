import { describe, expect, it } from "vitest";
import { imageProblem, isImageFile, MAX_IMAGES, toChatImage } from "./attachments";

const file = (name: string, type: string, size = 4) =>
  new File([new Uint8Array(size)], name, { type });

describe("attachments", () => {
  it("recognises image files by type or extension", () => {
    expect(isImageFile(file("a.png", "image/png"))).toBe(true);
    expect(isImageFile(file("a.JPG", ""))).toBe(true);
    expect(isImageFile(file("a.pdf", "application/pdf"))).toBe(false);
  });

  it("rejects non-images, big files and too many", () => {
    expect(imageProblem(file("a.png", "image/png"), 0)).toBe("");
    expect(imageProblem(file("a.pdf", "application/pdf"), 0)).toMatch(/not a PNG/);
    expect(imageProblem(file("big.png", "image/png", 5 * 1024 * 1024), 0)).toMatch(/4 MB/);
    expect(imageProblem(file("a.png", "image/png"), MAX_IMAGES)).toMatch(/At most/);
  });

  it("encodes base64 with name and role", async () => {
    const img = await toChatImage(new File([new Uint8Array([1, 2, 3])], "x.png", { type: "image/png" }));
    expect(img).toEqual({ filename: "x.png", media_type: "image/png", data_base64: "AQID", role: "question" });
  });
});
