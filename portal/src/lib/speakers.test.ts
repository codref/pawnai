import { describe, expect, it } from "vitest";
import { speakerColor, speakerInitials, speakerLabel } from "./speakers";

describe("speaker labels", () => {
  it("numbers anonymous labels from 1", () => {
    expect(speakerLabel("SPEAKER_00")).toBe("?1");
    expect(speakerLabel("SPEAKER_01")).toBe("?2");
    expect(speakerLabel("speaker_12")).toBe("?13");
  });

  it("keeps real names", () => {
    expect(speakerLabel("Ada")).toBe("Ada");
    expect(speakerInitials("Ada")).toBe("A");
    expect(speakerInitials("Ada Lovelace")).toBe("AL");
    expect(speakerInitials("?1")).toBe("?");
  });

  it("picks a stable color per name", () => {
    expect(speakerColor("Ada")).toBe(speakerColor("ada"));
    expect(speakerColor("SPEAKER_00")).toBe(speakerColor("SPEAKER_00"));
  });
});
