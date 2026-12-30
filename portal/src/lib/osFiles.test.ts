import { describe, expect, it } from "vitest";
import { droppedItems } from "./osFiles";

type Tree = { [name: string]: Tree | null };

function entry(name: string, tree: Tree | null): unknown {
  if (!tree) return { name, isFile: true, file: (ok: (f: File) => void) => ok(new File(["x"], name)) };
  const kids = Object.entries(tree).map(([n, t]) => entry(n, t));
  return {
    name,
    isFile: false,
    // One entry per call, like a browser that returns batches.
    createReader: () => ({ readEntries: (ok: (b: unknown[]) => void) => ok(kids.splice(0, 1)) }),
  };
}

function drop(top: Tree): DataTransfer {
  const items = Object.entries(top).map(([n, t]) => ({ kind: "file", webkitGetAsEntry: () => entry(n, t) }));
  return { files: [], items } as unknown as DataTransfer;
}

describe("droppedItems", () => {
  it("keeps the paths of a dropped folder and leaves out system files", async () => {
    const out = await droppedItems(drop({ Papers: { "a.pdf": null, ".DS_Store": null, sub: { "b c.md": null } }, "top.txt": null }));
    expect(out.map((i) => i.path ?? i.file.name)).toEqual(["Papers/a.pdf", "Papers/sub/b c.md", "top.txt"]);
    expect(out[2].path).toBeUndefined();
  });

  it("falls back to plain files", async () => {
    const f = new File(["x"], "a.md");
    expect(await droppedItems({ files: [f], items: [] } as unknown as DataTransfer)).toEqual([{ file: f }]);
    expect(await droppedItems(null)).toEqual([]);
  });
});
