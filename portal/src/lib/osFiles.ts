// Files and folders dropped or picked from the desktop, as a flat list that
// keeps each file's path inside the dropped folder.

export interface UploadItem {
  file: File;
  /** "Papers/2026/a.pdf" for a file inside a dropped folder, else undefined. */
  path?: string;
}

/** Files that operating systems add to folders. */
const JUNK = new Set([".ds_store", "thumbs.db", "desktop.ini"]);

async function walk(entry: FileSystemEntry, prefix: string, out: UploadItem[]): Promise<void> {
  if (JUNK.has(entry.name.toLowerCase())) return;
  if (entry.isFile) {
    const file = await new Promise<File>((ok, no) => (entry as FileSystemFileEntry).file(ok, no));
    out.push({ file, path: prefix ? prefix + entry.name : undefined });
    return;
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  for (;;) {
    // Chrome returns at most 100 entries per call; an empty batch is the end.
    const batch = await new Promise<FileSystemEntry[]>((ok, no) => reader.readEntries(ok, no));
    if (!batch.length) return;
    for (const child of batch) await walk(child, `${prefix}${entry.name}/`, out);
  }
}

/** Call it straight from the drop handler: the drag data is gone after an await. */
export async function droppedItems(dt: DataTransfer | null): Promise<UploadItem[]> {
  if (!dt) return [];
  const plain = Array.from(dt.files);
  const entries = Array.from(dt.items ?? [])
    .filter((i) => i.kind === "file")
    .map((i) => i.webkitGetAsEntry?.() ?? null);
  if (!entries.length || entries.some((e) => !e)) return plain.map((file) => ({ file }));
  const out: UploadItem[] = [];
  for (const e of entries) await walk(e!, "", out);
  return out;
}

/** Files of an `<input type="file">`, with or without `webkitdirectory`. */
export function pickedItems(input: HTMLInputElement): UploadItem[] {
  return Array.from(input.files ?? [])
    .filter((f) => !JUNK.has(f.name.toLowerCase()))
    .map((file) => ({ file, path: file.webkitRelativePath || undefined }));
}
