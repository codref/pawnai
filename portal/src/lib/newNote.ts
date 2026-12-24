// "New document": a note in the scratchpad, open in the editor at once. Nothing
// is written until the first keystroke, so an unused note leaves no file.
import { ref } from "vue";
import { api, HttpError } from "@/api";
import { openFile, retargetFile } from "@/router";
import { useDraftsStore } from "@/stores/drafts";
import { useFilesStore } from "@/stores/files";
import { useNoteKeyStore } from "@/stores/noteKey";
import { confirmAction, promptText } from "./dialogs";
import { notifyError } from "./errors";
import { fileStamp, isEncryptedKey, noteName, splitHead } from "./noteText";

/** The header's document menu (key `g r`). */
export const docsMenuOpen = ref(false);

export async function newNote(encrypted = false): Promise<void> {
  const files = useFilesStore();
  const drafts = useDraftsStore();
  try {
    if (encrypted && !(await useNoteKeyStore().ensure())) return;
  } catch (e) {
    notifyError(e, "Encrypted note");
    return;
  }
  const dir = files.scratchDir;
  const listed = new Set((files.listings[dir]?.files ?? []).map((f) => f.path));
  const base = `${dir}/${encrypted ? "Locked" : "Note"} ${fileStamp()}`;
  const suffix = encrypted ? ".md.enc" : ".md";
  let key = base + suffix;
  for (let n = 2; listed.has(key) || drafts.sessions[key]; n++) key = `${base} ${n}${suffix}`;
  drafts.create(key, encrypted);
  openFile(key, { pin: true, edit: true });
}

/** Rename from the note header; the suffix is not the user's concern. */
export async function renameNote(key: string): Promise<void> {
  const name = await promptText("Rename note", noteName(key), {
    message: isEncryptedKey(key) ? "The name of an encrypted note is not encrypted." : undefined,
  });
  if (!name || name === noteName(key)) return;
  const dir = key.slice(0, key.lastIndexOf("/") + 1);
  const suffix = /(\.md\.enc|\.[a-z0-9]+)$/i.exec(key)?.[0] ?? "";
  const dst = `${dir}${name.replace(/[\\/:*?"<>|]/g, "-")}${suffix}`;
  const drafts = useDraftsStore();
  const s = drafts.sessions[key];
  if (s && !s.etag && !drafts.isDirty(s)) {
    // Nothing on the server yet.
    await drafts.rename(key, dst, "");
    retargetFile(key, dst);
    return;
  }
  const moved = await useFilesStore().move(key, dst);
  if (moved) retargetFile(key, moved);
}

/** Copy *key* to *dst* with *convert*, check the copy, then delete the original. */
async function replaceNote(
  key: string,
  dst: string,
  convert: (text: string) => Promise<string>,
  verify: (stored: string, original: string) => Promise<boolean>,
): Promise<boolean> {
  const files = useFilesStore();
  const drafts = useDraftsStore();
  if (!(await drafts.settle(key))) throw new Error("This note has text that is not on the server yet");
  const source = await api().readFile(key);
  await api().writeFile(dst, await convert(source.content), "");
  if (!(await verify((await api().readFile(dst)).content, source.content))) {
    throw new Error("The new copy could not be verified; the original was kept");
  }
  // Someone may have written the original meanwhile: keep it then.
  if ((await api().readFile(key)).etag !== source.etag) {
    throw new Error(`The original changed in the meantime; both ${noteName(key)} files were kept`);
  }
  if (!(await files.remove(key, true))) return false;
  await files.refreshFor([dst]);
  retargetFile(key, dst);
  return true;
}

export async function encryptNote(key: string): Promise<void> {
  const noteKey = useNoteKeyStore();
  const ok = await confirmAction(
    "Encrypt this note",
    `“${noteName(key)}” is replaced by an encrypted copy, and Pawn forgets its search text, tags and annotations. ` +
      "The file name stays readable. Older backups, S3 versions, Obsidian copies, past chats and anything Pawn already " +
      "learned from the note may still hold its text.",
    "Encrypt",
  );
  if (!ok) return;
  try {
    if (!(await noteKey.ensure())) return;
    await replaceNote(key, `${key}.enc`, noteKey.encrypt, async (stored, text) => (await noteKey.decrypt(stored)) === text);
  } catch (e) {
    notifyError(e instanceof HttpError && e.status === 409 ? new Error(`${key}.enc already exists`) : e, "Could not encrypt");
  }
}

export async function decryptNote(key: string): Promise<void> {
  const noteKey = useNoteKeyStore();
  const ok = await confirmAction(
    "Decrypt this note",
    `“${noteName(key)}” becomes a plain note: stored readable, searchable and available to Pawn.`,
    "Decrypt",
  );
  if (!ok) return;
  const dst = key.replace(/\.enc$/i, "");
  try {
    // The server adds metadata to the plain copy, so compare the end of the text.
    await replaceNote(key, dst, noteKey.decrypt, async (stored, envelope) =>
      splitHead(stored).body.trim() === splitHead(await noteKey.decrypt(envelope)).body.trim(),
    );
  } catch (e) {
    notifyError(e instanceof HttpError && e.status === 409 ? new Error(`${dst} already exists`) : e, "Could not decrypt");
  }
}
