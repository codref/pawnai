import { Dialog } from "quasar";

/** Ask for one line of text. Resolves null on cancel. */
export function promptText(
  title: string,
  value = "",
  opts: { message?: string; label?: string; allowEmpty?: boolean } = {},
): Promise<string | null> {
  return new Promise((resolve) => {
    Dialog.create({
      title,
      message: opts.message,
      prompt: { model: value, type: "text", outlined: true, dense: true, label: opts.label },
      cancel: true,
      persistent: false,
    })
      .onOk((v: string) => {
        const text = String(v ?? "").trim();
        resolve(text || (opts.allowEmpty ? "" : null));
      })
      .onCancel(() => resolve(null))
      .onDismiss(() => resolve(null));
  });
}

export function confirmAction(title: string, message: string, ok = "Delete"): Promise<boolean> {
  return new Promise((resolve) => {
    Dialog.create({
      title,
      message,
      cancel: true,
      ok: { label: ok, color: "negative", flat: true },
    })
      .onOk(() => resolve(true))
      .onCancel(() => resolve(false))
      .onDismiss(() => resolve(false));
  });
}

/** Comma-separated tag editor; tags are hierarchical with "/". */
export async function promptTags(current: string[]): Promise<string[] | null> {
  const raw = await promptText("Tags", current.join(", "), {
    message: "Comma-separated. Use / for nesting, e.g. work/acme/q4. Leave empty to clear.",
    allowEmpty: true,
  });
  if (raw === null) return null;
  return raw
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}
