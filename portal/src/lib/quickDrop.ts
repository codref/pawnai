// Shared state for quick drops: the global dialog (key `q`) and the Drops tab
// both create drops through here, so the tab reloads when the dialog saves.
import { ref } from "vue";
import { Notify } from "quasar";
import { api, type DropReceipt } from "@/api";
import { notifyError } from "@/lib/errors";

export const quickDropOpen = ref(false);
/** Bumped after every successful drop; the Drops tab watches it. */
export const dropsVersion = ref(0);

export async function submitDrop(text: string, extract = false): Promise<DropReceipt | null> {
  const body = text.trim();
  if (!body) return null;
  try {
    const receipt = await api().createDrop({ text: body, extract });
    dropsVersion.value += 1;
    if (receipt.duplicate) Notify.create({ message: "Already dropped", type: "info", timeout: 1500 });
    return receipt;
  } catch (e) {
    notifyError(e, "Drop");
    return null;
  }
}
