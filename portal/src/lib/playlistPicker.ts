// "Add to playlist…": pick one of the playlists or name a new one.
import { Dialog, Notify } from "quasar";
import { api } from "@/api";
import { promptText } from "@/lib/dialogs";
import { errorText } from "@/lib/errors";
import { useLibraryStore } from "@/stores/library";

const NEW = "\u0000new";

function choose(options: { label: string; value: string }[]): Promise<string | null> {
  return new Promise((resolve) => {
    Dialog.create({
      title: "Add to playlist",
      options: { type: "radio", model: options[0].value, items: options },
      cancel: true,
    })
      .onOk((v: string) => resolve(v))
      .onCancel(() => resolve(null))
      .onDismiss(() => resolve(null));
  });
}

export async function addToPlaylist(itemIds: string[]): Promise<void> {
  if (!itemIds.length) return;
  const lib = useLibraryStore();
  await lib.refreshPlaylists();
  const picked = lib.playlists.length
    ? await choose([...lib.playlists.map((p) => ({ label: `${p.name} (${p.count})`, value: p.id })), { label: "New playlist…", value: NEW }])
    : NEW;
  if (!picked) return;
  try {
    if (picked === NEW) {
      const name = await promptText("New playlist", "", { label: "Name" });
      if (!name) return;
      await api().libraryPlaylistCreate(name, itemIds);
      Notify.create({ message: `Playlist “${name}” · ${itemIds.length}`, position: "bottom-right", timeout: 2000 });
    } else {
      const got = await api().libraryPlaylistAdd(picked, itemIds);
      Notify.create({
        message: `Added ${itemIds.length} to ${got.name}`,
        position: "bottom-right",
        timeout: 5000,
        actions: [
          {
            label: "Undo",
            color: "primary",
            handler: () => void api().libraryPlaylistRemove(picked, got.added ?? []).then(() => lib.refreshPlaylists()),
          },
        ],
      });
    }
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
  await lib.refreshPlaylists();
}
