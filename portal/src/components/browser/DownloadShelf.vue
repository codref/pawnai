<script setup lang="ts">
// Files you downloaded in the Browser tab (docs/BROWSE.md#downloads). They
// wait on the server until you say where they go; after a day they are gone.
import { computed, ref } from "vue";
import { Notify } from "quasar";
import { api, type BrowserDownload } from "@/api";
import { sizeLabel } from "@/lib/browserLive";
import { promptFolder } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { shortOnion } from "@/lib/onion";
import { openFile, openLibrary } from "@/router";
import { useLibraryStore } from "@/stores/library";

const props = defineProps<{ items: BrowserDownload[] }>();
const emit = defineEmits<{ (e: "gone", id: string): void; (e: "cancel", id: string): void }>();
const library = useLibraryStore();
const busy = ref("");
const waiting = computed(() => props.items.some((d) => d.state === "ready"));

const ICONS = { book: "menu_book", audio: "music_note", file: "draft" } as const;

async function act(d: BrowserDownload, what: string, work: () => Promise<void>): Promise<void> {
  if (busy.value) return;
  busy.value = `${d.id}:${what}`;
  try {
    await work();
  } catch (e) {
    notifyError(e, d.name);
  } finally {
    busy.value = "";
  }
}

function toLibrary(d: BrowserDownload): void {
  void act(d, "library", async () => {
    const { item, created } = await api().downloadToLibrary(d.id);
    emit("gone", d.id);
    Notify.create({
      message: created ? `Saved to the Library: ${item.title}` : `Already in the Library: ${item.title}`,
      position: "bottom-right",
      timeout: 5000,
      actions: [
        {
          label: "Open",
          color: "white",
          handler: () => {
            library.inspectorTab = "info";
            openLibrary();
            void library.show(item);
          },
        },
      ],
    });
  });
}

function toFolder(d: BrowserDownload): void {
  void act(d, "folder", async () => {
    const folder = await promptFolder("Save to a vault folder", { ok: "Save", message: d.warning || undefined });
    if (folder === null) return;
    const { key } = await api().downloadToVault(d.id, folder);
    emit("gone", d.id);
    Notify.create({
      message: `Saved: ${key}`,
      position: "bottom-right",
      timeout: 5000,
      actions: [{ label: "Open", color: "white", handler: () => openFile(key) }],
    });
  });
}

function discard(d: BrowserDownload): void {
  void act(d, "discard", async () => {
    await api().discardDownload(d.id);
    emit("gone", d.id);
  });
}
</script>

<template>
  <section class="dls" aria-label="Downloads">
    <div v-for="d in items" :key="d.id" class="dls__row" :class="`is-${d.state}`">
      <q-icon :name="ICONS[d.kind]" size="18px" class="dls__icon" />
      <div class="dls__what">
        <div class="ellipsis" :title="d.name">{{ d.name }}</div>
        <div class="dls__sub ellipsis">
          <span v-if="d.error" class="dls__bad">{{ d.error }}</span>
          <template v-else>
            <span>{{ sizeLabel(d) }}</span>
            <span v-if="d.site" :title="d.site"> · {{ shortOnion(d.site) }}</span>
          </template>
        </div>
        <div v-if="d.warning && d.state === 'ready'" class="dls__sub dls__bad">{{ d.warning }}</div>
        <q-linear-progress
          v-if="d.state === 'running'"
          :value="d.size ? d.received / d.size : 0"
          :indeterminate="!d.size"
          size="2px"
          class="q-mt-xs"
        />
      </div>
      <template v-if="d.state === 'ready'">
        <q-btn
          v-if="d.kind !== 'file'"
          unelevated
          dense
          no-caps
          size="sm"
          color="primary"
          class="q-px-sm"
          label="Save to Library"
          :loading="busy === `${d.id}:library`"
          :disable="!!busy"
          @click="toLibrary(d)"
        />
        <q-btn flat dense no-caps size="sm" label="Save to folder" :loading="busy === `${d.id}:folder`" :disable="!!busy" @click="toFolder(d)" />
      </template>
      <q-btn v-if="d.state === 'running'" flat dense no-caps size="sm" label="Cancel" @click="emit('cancel', d.id)" />
      <q-btn v-else flat dense round size="sm" icon="close" aria-label="Discard" :disable="!!busy" @click="discard(d)">
        <q-tooltip>{{ d.state === "ready" ? "Discard the file" : "Dismiss" }}</q-tooltip>
      </q-btn>
    </div>
    <div v-if="waiting" class="dls__note">Files are not scanned for viruses. What you do not save is deleted after a day.</div>
  </section>
</template>

<style scoped>
.dls {
  max-height: 40%;
  overflow-y: auto;
  border-top: 1px solid var(--pawn-border);
  background: var(--pawn-card);
}
.dls__row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  padding: 6px 10px;
  border-bottom: 1px solid var(--pawn-border);
}
.dls__icon {
  color: var(--pawn-muted);
}
.dls__what {
  flex: 1 1 180px;
  min-width: 0;
  font-size: 13px;
}
.dls__sub,
.dls__note {
  font-size: 11px;
  color: var(--pawn-muted);
}
.dls__bad {
  color: var(--pawn-danger);
  white-space: normal;
}
.dls__note {
  padding: 4px 10px;
}
</style>
