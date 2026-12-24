<script setup lang="ts">
// Reader toolbar actions (docs/LIBRARY.md#reader): Save to the library (then
// "Saved" with its tags as they arrive), Ask (the page's docked side chat) and
// Listen (save + narrate; the audio deck plays it once ready). Shared by the
// link preview popup and web tabs through LinkPreviewBody.
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type LibraryItem, type LinkRead } from "@/api";
import { errorText } from "@/lib/errors";
import AudioDeck from "@/components/library/AudioDeck.vue";
import ListenButton from "@/components/library/ListenButton.vue";

const props = defineProps<{ url: string; read: LinkRead | null; chatOpen?: boolean; narrow?: boolean }>();
const emit = defineEmits<{
  (e: "update:item", item: LibraryItem | null): void;
  (e: "ask"): void;
}>();

const item = ref<LibraryItem | null>(null);
const saving = ref(false);
let poll: ReturnType<typeof setTimeout> | undefined;
let ticket = 0;

const busy = computed(() => {
  const it = item.value;
  if (!it) return false;
  return (
    it.enrich_status === "running" ||
    it.enrich_status === "pending" ||
    ["queued", "writing", "loading voice"].includes(it.narration_status) ||
    it.narration_status.startsWith("speaking")
  );
});

watch(
  () => props.url,
  async (url) => {
    clearTimeout(poll);
    set(null);
    if (!url) return;
    const mine = ++ticket;
    try {
      const found = await api().libraryLookup(url);
      if (mine === ticket) set(found);
    } catch {
      /* library off or unreachable: Save shows the error when used */
    }
  },
  { immediate: true },
);

// The read's canonical URL may differ from the clicked one (redirects, utm).
watch(
  () => props.read?.canonical,
  async (canon) => {
    if (!canon || item.value || canon === props.url) return;
    const mine = ticket;
    try {
      const found = await api().libraryLookup(canon);
      if (mine === ticket && found) set(found);
    } catch {
      /* ignore */
    }
  },
);

onBeforeUnmount(() => clearTimeout(poll));

function set(it: LibraryItem | null): void {
  item.value = it;
  emit("update:item", it);
  clearTimeout(poll);
  if (busy.value) poll = setTimeout(refreshItem, 2500);
}

async function refreshItem(): Promise<void> {
  const it = item.value;
  if (!it) return;
  const mine = ticket;
  try {
    const got = await api().libraryGet(it.id);
    if (mine === ticket) set(got);
  } catch {
    /* keep the last state */
  }
}

async function save(narrate = false, lang = "", voice = ""): Promise<void> {
  saving.value = true;
  try {
    const out = await api().librarySave({
      url: props.read?.url || props.url,
      origin: { kind: "reader" },
      narrate,
      lang: narrate ? lang : undefined,
      voice: narrate ? voice : undefined,
    });
    set(out.item);
    if (out.created)
      Notify.create({ message: "Saved to the library · tagging…", timeout: 1800, position: "bottom-right" });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    saving.value = false;
  }
}

async function listen(lang = "", voice = ""): Promise<void> {
  if (!item.value) return save(true, lang, voice);
  try {
    await api().libraryNarrate(item.value.id, lang, voice);
    set({ ...item.value, narration_status: "queued" });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
}

/** Save with a highlight (the reader's selection goes into the note's Notes). */
async function saveSelection(text: string): Promise<void> {
  try {
    const out = await api().librarySave({ url: props.read?.url || props.url, origin: { kind: "reader" }, selection: text });
    set(out.item);
    Notify.create({ message: "Highlight saved to the library note", timeout: 1800, position: "bottom-right" });
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  }
}

defineExpose({ saveSelection });
</script>

<template>
  <div class="ra">
    <AudioDeck
      v-if="item && (item.audio_path || item.narration_status !== 'none')"
      :item-id="item.id"
      :has-audio="!!item.audio_path"
      :status="item.narration_status"
      :log="item.enrich_log"
      :seconds="item.audio_seconds"
      compact
      @narrate="listen"
    />
    <ListenButton
      v-else
      :label="narrow ? undefined : 'Listen'"
      :disable="!read && !item"
      tooltip="A 2–6 min spoken retelling of the article (not a verbatim read), kept in the library; the arrow picks a language"
      @listen="listen"
    />
    <q-btn
      flat
      dense
      no-caps
      size="sm"
      icon="forum"
      :label="narrow ? undefined : 'Ask'"
      :class="{ 'ra__on': chatOpen }"
      :disable="!read && !item"
      @click="emit('ask')"
    >
      <q-tooltip>Chat with Pawn about this page</q-tooltip>
    </q-btn>
    <q-btn
      v-if="!item"
      flat
      dense
      no-caps
      size="sm"
      icon="bookmark_add"
      :label="narrow ? undefined : 'Save'"
      :loading="saving"
      :disable="!read"
      @click="save()"
    >
      <q-tooltip>Save the article to the library (tagged and summarised by Pawn)</q-tooltip>
    </q-btn>
    <span v-else class="ra__saved">
      <q-icon name="bookmark_added" size="15px" />
      <span v-if="!narrow">SAVED</span>
      <q-spinner-dots v-if="item.enrich_status === 'running' || item.enrich_status === 'pending'" size="14px" />
      <q-tooltip>In the library{{ item.tags.length ? ` · #${item.tags.join(" #")}` : "" }}</q-tooltip>
    </span>
  </div>
</template>

<style scoped>
.ra {
  display: inline-flex;
  align-items: center;
  gap: 2px;
}
.ra__on {
  color: var(--pawn-neon, var(--q-primary));
}
.ra__saved {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 0 8px;
  font-family: var(--pawn-mono);
  font-size: 11px;
  letter-spacing: 0.12em;
  color: var(--pawn-hot, var(--q-positive));
}
</style>
