<script setup lang="ts">
// "Add from link" in the Library toolbar (docs/LIBRARY.md#podcasts): paste
// any link. A podcast link (Spotify, Apple, Pocket Casts, Overcast, a feed)
// shows the source card (Save episode, pick an episode, or why not); any
// other page is read and saved as an article, like Save in the reader.
import { computed, nextTick, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type LibraryItem } from "@/api";
import { errorText } from "@/lib/errors";
import SourceCard from "@/components/SourceCard.vue";

const open = defineModel<boolean>({ default: false });
const props = defineProps<{ collection?: string }>();
const emit = defineEmits<{ (e: "added", item: LibraryItem): void }>();

const text = ref("");
const url = ref(""); // the link being looked at (set on Look up)
const kind = ref<"" | "source" | "article">("");
const busy = ref(false);
const error = ref("");
const input = ref<HTMLInputElement | null>(null);

const valid = computed(() => /^https?:\/\/\S+$/i.test(text.value.trim()));

watch(open, async (v) => {
  if (!v) return;
  text.value = "";
  url.value = "";
  kind.value = "";
  error.value = "";
  // A link on the clipboard is the usual case: offer it.
  try {
    const clip = (await navigator.clipboard?.readText?.())?.trim() ?? "";
    if (/^https?:\/\/\S+$/i.test(clip)) text.value = clip;
  } catch {
    /* no clipboard permission */
  }
  await nextTick();
  input.value?.focus();
  input.value?.select();
});

async function lookUp(): Promise<void> {
  if (!valid.value) return;
  error.value = "";
  kind.value = "";
  busy.value = true;
  const link = text.value.trim();
  try {
    const resolver = await api().sourceClaims(link);
    url.value = link;
    if (resolver) {
      kind.value = "source"; // the card takes it from here
      return;
    }
    kind.value = "article";
    const out = await api().librarySave({ url: link, origin: { kind: "library_link" } });
    let item = out.item;
    if (props.collection && !item.collection) item = await api().libraryPatch(item.id, { collection: props.collection });
    Notify.create({
      message: out.created ? "Saved to the library · tagging…" : "Already in your library",
      timeout: 1800,
      position: "bottom-right",
    });
    emit("added", item);
    open.value = false;
  } catch (e) {
    error.value = errorText(e);
    kind.value = "";
  } finally {
    busy.value = false;
  }
}

function onSaved(item: LibraryItem): void {
  emit("added", item);
}
</script>

<template>
  <q-dialog v-model="open">
    <q-card class="afl">
      <q-card-section class="afl__head">
        <div class="text-subtitle1">Add from link</div>
        <div class="afl__sub">A podcast episode (Spotify, Apple Podcasts, Pocket Casts, Overcast, RSS) or any web page.</div>
      </q-card-section>
      <q-card-section class="afl__row">
        <input
          ref="input"
          v-model="text"
          class="afl__in"
          type="url"
          placeholder="https://open.spotify.com/episode/…"
          spellcheck="false"
          @keydown.enter.prevent="lookUp"
        />
        <q-btn unelevated dense no-caps color="primary" label="Look up" :disable="!valid" :loading="busy" @click="lookUp" />
      </q-card-section>
      <div v-if="error" class="afl__error">{{ error }}</div>
      <div v-if="kind === 'article' && busy" class="afl__note afl__sub">Reading the page and saving it as an article…</div>
      <SourceCard v-if="kind === 'source'" :url="url" :collection="props.collection" class="afl__card" @saved="onSaved" />
      <q-card-actions align="right">
        <q-btn flat dense no-caps label="Close" v-close-popup />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.afl {
  width: min(640px, 92vw);
  max-width: 92vw;
  overflow-x: hidden;
}
.afl__sub {
  font-size: 0.75rem;
  color: var(--pawn-muted);
  white-space: normal;
}
.afl__head {
  padding-bottom: 4px;
}
.afl__row {
  display: flex;
  gap: 8px;
  align-items: center;
  padding-top: 8px;
}
.afl__in {
  flex: 1;
  min-width: 0;
  padding: 6px 8px;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  background: var(--pawn-bg);
  color: inherit;
  font: inherit;
}
.afl__error {
  padding: 0 16px 8px;
  color: var(--q-negative);
}
.afl__note {
  padding: 0 16px 8px;
}
.afl__card {
  border-top: 1px solid var(--pawn-border);
}
</style>
