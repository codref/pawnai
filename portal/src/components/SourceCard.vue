<script setup lang="ts">
// The source card above the reader (docs/plans/SOURCES.md): when a source
// resolver claims the link (a Spotify / Apple / RSS podcast link), show what
// the link points to and offer to save it: "Save episode", a short list of
// episodes to pick from, or why it can't be saved (Spotify-only shows).
// While a save runs, the card follows its job (downloading n of m MB →
// chapters and transcript → stored) and then says "In your library".
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type Job, type LibraryItem, type SourceBundle, type SourceCandidate } from "@/api";
import { errorText } from "@/lib/errors";
import { lengthLabel, saveProgress } from "@/lib/sources";

const props = defineProps<{ url: string; collection?: string }>();
const emit = defineEmits<{
  (e: "resolved", bundle: SourceBundle | null): void;
  (e: "saved", item: LibraryItem): void;
}>();

const bundle = ref<SourceBundle | null>(null);
const loading = ref(false);
const error = ref("");
const saving = ref("");
const savedJob = ref("");
const job = ref<Job | null>(null);
let ticket = 0;
let poll: ReturnType<typeof setTimeout> | undefined;

const progress = computed(() => (savedJob.value ? saveProgress(job.value) : null));

function stopPolling(): void {
  clearTimeout(poll);
  poll = undefined;
}

onBeforeUnmount(stopPolling);

/** Follow the save job until it ends (polling: the job may run in another process). */
function follow(id: string, mine: number): void {
  stopPolling();
  poll = setTimeout(async () => {
    if (mine !== ticket) return;
    try {
      job.value = await api().getJob(id);
    } catch {
      /* transient: try again */
    }
    if (mine !== ticket) return;
    const state = saveProgress(job.value).state;
    if (state === "running") return follow(id, mine);
    if (state === "done") {
      const itemId = String(job.value?.payload?.item_id ?? "");
      if (bundle.value && itemId) bundle.value = { ...bundle.value, meta: { ...bundle.value.meta, saved_item_id: itemId } };
      savedJob.value = "";
      if (itemId) {
        try {
          emit("saved", await api().libraryGet(itemId));
        } catch {
          /* saved; the shelf refresh shows it */
        }
      }
    }
  }, 1500);
}

watch(
  () => props.url,
  async (url) => {
    const mine = ++ticket;
    stopPolling();
    bundle.value = null;
    error.value = "";
    savedJob.value = "";
    job.value = null;
    if (!url) return;
    try {
      const resolver = await api().sourceClaims(url);
      if (mine !== ticket) return;
      if (!resolver) {
        emit("resolved", null);
        return;
      }
      loading.value = true;
      const got = await api().resolveSource(url);
      if (mine === ticket) {
        bundle.value = got;
        emit("resolved", got);
      }
    } catch (e) {
      if (mine === ticket) error.value = errorText(e);
    } finally {
      if (mine === ticket) loading.value = false;
    }
  },
  { immediate: true },
);

const meta = computed(() => bundle.value?.meta ?? {});
const sizeMb = computed(() => {
  const size = bundle.value?.primary?.size;
  return size ? Math.round(size / 1048576) : 0;
});
const hasTranscript = computed(() => (bundle.value?.companions ?? []).some((a) => a.role === "transcript"));

function when(iso: string | undefined): string {
  return (iso ?? "").slice(0, 10);
}

async function save(pick?: SourceCandidate): Promise<void> {
  saving.value = pick?.guid ?? "main";
  try {
    const opts = {
      ...(pick ? { guid: pick.guid, feed_url: pick.feed_url } : {}),
      ...(props.collection ? { collection: props.collection } : {}),
    };
    const out = await api().saveSource(props.url, opts);
    if (out.bundle && !out.job && !out.item) {
      bundle.value = out.bundle; // the server wants a pick
      return;
    }
    if (out.item && !out.created) {
      Notify.create({ message: "Already in your library", timeout: 1800, position: "bottom-right" });
      if (bundle.value) bundle.value = { ...bundle.value, meta: { ...bundle.value.meta, saved_item_id: out.item.id } };
      return;
    }
    savedJob.value = out.job?.id ?? "";
    job.value = out.job;
    if (savedJob.value) follow(savedJob.value, ticket);
  } catch (e) {
    Notify.create({ type: "negative", message: errorText(e), position: "bottom-right" });
  } finally {
    saving.value = "";
  }
}
</script>

<template>
  <div v-if="loading || bundle || error" class="src">
    <q-icon name="podcasts" size="18px" class="src__icon" />
    <div v-if="loading" class="src__body src__sub">Looking for this episode's public feed…</div>
    <div v-else-if="error" class="src__body src__sub">Couldn't look this link up: {{ error }}</div>
    <template v-else-if="bundle">
      <div v-if="bundle.unavailable" class="src__body">
        <div class="src__title">{{ bundle.title || meta.show }}</div>
        <div class="src__sub">{{ bundle.unavailable }}</div>
      </div>
      <div v-else-if="bundle.candidates.length" class="src__body">
        <div class="src__title">
          {{ meta.is_show ? `${meta.show} · pick an episode to save` : `Which episode of ${meta.show || "the show"}?` }}
        </div>
        <ul class="src__list">
          <li v-for="c in bundle.candidates" :key="c.guid">
            <span class="ellipsis">{{ c.title }}</span>
            <span class="src__when">{{ when(c.published) }}</span>
            <q-btn flat dense no-caps size="sm" icon="download" label="Save" :loading="saving === c.guid" @click="save(c)" />
          </li>
        </ul>
      </div>
      <template v-else>
        <div class="src__body">
          <div class="src__title ellipsis">{{ bundle.title }}</div>
          <div class="src__sub">
            {{ meta.show }}
            <span v-if="meta.published"> · {{ when(meta.published) }}</span>
            <span v-if="meta.duration_s"> · {{ lengthLabel(meta.duration_s) }}</span>
            <span v-if="sizeMb"> · {{ sizeMb }} MB</span>
            <span v-if="meta.chapters?.length"> · {{ meta.chapters.length }} chapters</span>
            <span> · {{ hasTranscript ? "transcript link found" : "no transcript listed" }}</span>
          </div>
        </div>
        <span v-if="meta.saved_item_id" class="src__done"><q-icon name="check" size="14px" /> In your library</span>
        <span v-else-if="progress?.state === 'running'" class="src__done"><q-spinner size="14px" /> Saving…</span>
        <q-btn
          v-else
          unelevated
          dense
          no-caps
          size="sm"
          color="primary"
          icon="download"
          label="Save episode"
          :loading="saving === 'main'"
          @click="save()"
        >
          <q-tooltip>Download the publisher's own audio from the show's RSS feed, with show notes, chapters and transcript</q-tooltip>
        </q-btn>
        <div v-if="progress" class="src__progress" :class="{ 'src__progress--failed': progress.state === 'failed' }">
          <q-linear-progress
            v-if="progress.state === 'running'"
            :value="progress.fraction ?? 0"
            :indeterminate="progress.fraction === null"
            size="3px"
            color="primary"
          />
          <span class="src__sub">{{ progress.label }}</span>
        </div>
      </template>
    </template>
  </div>
</template>

<style scoped>
.src {
  display: flex;
  flex-wrap: wrap;
  min-width: 0;
  align-items: flex-start;
  gap: 10px;
  padding: 8px 12px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
}
.src__sub {
  font-size: 0.75rem;
  color: var(--pawn-muted);
  white-space: normal;
  overflow-wrap: anywhere;
}
.src__when {
  flex: none;
  font-size: 0.72rem;
  color: var(--pawn-muted);
  font-variant-numeric: tabular-nums;
}
.src__icon {
  margin-top: 2px;
  color: var(--q-primary);
}
.src__body {
  flex: 1;
  min-width: 0;
}
.src__title {
  font-weight: 600;
  overflow-wrap: anywhere;
}
.src__list {
  margin: 4px 0 0;
  padding: 0;
  list-style: none;
}
.src__list li {
  display: flex;
  align-items: center;
  gap: 8px;
}
.src__list li .ellipsis {
  flex: 1;
  min-width: 0;
}
.src__progress {
  flex-basis: 100%;
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding-left: 28px;
}
.src__progress--failed .src__sub {
  color: var(--q-negative);
  opacity: 1;
}
.src__done {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: 4px;
  white-space: nowrap;
  font-size: 12px;
  opacity: 0.8;
}
</style>
