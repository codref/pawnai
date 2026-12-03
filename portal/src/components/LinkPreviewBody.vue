<script setup lang="ts">
// The body of a link preview, shared by the popup (LinkPreviewDialog) and the
// pinned web tab (WebPanel): asks the server whether the page can be framed,
// then shows it in a sandboxed iframe, or a card. From the card (or a blank
// frame) "Read with Pawn" has the server browser read the page and shows it as
// a reader view whose links open in the same place (emit `navigate`).
import { ref, watch, onBeforeUnmount } from "vue";
import { api, type LinkPreview, type LinkRead } from "@/api";
import { errorText } from "@/lib/errors";
import { hostOf } from "@/lib/linkPreview";

const props = defineProps<{ url: string }>();
const emit = defineEmits<{
  (e: "info", info: LinkPreview | null): void;
  (e: "navigate", url: string): void;
  (e: "open-in-browser"): void;
}>();

const info = ref<LinkPreview | null>(null);
const failed = ref("");
const loading = ref(false);
const slowHint = ref(false);
const reader = ref<LinkRead | null>(null);
const reading = ref(false);
const readError = ref("");
let hintTimer: ReturnType<typeof setTimeout> | undefined;
let ticket = 0;

watch(
  () => props.url,
  async (url) => {
    clearTimeout(hintTimer);
    info.value = null;
    failed.value = "";
    slowHint.value = false;
    reader.value = null;
    readError.value = "";
    reading.value = false;
    emit("info", null);
    if (!url) return;
    const mine = ++ticket;
    loading.value = true;
    try {
      const got = await api().linkPreview(url, window.location.origin);
      if (mine !== ticket) return;
      info.value = got;
      emit("info", got);
      // Headers can say yes while the page still refuses to render in a frame.
      if (got.framable) hintTimer = setTimeout(() => (slowHint.value = true), 4000);
    } catch (e) {
      if (mine === ticket) failed.value = errorText(e);
    } finally {
      if (mine === ticket) loading.value = false;
    }
  },
  { immediate: true },
);

onBeforeUnmount(() => clearTimeout(hintTimer));

function onFrameLoad(): void {
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => (slowHint.value = true), 1500);
}

async function readWithPawn(): Promise<void> {
  const mine = ticket;
  reading.value = true;
  readError.value = "";
  try {
    const got = await api().linkRead(info.value?.url || props.url);
    if (mine === ticket) reader.value = got;
  } catch (e) {
    if (mine === ticket) readError.value = errorText(e);
  } finally {
    if (mine === ticket) reading.value = false;
  }
}

function onReaderClick(ev: MouseEvent, url: string): void {
  if (ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.button !== 0) return; // new tab as usual
  ev.preventDefault();
  emit("navigate", url);
}

defineExpose({ readWithPawn });
</script>

<template>
  <div class="lp-body">
    <div v-if="loading" class="lp-center">
      <q-spinner size="32px" color="primary" />
    </div>

    <!-- Reader view: the server browser's text and links. -->
    <div v-else-if="reader" class="lp-reader">
      <div class="lp-reader__head">
        <div class="text-overline text-muted">Read by Pawn's browser · {{ hostOf(reader.url) }}</div>
        <div class="text-h6">{{ reader.title || info?.title || hostOf(reader.url) }}</div>
        <div v-if="reader.challenge" class="lp-warn">
          <q-icon name="warning" size="16px" /> The site showed a bot check; the text may be incomplete.
        </div>
        <q-btn flat dense no-caps size="sm" icon="arrow_back" label="Back to preview" @click="reader = null" />
      </div>
      <div class="lp-reader__text">{{ reader.text || "(no text)" }}</div>
      <div v-if="reader.truncated" class="text-caption text-muted q-mt-sm">[… cut; open the page for the rest]</div>
      <q-expansion-item
        v-if="reader.links.length"
        dense
        class="q-mt-md"
        icon="link"
        :label="`Links on the page (${reader.links.length})`"
      >
        <ul class="lp-reader__links">
          <li v-for="[text, href] in reader.links" :key="href">
            <a :href="href" target="_blank" rel="noopener noreferrer" @click="onReaderClick($event, href)">{{ text }}</a>
            <span class="text-caption text-muted"> · {{ hostOf(href) }}</span>
          </li>
        </ul>
      </q-expansion-item>
    </div>

    <template v-else-if="info?.framable">
      <iframe
        :key="info.url"
        :src="info.url"
        class="lp-frame"
        sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-popups-to-escape-sandbox"
        referrerpolicy="no-referrer"
        @load="onFrameLoad"
      />
      <div v-if="slowHint" class="lp-hint">
        Page looks blank?
        <a href="#" @click.prevent="readWithPawn">{{ reading ? "Reading…" : "Read it with Pawn" }}</a>
        ·
        <a href="#" @click.prevent="emit('open-in-browser')">Open in browser</a>
        <span v-if="readError" class="text-negative"> · {{ readError }}</span>
      </div>
    </template>

    <div v-else class="lp-center">
      <q-card flat bordered class="lp-card">
        <q-img v-if="info?.image" :src="info.image" :ratio="1.91" referrerpolicy="no-referrer" />
        <q-card-section>
          <div class="text-overline text-muted">{{ info?.site_name || hostOf(url) }}</div>
          <div class="text-h6">{{ info?.title || hostOf(url) }}</div>
          <div v-if="info?.description" class="q-mt-sm">{{ info.description }}</div>
          <div class="q-mt-md text-caption text-muted">
            <q-icon name="info" size="14px" />
            {{ failed || info?.error || (info?.reason ? `Can't show it here: ${info.reason}.` : "Can't show it here.") }}
          </div>
          <div v-if="readError" class="q-mt-sm text-caption text-negative">{{ readError }}</div>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn
            flat
            no-caps
            icon="chrome_reader_mode"
            label="Read with Pawn"
            :loading="reading"
            @click="readWithPawn"
          >
            <q-tooltip>Pawn's server browser reads the page (no logins) and shows its text and links here</q-tooltip>
          </q-btn>
          <q-btn unelevated color="primary" no-caps icon="open_in_new" label="Open in browser" @click="emit('open-in-browser')" />
        </q-card-actions>
      </q-card>
    </div>
  </div>
</template>

<style scoped>
.lp-body {
  position: relative;
  height: 100%;
  min-height: 0;
  background: var(--pawn-bg);
}
.lp-frame {
  width: 100%;
  height: 100%;
  border: 0;
  background: #fff;
}
.lp-center {
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 16px;
  overflow: auto;
}
.lp-card {
  width: min(520px, 100%);
}
.lp-hint {
  position: absolute;
  right: 12px;
  bottom: 12px;
  padding: 4px 10px;
  border-radius: 12px;
  font-size: 12px;
  background: var(--pawn-tabbar);
  border: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
}
.lp-reader {
  height: 100%;
  overflow: auto;
  padding: 16px 24px 32px;
  max-width: 860px;
  margin: 0 auto;
}
.lp-reader__head {
  margin-bottom: 12px;
}
.lp-reader__text {
  white-space: pre-wrap;
  line-height: 1.5;
}
.lp-reader__links {
  padding-left: 20px;
  margin: 4px 0;
}
.lp-reader__links li {
  margin: 2px 0;
}
.lp-warn {
  margin: 4px 0;
  color: var(--q-warning);
}
.text-muted {
  color: var(--pawn-muted);
}
</style>
