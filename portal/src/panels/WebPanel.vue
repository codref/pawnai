<script setup lang="ts">
// A pinned web page (tab kind `web`, ref = URL): the link preview as a tab, so
// a page can sit next to a chat. Links in its reader view open new web tabs.
import { ref } from "vue";
import { copyToClipboard, Notify } from "quasar";
import type { LinkPreview } from "@/api";
import { hostOf } from "@/lib/linkPreview";
import { isOnion } from "@/lib/onion";
import { openBrowser, openWeb } from "@/router";
import { useTabsStore } from "@/stores/tabs";
import LinkPreviewBody from "@/components/LinkPreviewBody.vue";

const props = defineProps<{ url: string; tabId: string }>();
const tabs = useTabsStore();
const info = ref<LinkPreview | null>(null);
const reload = ref(0);

function onInfo(i: LinkPreview | null): void {
  info.value = i;
  tabs.setStatus(props.tabId, { title: i?.title || hostOf(props.url) });
}

function openInBrowser(): void {
  const url = info.value?.url || props.url;
  if (isOnion(url)) openBrowser(url);
  else window.open(url, "_blank", "noopener,noreferrer");
}

async function copyLink(): Promise<void> {
  await copyToClipboard(info.value?.url || props.url);
  Notify.create({ message: "Link copied", timeout: 1200, position: "bottom-right" });
}
</script>

<template>
  <div class="web-panel column no-wrap full-height">
    <div class="web-panel__bar">
      <img v-if="info?.icon" :src="info.icon" class="web-panel__icon" alt="" referrerpolicy="no-referrer" />
      <q-icon v-else name="public" size="16px" />
      <div class="ellipsis web-panel__url text-caption">{{ info?.url || url }}</div>
      <q-btn flat dense round size="sm" icon="refresh" @click="reload++">
        <q-tooltip>Reload</q-tooltip>
      </q-btn>
      <q-btn flat dense round size="sm" icon="content_copy" @click="copyLink">
        <q-tooltip>Copy link</q-tooltip>
      </q-btn>
      <q-btn flat dense no-caps size="sm" icon="open_in_new" label="Open in browser" @click="openInBrowser" />
    </div>
    <LinkPreviewBody
      :key="reload"
      class="col"
      :url="url"
      @info="onInfo"
      @navigate="(u) => openWeb(u, { pin: true })"
      @open-in-browser="openInBrowser"
    />
  </div>
</template>

<style scoped>
.web-panel__bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 2px 8px;
  border-bottom: 1px solid var(--pawn-border);
  background: var(--pawn-tabbar);
  color: var(--pawn-muted);
}
.web-panel__icon {
  width: 16px;
  height: 16px;
  object-fit: contain;
}
.web-panel__url {
  flex: 1;
  min-width: 0;
}
</style>
