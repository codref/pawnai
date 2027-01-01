<script setup lang="ts">
// The Browser tab: Pawn's two browsers on the server, shown live. Web is the
// one Pawn uses for the clear web (log it into sites there); Tor opens onion
// sites. Each keeps its own connection, so switching loses nothing. Files you
// download in either wait in the shelf below.
import { computed, onMounted, reactive, ref, watch } from "vue";
import { api, type BrowserDownload, type BrowserProfile } from "@/api";
import type { SegmentOption } from "@/lib/segment";
import { browserRoute } from "@/router";
import { useTabsStore } from "@/stores/tabs";
import BrowserView from "@/components/browser/BrowserView.vue";
import DownloadShelf from "@/components/browser/DownloadShelf.vue";
import SegmentedControl from "@/components/SegmentedControl.vue";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();

const shown = ref<BrowserProfile>(browserRoute.profile || "server");
/** Views that were opened: they stay connected in the background. */
const opened = reactive<Record<BrowserProfile, boolean>>({ server: false, tor: false });
const titles = reactive<Record<BrowserProfile, { title: string; busy: boolean }>>({
  server: { title: "Browser", busy: false },
  tor: { title: "Tor", busy: false },
});
const downloads = ref<BrowserDownload[]>([]);
const views = reactive<Partial<Record<BrowserProfile, InstanceType<typeof BrowserView>>>>({});

const options: SegmentOption<BrowserProfile>[] = [
  { value: "server", label: "Web", icon: "public", tooltip: "Pawn's browser for the web" },
  { value: "tor", label: "Tor", icon: "vpn_lock", tooltip: "Browse onion sites, and the web, over the server's Tor" },
];

watch(shown, (p) => (opened[p] = true), { immediate: true });
watch(
  () => browserRoute.seq,
  () => {
    if (browserRoute.profile) shown.value = browserRoute.profile;
  },
);
const status = computed(() => titles[shown.value]);
watch(status, (s) => tabs.setStatus(props.tabId, { title: s.title, busy: s.busy }), { immediate: true, deep: true });

/** The live view reports the downloads of its own browser. */
function onDownloads(profile: BrowserProfile, items: BrowserDownload[]): void {
  downloads.value = [...items, ...downloads.value.filter((d) => d.profile !== profile)].sort((a, b) => b.created - a.created);
}

onMounted(async () => {
  try {
    const held = await api().browserDownloads();
    const known = new Set(downloads.value.map((d) => d.id));
    downloads.value = [...downloads.value, ...held.filter((d) => !known.has(d.id))];
  } catch {
    /* the live view brings them once it connects */
  }
});

function gone(id: string): void {
  downloads.value = downloads.value.filter((d) => d.id !== id);
}

function cancel(id: string): void {
  const d = downloads.value.find((x) => x.id === id);
  if (d) views[d.profile]?.cancelDownload(id);
}

function setView(p: BrowserProfile, el: unknown): void {
  if (el) views[p] = el as InstanceType<typeof BrowserView>;
  else delete views[p];
}
</script>

<template>
  <div class="browser column no-wrap full-height">
    <template v-for="p in ['server', 'tor'] as const" :key="p">
      <BrowserView
        v-if="opened[p]"
        v-show="shown === p"
        :ref="(el) => setView(p, el)"
        class="col"
        :profile="p"
        :shown="shown === p"
        @status="(s) => Object.assign(titles[p], s)"
        @downloads="(items) => onDownloads(p, items)"
      >
        <template #switch>
          <SegmentedControl v-model="shown" size="sm" :options="options" aria-label="Browser" />
        </template>
      </BrowserView>
    </template>
    <DownloadShelf v-if="downloads.length" :items="downloads" @gone="gone" @cancel="cancel" />
  </div>
</template>

<style scoped>
.browser {
  min-height: 0;
}
</style>
