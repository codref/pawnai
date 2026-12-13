<script setup lang="ts">
// Settings → Browser extension: the build this server ships
// (browser-extension/pawn in its checkout), every Chrome/Edge install that
// reported in (POST /v1/extension/hello, every 30 s), whether each runs the
// same files, and a remote reload after an update was unpacked.
// "Latest" is a hash of the files, so an edit without a version bump shows.
import { computed, onMounted, onUnmounted, ref } from "vue";
import { Notify } from "quasar";
import { api, type ExtensionInstall, type ExtensionOverview } from "@/api";
import { notifyError } from "@/lib/errors";
import { fullTime, relativeTime } from "@/lib/time";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";

const emit = defineEmits<{ (e: "loading", on: boolean): void }>();

const data = ref<ExtensionOverview | null>(null);
const loading = ref(false);
const downloading = ref<"chrome" | "firefox" | null>(null);
// Install whose activity log is open.
const openLog = ref<string | null>(null);

function logTime(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}
let timer: ReturnType<typeof setInterval> | undefined;

async function refresh(): Promise<void> {
  if (loading.value) return;
  loading.value = true;
  emit("loading", true);
  try {
    data.value = await api().extensionOverview();
  } catch (e) {
    notifyError(e, "Could not load the browser extension status");
  } finally {
    loading.value = false;
    emit("loading", false);
  }
}
defineExpose({ refresh });

onMounted(() => {
  void refresh();
  timer = setInterval(() => {
    if (document.visibilityState === "visible") void refresh();
  }, 10_000);
});
onUnmounted(() => clearInterval(timer));

const online = computed(() => (data.value?.installs ?? []).filter((i) => i.online));
const outdatedOnline = computed(() => online.value.filter((i) => i.state === "outdated"));
const banner = computed<{ cls: string; icon: string; title: string; text: string }>(() => {
  if (!data.value) return { cls: "", icon: "", title: "", text: "" };
  if (!data.value.installs.length) {
    return {
      cls: "warn",
      icon: "extension_off",
      title: "No browser has reported in",
      text: "Install the extension below and set this server's URL and API token in its settings.",
    };
  }
  if (!online.value.length) {
    return {
      cls: "warn",
      icon: "cloud_off",
      title: "No browser is running the extension right now",
      text: "Installs report every 30 seconds while the browser is open.",
    };
  }
  if (outdatedOnline.value.length) {
    return {
      cls: "warn",
      icon: "update",
      title: `${outdatedOnline.value.length} running install${outdatedOnline.value.length === 1 ? " is" : "s are"} behind this server`,
      text: "Download the new build, unpack it over the old folder, then press Reload.",
    };
  }
  return {
    cls: "ok",
    icon: "verified",
    title: `${online.value.length} browser${online.value.length === 1 ? "" : "s"} running the latest build`,
    text: `v${data.value.latest.version}`,
  };
});

const STATE: Record<ExtensionInstall["state"], { kind: StatusKind; label: string }> = {
  current: { kind: "ok", label: "latest" },
  outdated: { kind: "warn", label: "outdated" },
  unknown: { kind: "neutral", label: "checking" },
};

function ago(iso: string | null | undefined): string {
  const r = relativeTime(iso);
  return !r ? "—" : r === "now" ? "just now" : `${r} ago`;
}

async function download(browser: "chrome" | "firefox"): Promise<void> {
  downloading.value = browser;
  try {
    const { blob, filename } = await api().extensionDownload(browser);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  } catch (e) {
    notifyError(e, "Could not download the extension");
  } finally {
    downloading.value = null;
  }
}

async function reload(i: ExtensionInstall): Promise<void> {
  try {
    await api().extensionReload(i.install_id);
    Notify.create({
      message: "Reload requested: the extension picks it up within 30 seconds",
      position: "bottom-right",
      timeout: 2500,
    });
    await refresh();
  } catch (e) {
    notifyError(e, "Could not request a reload");
  }
}

async function forget(i: ExtensionInstall): Promise<void> {
  try {
    await api().extensionForget(i.install_id);
    await refresh();
  } catch (e) {
    notifyError(e, "Could not remove the install");
  }
}
</script>

<template>
  <div v-if="!data" class="flex flex-center q-pa-lg"><q-spinner size="32px" /></div>
  <div v-else class="ext">
    <div class="banner q-mb-md" :class="banner.cls">
      <q-icon :name="banner.icon" size="22px" />
      <div class="col">
        <div class="banner-title">{{ banner.title }}</div>
        <div class="text-caption text-muted">{{ banner.text }}</div>
      </div>
    </div>

    <!-- ── what the server ships ── -->
    <div class="section-title">This server's build</div>
    <q-markup-table flat bordered dense class="q-mb-lg">
      <tbody>
        <tr><td class="text-muted">Version</td><td>v{{ data.latest.version }}</td></tr>
        <tr>
          <td class="text-muted">Files changed</td>
          <td :title="fullTime(data.latest.updated_at)">{{ ago(data.latest.updated_at) }}</td>
        </tr>
        <tr><td class="text-muted">Fingerprint</td><td class="mono">{{ data.latest.hash.slice(0, 12) }}</td></tr>
        <tr><td class="text-muted">Source</td><td class="mono">{{ data.latest.source }}</td></tr>
        <tr>
          <td class="text-muted">Download</td>
          <td>
            <q-btn
              unelevated
              no-caps
              dense
              color="primary"
              icon="download"
              label="Chrome / Edge"
              class="q-px-sm q-mr-sm"
              :loading="downloading === 'chrome'"
              @click="download('chrome')"
            />
            <q-btn
              flat
              no-caps
              dense
              icon="download"
              label="Firefox"
              class="q-px-sm"
              :loading="downloading === 'firefox'"
              @click="download('firefox')"
            />
          </td>
        </tr>
      </tbody>
    </q-markup-table>

    <!-- ── installs ── -->
    <div class="section-title">Browsers</div>
    <q-markup-table v-if="data.installs.length" flat bordered dense class="q-mb-lg">
      <thead>
        <tr>
          <th class="text-left">Browser</th>
          <th class="text-left">Version</th>
          <th class="text-left">Last seen</th>
          <th class="text-left">Lends to Pawn</th>
          <th />
        </tr>
      </thead>
      <tbody>
        <template v-for="i in data.installs" :key="i.install_id">
        <tr :class="{ offline: !i.online }">
          <td>
            <q-icon
              :name="i.online ? 'circle' : 'radio_button_unchecked'"
              size="10px"
              :class="i.online ? 'dot-on' : 'text-muted'"
              class="q-mr-xs"
            />
            {{ i.browser || "Unknown browser" }}
            <span v-if="i.platform" class="text-muted text-caption"> · {{ i.platform }}</span>
          </td>
          <td>
            v{{ i.version || "?" }}
            <StatusBadge :kind="STATE[i.state].kind" :label="STATE[i.state].label" class="q-ml-xs" />
            <StatusBadge v-if="i.reload_pending" kind="info" label="reload pending" busy class="q-ml-xs" />
            <div
              v-if="i.last_reload && !i.last_reload.took && !i.reload_pending && i.state === 'outdated'"
              class="text-caption text-warning"
              :title="i.last_reload.error || fullTime(i.last_reload.at)"
            >
              Chrome did not reload it ({{ ago(i.last_reload.at) }}): use the reload icon in chrome://extensions
            </div>
          </td>
          <td :title="fullTime(i.last_seen)">{{ i.online ? "now" : ago(i.last_seen) }}</td>
          <td>{{ i.lend ? "yes" : "no" }}</td>
          <td class="text-right nowrap">
            <q-btn
              flat
              dense
              no-caps
              icon="receipt_long"
              :label="`Activity${i.log?.length ? ` (${i.log.length})` : ''}`"
              :disable="!i.log?.length"
              @click="openLog = openLog === i.install_id ? null : i.install_id"
            >
              <q-tooltip>What the extension did lately (commands, tabs, Copilot's progress); no page content</q-tooltip>
            </q-btn>
            <q-btn
              flat
              dense
              no-caps
              icon="refresh"
              label="Reload"
              :disable="!i.online || i.reload_pending"
              @click="reload(i)"
            >
              <q-tooltip>Reload the extension in that browser so it runs the files now on disk</q-tooltip>
            </q-btn>
            <q-btn flat dense round icon="delete_outline" size="sm" @click="forget(i)">
              <q-tooltip>Forget this install (it reappears if it reports again)</q-tooltip>
            </q-btn>
          </td>
        </tr>
        <tr v-if="openLog === i.install_id" class="log-row">
          <td colspan="5">
            <ol class="ext-log">
              <li v-for="(e, n) in [...(i.log ?? [])].reverse()" :key="n" :class="`is-${e.level}`">
                <time :title="fullTime(e.at)">{{ logTime(e.at) }}</time>
                <span v-if="e.cmd" class="text-muted"> [{{ e.cmd.slice(0, 8) }}]</span>
                {{ e.msg }}
              </li>
            </ol>
          </td>
        </tr>
        </template>
      </tbody>
    </q-markup-table>
    <div v-else class="text-caption text-muted q-mb-lg">None yet.</div>

    <!-- ── how to install / update ── -->
    <div class="section-title">Install or update</div>
    <ol class="steps text-body2">
      <li>Download the Chrome / Edge zip and unpack it. Updating: unpack over the same folder.</li>
      <li>
        First time: open <span class="mono">chrome://extensions</span>, turn on <b>Developer mode</b>,
        <b>Load unpacked</b> and pick the <span class="mono">pawn-capture</span> folder.
      </li>
      <li>In the extension's rail (side panel) → ⚙ Settings, set this server's URL and your API token.</li>
      <li>After an update, press <b>Reload</b> above (or the reload icon in <span class="mono">chrome://extensions</span>).</li>
    </ol>
    <div class="text-caption text-muted">
      A browser running the extension from this checkout directly (Load unpacked on
      <span class="mono">browser-extension/pawn</span>) only needs Reload.
    </div>
  </div>
</template>

<style scoped>
.banner {
  display: flex;
  align-items: center;
  gap: 12px;
  border: 1px solid var(--pawn-border);
  border-left-width: 4px;
  border-radius: 8px;
  padding: 10px 14px;
}
.banner.ok {
  border-left-color: var(--pawn-ok);
}
.banner.ok > .q-icon {
  color: var(--pawn-ok);
}
.banner.warn {
  border-left-color: var(--pawn-warn);
}
.banner.warn > .q-icon {
  color: var(--pawn-warn);
}
.banner-title {
  font-weight: 600;
}
.section-title {
  font-weight: 600;
  margin-bottom: 6px;
}
.log-row > td {
  padding: 0 8px 8px;
}
.ext-log {
  list-style: none;
  margin: 0;
  padding: 8px;
  max-height: 320px;
  overflow: auto;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  font-family: var(--pawn-mono);
  font-size: 12px;
  line-height: 1.5;
  white-space: normal;
  overflow-wrap: anywhere;
}
.ext-log time {
  opacity: 0.6;
  font-variant-numeric: tabular-nums;
}
.ext-log .is-warn {
  color: var(--pawn-warn);
}
.ext-log .is-error {
  color: var(--pawn-danger);
}
.offline {
  opacity: 0.65;
}
.dot-on {
  color: var(--pawn-ok);
}
.nowrap {
  white-space: nowrap;
}
.steps {
  padding-left: 20px;
  margin: 0 0 8px;
}
.steps li {
  margin-bottom: 4px;
}
</style>
