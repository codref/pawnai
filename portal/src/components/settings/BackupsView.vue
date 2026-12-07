<script setup lang="ts">
// Diagnostics → Backups: last backup, "Back up now", the run history and the
// archives on disk / in the backup bucket. Restores are CLI-only
// (pawn-server backup restore, docs/BACKUP.md).
import { computed, onMounted, onUnmounted, ref } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type BackupRunRow, type BackupsPayload, type BackupSection } from "@/api";
import { notifyError } from "@/lib/errors";
import { fullTime, relativeTime } from "@/lib/time";
import { humanBytes } from "@/lib/bytes";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";

const emit = defineEmits<{
  (e: "loading", on: boolean): void;
  (e: "open-setting", path: string): void;
}>();

const data = ref<BackupsPayload | null>(null);
const loading = ref(false);
const starting = ref(false);
let timer: ReturnType<typeof setInterval> | undefined;

async function refresh(): Promise<void> {
  if (loading.value) return;
  loading.value = true;
  emit("loading", true);
  try {
    data.value = await api().settingsBackups();
  } catch (e) {
    notifyError(e, "Could not load backups");
  } finally {
    loading.value = false;
    emit("loading", false);
  }
}
defineExpose({ refresh });

onMounted(() => {
  void refresh();
  // Poll fast while a backup runs, slowly otherwise.
  let tick = 0;
  timer = setInterval(() => {
    tick += 1;
    if (document.visibilityState !== "visible") return;
    if (data.value?.running || tick % 6 === 0) void refresh();
  }, 5_000);
});
onUnmounted(() => clearInterval(timer));

async function backUpNow(): Promise<void> {
  starting.value = true;
  try {
    await api().startBackup();
    Notify.create({ message: "Backup started", position: "bottom-right", timeout: 1800 });
    await refresh();
  } catch (e) {
    if (e instanceof HttpError && e.status === 409) {
      Notify.create({ message: "A backup is already running", position: "bottom-right", timeout: 2500 });
    } else {
      notifyError(e, "Could not start the backup");
    }
  } finally {
    starting.value = false;
  }
}

const KIND: Record<string, StatusKind> = { ok: "ok", failed: "danger", running: "info" };
const kind = (s: string): StatusKind => KIND[s] ?? "neutral";

const lastOk = computed<BackupRunRow | null>(() => data.value?.runs.find((r) => r.status === "ok") ?? null);
const lastAgeHours = computed(() => {
  const r = lastOk.value;
  if (!r) return null;
  const t = Date.parse(r.finished_at ?? r.started_at ?? "");
  return Number.isNaN(t) ? null : (Date.now() - t) / 3_600_000;
});
const stale = computed(
  () => !lastOk.value || (lastAgeHours.value !== null && lastAgeHours.value > (data.value?.config.max_age_hours ?? 36)),
);

const progress = computed(() => (data.value?.progress ?? {}) as Record<string, unknown>);
const PHASES: Record<string, string> = {
  db: "Dumping the database",
  vault: "Copying the vault bucket",
  audio: "Copying the audio bucket",
  state: "Archiving the state dir",
  matrix_store: "Archiving the Matrix store",
  browser: "Archiving the server browser",
  files: "Adding TLS / config files",
  manifest: "Writing the manifest",
  upload: "Uploading to the backup bucket",
};

const includes = computed(() =>
  Object.entries(data.value?.config.include ?? {}).map(([k, on]) => ({ k, on })),
);

function sectionText(sections: Record<string, BackupSection> | undefined): string {
  return Object.entries(sections ?? {})
    .map(([name, s]) => {
      const n = s.objects ?? (typeof s.files === "number" ? s.files : undefined) ?? s.tables;
      const parts = [n !== undefined ? `${n.toLocaleString()}` : "", s.bytes !== undefined ? humanBytes(s.bytes) : ""].filter(Boolean);
      return `${name}${parts.length ? ` (${parts.join(", ")})` : ""}`;
    })
    .join(" · ");
}

function took(r: BackupRunRow): string {
  const a = Date.parse(r.started_at ?? "");
  const b = Date.parse(r.finished_at ?? "");
  if (Number.isNaN(a) || Number.isNaN(b)) return "—";
  const s = Math.round((b - a) / 1000);
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.round(s / 60)}m` : `${(s / 3600).toFixed(1)}h`;
}

function ago(iso: string | null | undefined): string {
  const r = relativeTime(iso);
  return !r ? "—" : r === "now" ? "just now" : `${r} ago`;
}
</script>

<template>
  <div v-if="!data" class="flex flex-center q-pa-lg"><q-spinner size="32px" /></div>
  <div v-else class="backups">
    <!-- ── banner ── -->
    <div class="banner q-mb-md" :class="data.running ? 'run' : stale ? 'warn' : 'ok'">
      <q-icon :name="data.running ? 'sync' : stale ? 'warning' : 'verified'" size="22px" :class="{ spin: data.running }" />
      <div class="col">
        <template v-if="data.running">
          <div class="banner-title">{{ PHASES[String(progress.phase ?? "")] ?? "Backing up" }}…</div>
          <div class="text-caption text-muted">
            {{ humanBytes(Number(progress.bytes ?? 0)) }} archived
            <template v-if="progress.objects">· {{ Number(progress.objects).toLocaleString() }} objects</template>
            <template v-if="progress.files">· {{ Number(progress.files).toLocaleString() }} files</template>
          </div>
        </template>
        <template v-else-if="lastOk">
          <div class="banner-title">Last backup {{ ago(lastOk.finished_at ?? lastOk.started_at) }}</div>
          <div class="text-caption text-muted">
            {{ humanBytes(lastOk.size_bytes) }} · {{ lastOk.trigger }}
            <template v-if="lastOk.remote_uri"> · copied to {{ lastOk.remote_uri }}</template>
            <template v-if="stale"> · older than {{ data.config.max_age_hours }} h</template>
          </div>
        </template>
        <template v-else>
          <div class="banner-title">No backup yet</div>
          <div class="text-caption text-muted">Nothing protects the database, buckets or chat memory until one runs.</div>
        </template>
      </div>
      <q-btn
        unelevated
        no-caps
        color="primary"
        icon="backup"
        label="Back up now"
        :loading="starting"
        :disable="data.running"
        @click="backUpNow"
      />
    </div>

    <!-- ── config summary ── -->
    <q-markup-table flat bordered dense class="q-mb-lg">
      <tbody>
        <tr>
          <td class="text-muted">Schedule</td>
          <td>
            <template v-if="data.config.enabled">
              <span class="mono">{{ data.config.cron }}</span> ({{ data.config.timezone }})
              <template v-if="data.next_fire"> · next <span :title="fullTime(data.next_fire)">{{ fullTime(data.next_fire) }}</span></template>
            </template>
            <template v-else>
              off — <a href="#" class="link" @click.prevent="emit('open-setting', 'backup.enabled')">turn on scheduled backups</a>
            </template>
          </td>
        </tr>
        <tr><td class="text-muted">Folder</td><td class="mono">{{ data.config.dir }}</td></tr>
        <tr>
          <td class="text-muted">Off-box copy</td>
          <td>
            <span v-if="data.config.remote" class="mono">{{ data.config.remote }}</span>
            <span v-else class="text-muted">none (set backup.s3.bucket in pawnai.yaml)</span>
          </td>
        </tr>
        <tr>
          <td class="text-muted">Retention</td>
          <td>keep {{ data.config.keep_last || "all" }} local<template v-if="data.config.remote">, {{ data.config.remote_keep_last || "all" }} remote</template></td>
        </tr>
        <tr><td class="text-muted">Database dump</td><td class="mono">{{ data.config.pg_dump }}</td></tr>
        <tr>
          <td class="text-muted">Includes</td>
          <td>
            <span v-for="i in includes" :key="i.k" class="inc" :class="{ off: !i.on }">{{ i.k }}</span>
            <a href="#" class="link text-caption q-ml-sm" @click.prevent="emit('open-setting', 'backup.include.db')">Edit</a>
          </td>
        </tr>
      </tbody>
    </q-markup-table>

    <!-- ── runs ── -->
    <div class="sub-label">Runs</div>
    <q-markup-table v-if="data.runs.length" flat bordered dense class="q-mb-lg">
      <thead>
        <tr><th class="text-left">Started</th><th class="text-left">Trigger</th><th class="text-left">Status</th><th class="text-right">Size</th><th class="text-right">Took</th><th class="text-left">Contents</th></tr>
      </thead>
      <tbody>
        <tr v-for="r in data.runs" :key="r.id">
          <td :title="fullTime(r.started_at)">{{ ago(r.started_at) }}</td>
          <td>{{ r.trigger }}</td>
          <td><StatusBadge :kind="kind(r.status)" :label="r.status" :busy="r.status === 'running'" /></td>
          <td class="text-right">{{ r.size_bytes ? humanBytes(r.size_bytes) : "—" }}</td>
          <td class="text-right">{{ took(r) }}</td>
          <td>
            <div class="text-caption">{{ sectionText(r.sections) }}</div>
            <div v-if="r.error" class="text-caption text-negative ellipsis-2-lines" :title="r.error">{{ r.error }}</div>
            <div v-if="r.warnings.length" class="text-caption text-warning" :title="r.warnings.join('\n')">
              {{ r.warnings.length }} warning{{ r.warnings.length === 1 ? "" : "s" }}
            </div>
          </td>
        </tr>
      </tbody>
    </q-markup-table>
    <div v-else class="text-caption text-muted q-mb-lg">No runs recorded yet.</div>

    <!-- ── archives ── -->
    <div class="sub-label">Archives on the server</div>
    <q-markup-table v-if="data.local.length" flat bordered dense class="q-mb-lg">
      <tbody>
        <tr v-for="a in data.local" :key="a.name">
          <td class="mono">{{ a.name }}</td>
          <td class="text-right">{{ humanBytes(a.size_bytes) }}</td>
          <td class="text-caption">{{ sectionText(a.sections) }}</td>
        </tr>
      </tbody>
    </q-markup-table>
    <div v-else class="text-caption text-muted q-mb-lg">None in {{ data.config.dir }}.</div>

    <template v-if="data.config.remote">
      <div class="sub-label">Archives in the backup bucket</div>
      <div v-if="data.remote_error" class="text-caption text-negative q-mb-lg">{{ data.remote_error }}</div>
      <q-markup-table v-else-if="data.remote.length" flat bordered dense class="q-mb-lg">
        <tbody>
          <tr v-for="a in data.remote" :key="a.name">
            <td class="mono">{{ a.name }}</td>
            <td class="text-right">{{ humanBytes(a.size_bytes) }}</td>
            <td :title="fullTime(a.modified_at)">{{ ago(a.modified_at) }}</td>
          </tr>
        </tbody>
      </q-markup-table>
      <div v-else class="text-caption text-muted q-mb-lg">None yet.</div>
    </template>

    <div class="text-caption text-muted">
      Every archive is a full copy (database dump, buckets, state dir) with a checksummed manifest.
      Check one with <span class="mono">pawn-server backup verify &lt;file&gt;</span>; restore with
      <span class="mono">pawn-server backup restore &lt;file&gt; --confirm</span> (CLI only, see docs/BACKUP.md).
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
.banner.run {
  border-left-color: var(--q-primary);
}
.banner.run > .q-icon {
  color: var(--q-primary);
}
.banner-title {
  font-weight: 600;
}
.spin {
  animation: spin 1.2s linear infinite;
}
@keyframes spin {
  to {
    transform: rotate(-360deg);
  }
}
@media (prefers-reduced-motion: reduce) {
  .spin {
    animation: none;
  }
}
.inc {
  display: inline-block;
  font-family: var(--pawn-mono);
  font-size: 11px;
  border: 1px solid var(--pawn-border);
  border-radius: 4px;
  padding: 0 5px;
  margin: 1px 4px 1px 0;
}
.inc.off {
  opacity: 0.45;
  text-decoration: line-through;
}
.sub-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--pawn-muted);
  margin: 4px 0 8px;
}
.mono {
  font-family: var(--pawn-mono);
  font-size: 12px;
}
.link {
  color: var(--q-primary);
  text-decoration: none;
}
.link:hover {
  text-decoration: underline;
}
td {
  vertical-align: top;
}
</style>
