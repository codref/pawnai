<script setup lang="ts">
// Diagnostics → Storage & health: live health checks on top, then what the
// database, each S3 bucket and the local state dirs hold. The heavy part
// (bucket listings, directory walks) is cached server-side for an hour;
// Refresh recomputes it.
import { computed, onMounted, ref } from "vue";
import { api, type BucketStat, type HealthLevel, type StorageHealth } from "@/api";
import { notifyError } from "@/lib/errors";
import { fullTime, relativeTime } from "@/lib/time";
import { humanBytes } from "@/lib/bytes";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";

const emit = defineEmits<{
  (e: "loading", on: boolean): void;
  (e: "open-page", id: string): void;
}>();

const data = ref<StorageHealth | null>(null);
const loading = ref(false);

async function load(refresh: boolean): Promise<void> {
  if (loading.value) return;
  loading.value = true;
  emit("loading", true);
  try {
    data.value = await api().settingsStorage(refresh);
  } catch (e) {
    notifyError(e, "Could not load storage diagnostics");
  } finally {
    loading.value = false;
    emit("loading", false);
  }
}
/** The panel's refresh button recomputes the cached snapshot. */
async function refresh(): Promise<void> {
  await load(true);
}
defineExpose({ refresh });
onMounted(() => void load(false));

const LEVEL_ICON: Record<HealthLevel, string> = { ok: "check_circle", warn: "warning", fail: "error" };
const LEVEL_LABEL: Record<HealthLevel, string> = { ok: "Healthy", warn: "Needs attention", fail: "Problems found" };

const problems = computed(() => (data.value?.health ?? []).filter((c) => c.level !== "ok").length);

const ROLE_LABEL: Record<string, string> = {
  vault: "Vault bucket",
  audio: "Audio bucket",
  backup: "Backup bucket",
};
const ROLE_HINT: Record<string, string> = {
  vault: "Obsidian notes, Pawn/ output, library articles and media.",
  audio: "Session audio chunks, screenshots and uploads (queue topics included when they share the bucket).",
  backup: "Off-box copies of backup archives.",
};

function share(b: BucketStat, bytes: number): number {
  return b.bytes ? Math.max(1, Math.round((bytes / b.bytes) * 100)) : 0;
}

const db = computed(() => data.value?.database);
const totalTracked = computed(() => {
  const d = data.value;
  if (!d) return 0;
  return (
    (d.database.size_bytes ?? 0) +
    d.buckets.filter((b) => b.role !== "backup").reduce((n, b) => n + (b.bytes ?? 0), 0) +
    d.local.state_bytes
  );
});

const disks = computed(() => data.value?.local.disks ?? []);
function diskKind(ratio: number | null): StatusKind {
  if (ratio === null) return "neutral";
  return ratio < 0.03 ? "danger" : ratio < 0.1 ? "warn" : "ok";
}
</script>

<template>
  <div v-if="!data" class="flex flex-center q-pa-lg"><q-spinner size="32px" /></div>
  <div v-else class="storage">
    <!-- ── overall + checks ── -->
    <div class="overall q-mb-md" :class="data.overall">
      <q-icon :name="LEVEL_ICON[data.overall]" size="22px" />
      <div class="col">
        <div class="overall-title">{{ LEVEL_LABEL[data.overall] }}</div>
        <div class="text-caption text-muted">
          {{ problems ? `${problems} check${problems === 1 ? "" : "s"} need a look.` : "Every check passed." }}
          Pawn tracks {{ humanBytes(totalTracked) }} across the database, buckets and state dir.
        </div>
      </div>
    </div>
    <div class="checks q-mb-lg">
      <div v-for="c in data.health" :key="c.id" class="check" :class="c.level">
        <q-icon :name="LEVEL_ICON[c.level]" size="16px" class="check-icon" />
        <div class="col">
          <div class="check-title">{{ c.title }}</div>
          <div class="text-caption check-msg">{{ c.message }}</div>
        </div>
        <a v-if="c.page" href="#" class="link text-caption" @click.prevent="emit('open-page', c.page)">Open</a>
      </div>
    </div>

    <!-- ── database ── -->
    <div class="sub-label">Database</div>
    <div v-if="db && db.reachable" class="q-mb-lg">
      <div class="stats q-mb-sm">
        <div class="stat"><span>Size</span><b>{{ humanBytes(db.size_bytes) }}</b></div>
        <div class="stat"><span>Tables</span><b>{{ db.table_count ?? "—" }}</b></div>
        <div class="stat"><span>Rows (est.)</span><b>{{ (db.rows_estimate ?? 0).toLocaleString() }}</b></div>
        <div class="stat"><span>Connections</span><b>{{ db.connections ?? "—" }} / {{ db.max_connections ?? "—" }}</b></div>
        <div class="stat">
          <span>Cache hit</span><b>{{ db.cache_hit_ratio != null ? `${Math.round(db.cache_hit_ratio * 100)}%` : "—" }}</b>
        </div>
        <div class="stat">
          <span>Server</span><b class="mono">{{ (db.server_version ?? "?").split(" ")[0] }}</b>
          <small class="text-muted">pgvector {{ db.pgvector ?? "—" }}</small>
        </div>
        <div class="stat">
          <span>Migration</span>
          <b class="mono">{{ db.migration?.revision ?? "?" }}</b>
          <small v-if="db.migration?.head && db.migration.head !== db.migration.revision" class="text-warning">
            head {{ db.migration.head }}
          </small>
        </div>
      </div>
      <q-markup-table v-if="db.tables?.length" flat bordered dense>
        <thead>
          <tr>
            <th class="text-left">Largest tables</th>
            <th class="text-right">Rows</th>
            <th class="text-right">Data</th>
            <th class="text-right">Indexes</th>
            <th class="text-right">Total</th>
            <th class="text-right">Dead rows</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="t in db.tables" :key="t.name">
            <td class="mono">{{ t.name }}</td>
            <td class="text-right">{{ t.rows.toLocaleString() }}</td>
            <td class="text-right">{{ humanBytes(t.table_bytes) }}</td>
            <td class="text-right">{{ humanBytes(t.index_bytes) }}</td>
            <td class="text-right">{{ humanBytes(t.total_bytes) }}</td>
            <td class="text-right" :class="{ 'text-warning': t.live_rows > 1000 && t.dead_rows > t.live_rows * 0.2 }">
              {{ t.dead_rows.toLocaleString() }}
            </td>
          </tr>
        </tbody>
      </q-markup-table>
    </div>
    <div v-else class="text-caption text-negative q-mb-lg">{{ db?.error ?? "Database unreachable." }}</div>

    <!-- ── buckets ── -->
    <div class="sub-label">S3 storage</div>
    <div v-if="!data.buckets.length" class="text-caption text-muted q-mb-lg">No buckets configured.</div>
    <div class="buckets q-mb-lg">
      <div v-for="b in data.buckets" :key="b.role" class="bucket">
        <div class="row items-center no-wrap q-mb-xs">
          <div class="bucket-title">{{ ROLE_LABEL[b.role] ?? b.role }}</div>
          <q-space />
          <StatusBadge
            :kind="!b.reachable ? 'danger' : b.asymmetric_keys ? 'danger' : 'ok'"
            :label="!b.reachable ? 'unreachable' : b.asymmetric_keys ? 'asymmetric keys' : 'reachable'"
          />
        </div>
        <div class="text-caption text-muted q-mb-sm">{{ ROLE_HINT[b.role] ?? "" }}</div>
        <div class="kv"><span>Bucket</span><span class="mono">{{ b.bucket }}<template v-if="b.prefix">/{{ b.prefix }}</template></span></div>
        <div v-if="b.endpoint" class="kv"><span>Endpoint</span><span class="mono ellipsis" :title="b.endpoint">{{ b.endpoint }}</span></div>
        <template v-if="b.reachable">
          <div class="kv">
            <span>Objects</span>
            <span>{{ (b.objects ?? 0).toLocaleString() }}<template v-if="b.truncated">+ (stopped counting)</template></span>
          </div>
          <div class="kv"><span>Size</span><b>{{ humanBytes(b.bytes) }}</b></div>
          <div class="kv"><span>List latency</span><span>{{ b.latency_ms ?? "—" }} ms</span></div>
          <div class="kv"><span>Versioning</span><span>{{ b.versioning ?? "unknown" }}</span></div>
          <div class="kv">
            <span>Newest</span><span :title="fullTime(b.newest_at)">{{ b.newest_at ? relativeTime(b.newest_at) + " ago" : "—" }}</span>
          </div>
          <div class="kv">
            <span>Oldest</span><span :title="fullTime(b.oldest_at)">{{ b.oldest_at ? relativeTime(b.oldest_at) + " ago" : "—" }}</span>
          </div>
          <div v-if="b.breakdown?.length" class="q-mt-sm">
            <div v-for="g in b.breakdown" :key="g.group" class="bar-row" :title="`${g.objects} objects`">
              <span class="mono ellipsis bar-label">{{ g.group }}</span>
              <span class="bar"><span class="bar-fill" :style="{ width: share(b, g.bytes) + '%' }" /></span>
              <span class="bar-size">{{ humanBytes(g.bytes) }}</span>
            </div>
          </div>
          <div v-if="b.largest?.length" class="text-caption text-muted q-mt-sm">
            Largest: <span class="mono">{{ b.largest[0].key }}</span> ({{ humanBytes(b.largest[0].bytes) }})
          </div>
        </template>
        <div v-else class="text-caption text-negative ellipsis-2-lines" :title="b.error">{{ b.error }}</div>
      </div>
    </div>

    <!-- ── local ── -->
    <div class="sub-label">Server disk</div>
    <div class="buckets q-mb-md">
      <div v-for="(d, i) in disks" :key="i" class="bucket">
        <div class="row items-center no-wrap q-mb-xs">
          <div class="bucket-title">{{ d.paths.map((p) => p.label).join(" · ") }}</div>
          <q-space />
          <StatusBadge :kind="diskKind(d.free_ratio)" :label="d.free_ratio != null ? `${Math.round(d.free_ratio * 100)}% free` : '?'" />
        </div>
        <div class="bar q-my-xs"><span class="bar-fill" :style="{ width: Math.round((d.used_bytes / d.total_bytes) * 100) + '%' }" /></div>
        <div class="kv"><span>Free</span><b>{{ humanBytes(d.free_bytes) }}</b></div>
        <div class="kv"><span>Total</span><span>{{ humanBytes(d.total_bytes) }}</span></div>
        <div v-for="p in d.paths" :key="p.label" class="kv"><span>{{ p.label }}</span><span class="mono ellipsis" :title="p.path">{{ p.path }}</span></div>
      </div>
    </div>
    <q-markup-table flat bordered dense class="q-mb-md">
      <thead>
        <tr>
          <th class="text-left">State dir <span class="mono text-muted">{{ data.local.state_dir }}</span></th>
          <th class="text-right">Files</th>
          <th class="text-right">Size</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="e in data.local.state" :key="e.path">
          <td class="mono" :title="e.path">{{ e.name }}</td>
          <td class="text-right">{{ e.files.toLocaleString() }}</td>
          <td class="text-right">{{ humanBytes(e.bytes) }}</td>
        </tr>
        <tr v-for="e in data.local.other" :key="e.path" class="other-row">
          <td :title="e.path">{{ e.name }} <span class="mono text-muted text-caption">{{ e.path }}</span></td>
          <td class="text-right">{{ e.files.toLocaleString() }}</td>
          <td class="text-right">{{ humanBytes(e.bytes) }}</td>
        </tr>
      </tbody>
    </q-markup-table>
    <div class="text-caption text-muted">
      Sizes computed {{ relativeTime(data.computed_at) === "now" ? "just now" : relativeTime(data.computed_at) + " ago" }}
      in {{ (data.elapsed_ms / 1000).toFixed(1) }}s<template v-if="data.cached"> (cached; Refresh recomputes)</template>.
      Health checks are live.
    </div>
  </div>
</template>

<style scoped>
.overall {
  display: flex;
  align-items: center;
  gap: 12px;
  border: 1px solid var(--pawn-border);
  border-left-width: 4px;
  border-radius: 8px;
  padding: 10px 14px;
}
.overall.ok {
  border-left-color: var(--pawn-ok);
  color: inherit;
}
.overall.warn {
  border-left-color: var(--pawn-warn);
}
.overall.fail {
  border-left-color: var(--pawn-danger);
}
.overall.ok .q-icon {
  color: var(--pawn-ok);
}
.overall.warn .q-icon {
  color: var(--pawn-warn);
}
.overall.fail .q-icon {
  color: var(--pawn-danger);
}
.overall-title {
  font-weight: 600;
}
.checks {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 8px;
}
.check {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  padding: 8px 10px;
}
.check-icon {
  margin-top: 2px;
}
.check.ok .check-icon {
  color: var(--pawn-ok);
}
.check.warn .check-icon {
  color: var(--pawn-warn);
}
.check.fail .check-icon {
  color: var(--pawn-danger);
}
.check-title {
  font-weight: 500;
  font-size: 0.85rem;
}
.check-msg {
  color: var(--pawn-muted);
  word-break: break-word;
}
.stats {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
  gap: 8px;
}
.stat {
  display: flex;
  flex-direction: column;
  border: 1px solid var(--pawn-border);
  border-radius: 6px;
  padding: 6px 10px;
}
.stat > span {
  font-size: 0.7rem;
  color: var(--pawn-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.buckets {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
  gap: 12px;
}
.bucket {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 10px 12px;
  min-width: 0;
}
.bucket-title {
  font-weight: 500;
}
.kv {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  font-size: 0.8rem;
  min-width: 0;
}
.kv > span:first-child {
  color: var(--pawn-muted);
  flex: none;
}
.bar-row {
  display: grid;
  grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr) auto;
  align-items: center;
  gap: 8px;
  font-size: 0.75rem;
  margin-top: 2px;
}
.bar {
  display: block;
  height: 6px;
  border-radius: 3px;
  background: var(--pawn-border);
  overflow: hidden;
}
.bar-fill {
  display: block;
  height: 100%;
  background: var(--q-primary);
}
.bar-size {
  text-align: right;
  min-width: 56px;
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
.other-row td {
  color: var(--pawn-muted);
}
</style>
