<script setup lang="ts">
// Trail: the browsing history the browser companion records (every visit;
// the readable text of pages the user stayed on, searchable by meaning).
// Server side: pawn_server/core/web_trail.py, /v1/web/* (docs/BROWSER_COMPANION.md#trail).
import { computed, onMounted, ref, watch } from "vue";
import { api, type TrailConfig, type TrailPage, type TrailPageDetail, type TrailVisit } from "@/api";
import { confirmAction } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { openPreview } from "@/lib/linkPreview";
import { fullTime, relativeTime } from "@/lib/time";
import { clockLabel, dayTitle, dwellLabel, groupVisits, spanRange, type TrailSpan } from "@/lib/trail";
import { openSettings, openWeb } from "@/router";
import { useTabsStore } from "@/stores/tabs";

const props = defineProps<{ tabId: string }>();
const tabs = useTabsStore();

const SPANS: { id: TrailSpan; label: string }[] = [
  { id: "today", label: "Today" },
  { id: "week", label: "7 days" },
  { id: "month", label: "30 days" },
  { id: "all", label: "All" },
];

const span = ref<TrailSpan>("week");
const query = ref("");
const domain = ref("");
const visits = ref<TrailVisit[]>([]);
const results = ref<TrailPage[]>([]);
const config = ref<TrailConfig | null>(null);
const loading = ref(false);
const openId = ref("");
const detail = ref<TrailPageDetail | null>(null);

const searching = computed(() => query.value.trim().length > 0);
const days = computed(() => groupVisits(visits.value));
const pageCount = computed(() => new Set(visits.value.map((v) => v.page.id)).size);

async function load(): Promise<void> {
  loading.value = true;
  try {
    const range = { ...spanRange(span.value), domain: domain.value || undefined };
    if (searching.value) {
      results.value = await api().searchTrail(query.value.trim(), { ...range, limit: 50 });
    } else {
      visits.value = await api().listTrailVisits({ ...range, limit: 1000 });
    }
  } catch (e) {
    notifyError(e, "Trail");
  } finally {
    loading.value = false;
  }
}

let timer: ReturnType<typeof setTimeout> | undefined;
watch(query, () => {
  clearTimeout(timer);
  timer = setTimeout(() => void load(), 300);
});
watch([span, domain], () => void load());

function filterDomain(d: string): void {
  domain.value = domain.value === d ? "" : d;
}

async function toggleDetail(p: TrailPage): Promise<void> {
  if (openId.value === p.id) {
    openId.value = "";
    detail.value = null;
    return;
  }
  openId.value = p.id;
  detail.value = null;
  try {
    detail.value = await api().getTrailPage(p.id);
  } catch (e) {
    notifyError(e, "Page");
  }
}

async function removePage(p: TrailPage): Promise<void> {
  if (!(await confirmAction("Delete from history", `Delete every visit to “${p.title}” and the text kept for it?`))) return;
  try {
    await api().deleteTrailPage(p.id);
    visits.value = visits.value.filter((v) => v.page.id !== p.id);
    results.value = results.value.filter((r) => r.id !== p.id);
  } catch (e) {
    notifyError(e, "Delete page");
  }
}

async function forget(body: { domain?: string; from?: string; to?: string }, what: string): Promise<void> {
  if (!(await confirmAction("Forget history", `Forget ${what}? Visits and the page text kept for them are deleted.`, "Forget"))) return;
  try {
    const got = await api().forgetTrail(body);
    tabsNotice(`Forgot ${got.visits} visit(s), ${got.pages} page(s)`);
    await load();
  } catch (e) {
    notifyError(e, "Forget");
  }
}

function forgetDay(day: { key: string; start: string }): void {
  const end = new Date(day.start);
  end.setDate(end.getDate() + 1);
  void forget({ from: day.start, to: end.toISOString() }, `everything from ${dayTitle(day.key)}`);
}

function forgetLastHour(): void {
  const to = new Date();
  const from = new Date(to.getTime() - 3600_000);
  void forget({ from: from.toISOString(), to: to.toISOString() }, "the last hour");
}

function forgetDomain(d: string): void {
  void forget({ domain: d }, `every visit to ${d}`);
}

const notice = ref("");
function tabsNotice(text: string): void {
  notice.value = text;
  setTimeout(() => (notice.value = ""), 4000);
}

onMounted(async () => {
  tabs.setStatus(props.tabId, { title: "Trail" });
  void load();
  try {
    config.value = await api().trailConfig();
  } catch {
    config.value = null;
  }
});
</script>

<template>
  <div class="trail column no-wrap full-height">
    <header class="tr-head row items-center no-wrap q-px-md q-py-sm">
      <span class="tr-title">TRAIL</span>
      <span class="tr-sub q-ml-sm">
        <template v-if="searching">{{ results.length }} {{ results.length === 1 ? "page" : "pages" }}, best first</template>
        <template v-else>{{ visits.length }} visits · {{ pageCount }} pages</template>
      </span>
      <q-space />
      <q-input
        v-model="query"
        dense
        outlined
        clearable
        class="tr-search"
        placeholder="Words, or what the page was about"
        @clear="query = ''"
      >
        <template #prepend><q-icon name="search" size="xs" /></template>
      </q-input>
      <q-btn flat dense round icon="refresh" aria-label="Refresh" :loading="loading" class="q-ml-xs" @click="load()" />
      <q-btn flat dense round icon="auto_delete" aria-label="Forget">
        <q-tooltip>Forget…</q-tooltip>
        <q-menu anchor="bottom right" self="top right">
          <q-list dense style="min-width: 200px">
            <q-item v-close-popup clickable @click="forgetLastHour">
              <q-item-section>The last hour</q-item-section>
            </q-item>
            <q-item v-if="domain" v-close-popup clickable @click="forgetDomain(domain)">
              <q-item-section>Every visit to {{ domain }}</q-item-section>
            </q-item>
            <q-separator />
            <q-item v-close-popup clickable @click="openSettings()">
              <q-item-section>Retention and never-record list…</q-item-section>
            </q-item>
          </q-list>
        </q-menu>
      </q-btn>
    </header>

    <div class="tr-filters row items-center no-wrap q-px-md q-py-xs">
      <q-btn-toggle
        v-model="span"
        dense
        flat
        no-caps
        size="sm"
        toggle-color="primary"
        :options="SPANS.map((s) => ({ value: s.id, label: s.label }))"
      />
      <q-chip v-if="domain" dense removable size="sm" icon="public" class="q-ml-sm" @remove="domain = ''">{{ domain }}</q-chip>
      <q-space />
      <span v-if="notice" class="text-caption text-positive">{{ notice }}</span>
    </div>

    <q-banner v-if="config && !config.enabled" dense class="tr-banner q-mx-md q-mt-sm">
      Recording is off on the server: the extension sends nothing new.
      <template #action><q-btn flat dense no-caps label="Settings" @click="openSettings()" /></template>
    </q-banner>

    <div class="tr-scroll col">
      <!-- search results -->
      <template v-if="searching">
        <div v-if="!results.length && !loading" class="tr-empty">No visited page matches.</div>
        <div v-for="p in results" :key="p.id" class="tr-row tr-result">
          <div class="row no-wrap items-start">
            <div class="col tr-main" @click="openPreview(p.open_url)">
              <div class="tr-page">{{ p.title }}</div>
              <div v-if="p.snippet" class="tr-snippet">{{ p.snippet }}</div>
              <div class="tr-meta">
                <a href="#" class="tr-domain" @click.stop.prevent="filterDomain(p.domain)">{{ p.domain }}</a>
                · last {{ relativeTime(p.last_seen) }}<q-tooltip>{{ fullTime(p.last_seen) }}</q-tooltip>
                · {{ p.visit_count }}× · {{ dwellLabel(p.dwell_total_s) }}
              </div>
            </div>
            <span class="tr-actions row no-wrap">
              <q-btn flat dense round size="sm" icon="notes" aria-label="Details" @click="toggleDetail(p)" />
              <q-btn flat dense round size="sm" icon="tab" aria-label="Open in a tab" @click="openWeb(p.open_url, { pin: true })" />
              <q-btn flat dense round size="sm" icon="delete" aria-label="Delete from history" @click="removePage(p)" />
            </span>
          </div>
          <div v-if="openId === p.id" class="tr-detail">
            <q-spinner v-if="!detail" size="16px" />
            <template v-else>
              <div class="tr-meta">
                First seen {{ fullTime(detail.first_seen) }} ·
                {{ detail.visits.length }} recent visits: {{ detail.visits.slice(0, 6).map((v) => fullTime(v.visited_at)).join(", ") }}
              </div>
              <pre v-if="detail.text" class="tr-text">{{ detail.text.slice(0, 2000) }}{{ detail.text.length > 2000 ? "…" : "" }}</pre>
              <div v-else class="tr-meta">No text kept (you did not stay long enough).</div>
            </template>
          </div>
        </div>
      </template>

      <!-- timeline -->
      <template v-else>
        <div v-if="!days.length && !loading" class="tr-empty">
          <q-icon name="route" size="lg" />
          <div class="q-mt-sm">
            Nothing recorded {{ span === "today" ? "today" : "in this range" }}. The Pawn Companion extension records
            pages while its <b>Recording</b> switch is on.
          </div>
        </div>
        <section v-for="d in days" :key="d.key" class="tr-day">
          <div class="tr-day-head row items-center no-wrap">
            <span class="tr-day-title">{{ dayTitle(d.key) }}</span>
            <span class="tr-meta q-ml-sm">{{ d.visits }} visits · {{ d.rows.length }} pages</span>
            <q-space />
            <q-btn flat dense no-caps size="sm" icon="auto_delete" label="Forget day" class="tr-day-forget" @click="forgetDay(d)" />
          </div>
          <div v-for="r in d.rows" :key="r.page.id" class="tr-row">
            <div class="row no-wrap items-center">
              <span class="tr-time">{{ clockLabel(r.at) }}</span>
              <div class="col tr-main ellipsis" @click="openPreview(r.page.open_url)">
                <span class="tr-page">{{ r.page.title }}</span>
                <a href="#" class="tr-domain q-ml-sm" @click.stop.prevent="filterDomain(r.page.domain)">{{ r.page.domain }}</a>
              </div>
              <q-icon v-if="r.page.has_text" name="article" size="14px" class="tr-hint q-mr-xs">
                <q-tooltip>Text kept: searchable by meaning</q-tooltip>
              </q-icon>
              <span class="tr-meta q-mr-sm">{{ r.count > 1 ? `${r.count}× · ` : "" }}{{ dwellLabel(r.dwell) }}</span>
              <span class="tr-actions row no-wrap">
                <q-btn flat dense round size="sm" icon="notes" aria-label="Details" @click="toggleDetail(r.page)" />
                <q-btn flat dense round size="sm" icon="tab" aria-label="Open in a tab" @click="openWeb(r.page.open_url, { pin: true })" />
                <q-btn flat dense round size="sm" icon="open_in_new" aria-label="Open in browser" :href="r.page.open_url" target="_blank" rel="noopener" />
                <q-btn flat dense round size="sm" icon="delete" aria-label="Delete from history" @click="removePage(r.page)" />
              </span>
            </div>
            <div v-if="openId === r.page.id" class="tr-detail">
              <q-spinner v-if="!detail" size="16px" />
              <template v-else>
                <div class="tr-meta">
                  {{ detail.visit_count }} visits since {{ fullTime(detail.first_seen) }} · {{ dwellLabel(detail.dwell_total_s) }} in front
                </div>
                <pre v-if="detail.text" class="tr-text">{{ detail.text.slice(0, 2000) }}{{ detail.text.length > 2000 ? "…" : "" }}</pre>
                <div v-else class="tr-meta">No text kept (you did not stay long enough).</div>
              </template>
            </div>
          </div>
        </section>
      </template>
    </div>
  </div>
</template>

<style scoped>
.trail {
  min-height: 0;
}
.tr-head {
  border-bottom: 1px solid var(--pawn-border);
  font-family: var(--pawn-mono, ui-monospace, monospace);
  gap: 4px;
}
.tr-title {
  color: var(--pawn-neon);
  letter-spacing: 0.18em;
  font-size: 13px;
}
.tr-sub,
.tr-meta,
.tr-time {
  color: var(--pawn-muted);
  font-size: 12px;
}
.tr-time {
  width: 48px;
  flex: none;
  font-family: var(--pawn-mono, ui-monospace, monospace);
}
.tr-search {
  width: 300px;
}
.tr-filters {
  border-bottom: 1px solid var(--pawn-border);
}
.tr-banner {
  background: var(--pawn-chip);
  border-left: 3px solid var(--pawn-warn);
}
.tr-scroll {
  overflow: auto;
  min-height: 0;
  padding: 8px 16px 24px;
}
.tr-empty {
  text-align: center;
  color: var(--pawn-muted);
  margin-top: 48px;
}
.tr-day {
  margin-bottom: 14px;
}
.tr-day-head {
  border-bottom: 1px solid var(--pawn-border);
  padding: 2px 0;
}
.tr-day-title {
  font-weight: 600;
}
.tr-day-forget {
  color: var(--pawn-muted);
  opacity: 0;
}
.tr-day-head:hover .tr-day-forget {
  opacity: 1;
}
.tr-row {
  padding: 4px 0;
  border-bottom: 1px dashed var(--pawn-border);
}
.tr-row:last-child {
  border-bottom: none;
}
.tr-result {
  padding: 8px 0;
}
.tr-main {
  cursor: pointer;
  min-width: 0;
}
.tr-main:hover .tr-page {
  color: var(--pawn-neon);
}
.tr-page {
  font-weight: 500;
}
.tr-snippet {
  color: var(--pawn-muted);
  font-size: 13px;
  margin-top: 2px;
}
.tr-domain {
  color: var(--pawn-muted);
  font-size: 12px;
  text-decoration: none;
}
.tr-domain:hover {
  color: var(--pawn-neon);
}
.tr-hint {
  color: var(--pawn-muted);
}
.tr-actions {
  opacity: 0;
  transition: opacity 0.12s;
}
.tr-row:hover .tr-actions,
.tr-actions:focus-within {
  opacity: 1;
}
.tr-detail {
  margin: 4px 0 4px 48px;
  padding: 6px 10px;
  border-left: 2px solid var(--pawn-border);
}
.tr-text {
  white-space: pre-wrap;
  font-family: inherit;
  font-size: 13px;
  margin: 6px 0 0;
  max-height: 260px;
  overflow: auto;
}
</style>
