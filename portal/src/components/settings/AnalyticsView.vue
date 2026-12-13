<script setup lang="ts">
// Diagnostics → Usage & analytics: tokens, models, where the tokens go, tool
// calls, agent runs, jobs and browser activity over a range. Backed by the
// usage ledger (pawn_agent/core/usage.py) plus tables that already record
// activity; see pawn_server/core/analytics.py and docs/PORTAL.md#analytics.
import { computed, onMounted, ref, watch } from "vue";
import {
  api,
  type AnalyticsCall,
  type AnalyticsCallsQuery,
  type AnalyticsPayload,
  type AnalyticsRange,
  type AnalyticsTotals,
} from "@/api";
import SegmentedControl from "@/components/SegmentedControl.vue";
import StatusBadge from "@/components/StatusBadge.vue";
import { notifyError } from "@/lib/errors";
import { loadString, saveString } from "@/lib/storage";
import { fullTime, relativeTime } from "@/lib/time";
import { openChat } from "@/router";

const emit = defineEmits<{ (e: "loading", on: boolean): void }>();

const RANGES: { value: AnalyticsRange; label: string }[] = [
  { value: "24h", label: "24 hours" },
  { value: "7d", label: "7 days" },
  { value: "30d", label: "30 days" },
  { value: "90d", label: "90 days" },
];
const saved = loadString("settings.analytics.range", "7d") as AnalyticsRange;
const range = ref<AnalyticsRange>(RANGES.some((r) => r.value === saved) ? saved : "7d");
const data = ref<AnalyticsPayload | null>(null);
const loading = ref(false);

async function load(refresh: boolean): Promise<void> {
  if (loading.value) return;
  loading.value = true;
  emit("loading", true);
  try {
    data.value = await api().settingsAnalytics(range.value, refresh);
  } catch (e) {
    notifyError(e, "Could not load usage analytics");
  } finally {
    loading.value = false;
    emit("loading", false);
  }
}
async function refresh(): Promise<void> {
  await load(true);
}
defineExpose({ refresh });
onMounted(() => void load(false));
watch(range, (r) => {
  saveString("settings.analytics.range", r);
  void load(false);
});

// ── formatting ──────────────────────────────────────────────────────────────

function compact(n: number | null | undefined): string {
  if (n === null || n === undefined) return "—";
  const a = Math.abs(n);
  if (a >= 1e9) return `${(n / 1e9).toFixed(a >= 1e10 ? 0 : 1)}B`;
  if (a >= 1e6) return `${(n / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`;
  if (a >= 1e4) return `${Math.round(n / 1e3)}k`;
  if (a >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}
function ms(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  if (v >= 60_000) return `${(v / 60_000).toFixed(1)} min`;
  if (v >= 1000) return `${(v / 1000).toFixed(v >= 10_000 ? 0 : 1)} s`;
  return `${Math.round(v)} ms`;
}
function secs(v: number | null | undefined): string {
  return v === null || v === undefined ? "—" : ms(v * 1000);
}
function pct(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  const p = v * 100;
  return `${p > 0 && p < 1 ? p.toFixed(1) : Math.round(p)}%`;
}
function cost(v: number | null | undefined): string {
  if (!v) return "0";
  return v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(2) : v.toFixed(v >= 0.01 ? 3 : 4);
}
function duration(s: number): string {
  if (s >= 3600) return `${(s / 3600).toFixed(1)} h`;
  if (s >= 60) return `${Math.round(s / 60)} min`;
  return `${s} s`;
}
function ago(iso: string | null | undefined): string {
  return iso ? `${relativeTime(iso)} ago` : "—";
}
function bucketLabel(iso: string): string {
  const d = new Date(iso);
  return data.value?.bucket === "hour"
    ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : d.toLocaleDateString([], { month: "short", day: "numeric" });
}

// ── headline tiles ──────────────────────────────────────────────────────────

interface Tile {
  key: string;
  label: string;
  value: string;
  hint: string;
  /** Relative change vs the previous period; null when not comparable. */
  delta: number | null;
  /** True when going up is bad (errors, cost). */
  upIsBad?: boolean;
}

function delta(key: keyof AnalyticsTotals): number | null {
  const d = data.value;
  if (!d) return null;
  const now = Number(d.totals[key] ?? 0);
  const before = d.previous[key];
  if (before === undefined || before === null || !Number(before)) return null;
  return (now - Number(before)) / Number(before);
}

const tiles = computed<Tile[]>(() => {
  const d = data.value;
  if (!d) return [];
  const t = d.totals;
  const out: Tile[] = [
    {
      key: "tokens",
      label: "Tokens",
      value: compact(t.tokens),
      hint: `${compact(t.prompt_tokens)} in · ${compact(t.completion_tokens)} out` +
        (t.reasoning_tokens ? ` · ${compact(t.reasoning_tokens)} reasoning` : ""),
      delta: delta("tokens"),
    },
    {
      key: "llm_calls",
      label: "LLM calls",
      value: compact(t.llm_calls),
      hint: `${t.llm_errors} failed · avg ${ms(t.avg_latency_ms)}`,
      delta: delta("llm_calls"),
    },
    {
      key: "turns",
      label: "Agent turns",
      value: compact(t.turns),
      hint: `${t.turn_failures} failed` + (t.step_limit_stops ? ` · ${t.step_limit_stops} hit the step limit` : ""),
      delta: delta("turns"),
    },
    {
      key: "tool_calls",
      label: "Tool calls",
      value: compact(t.tool_calls),
      hint: `${pct(t.tool_fail_rate)} failed`,
      delta: delta("tool_calls"),
    },
    {
      key: "browser",
      label: "Browser commands",
      value: compact(t.browser_commands ?? 0),
      hint: `${t.browser_failures ?? 0} failed · ${t.pulse_runs ?? 0} pulse runs`,
      delta: null,
    },
    {
      key: "jobs",
      label: "Background jobs",
      value: compact(t.jobs ?? 0),
      hint: `${t.workflow_actions ?? 0} workflow actions`,
      delta: null,
    },
  ];
  if (d.priced) {
    out.splice(1, 0, {
      key: "cost",
      label: "Est. cost",
      value: cost(t.cost),
      hint: "Priced models only (price_input / price_output per 1M tokens)",
      delta: delta("cost"),
      upIsBad: true,
    });
  }
  return out;
});

function deltaText(v: number): string {
  const p = Math.round(v * 100);
  return `${p > 0 ? "+" : ""}${p}%`;
}

// ── tokens over time (stacked bars) ─────────────────────────────────────────

const SERIES_COLORS = ["neon", "hot", "toxic", "volt", "violet", "steel"];
function seriesColor(i: number, name: string): string {
  return `var(--pawn-sw-${name === "other" ? "steel" : SERIES_COLORS[i % SERIES_COLORS.length]})`;
}

const CHART_H = 140;
const chartMax = computed(() => {
  const d = data.value;
  if (!d) return 0;
  return Math.max(0, ...d.series.map((p) => Object.values(p.tokens).reduce((a, b) => a + b, 0)));
});
const bars = computed(() => {
  const d = data.value;
  if (!d || !d.series.length) return [];
  const max = chartMax.value || 1;
  const w = 100 / d.series.length;
  return d.series.map((p, i) => {
    let y = CHART_H;
    const segs = d.series_models.map((m, j) => {
      const v = p.tokens[m] ?? 0;
      const h = (v / max) * (CHART_H - 4);
      y -= h;
      return { model: m, v, y, h, color: seriesColor(j, m) };
    });
    return { i, x: i * w, w, point: p, segs, total: segs.reduce((a, s) => a + s.v, 0) };
  });
});
const hover = ref<number | null>(null);
const hovered = computed(() => (hover.value === null ? null : (bars.value[hover.value] ?? null)));
const xTicks = computed(() => {
  const b = bars.value;
  if (!b.length) return [];
  const every = Math.max(1, Math.ceil(b.length / 7));
  return b.filter((_, i) => i % every === 0).map((bar) => ({ x: bar.x + bar.w / 2, label: bucketLabel(bar.point.t) }));
});

// ── tables ──────────────────────────────────────────────────────────────────

const sourceMax = computed(() => Math.max(1, ...(data.value?.sources ?? []).map((s) => s.tokens)));
const browserCommands = computed(() => (data.value?.browser.commands ?? []).filter((c) => c.browser));
const deviceCommands = computed(() => (data.value?.browser.commands ?? []).filter((c) => !c.browser));
const hostMax = computed(() => Math.max(1, ...(data.value?.browser.trail.top_hosts ?? []).map((h) => h.dwell_s)));

function statusEntries(m: Record<string, number>): [string, number][] {
  return Object.entries(m).sort((a, b) => b[1] - a[1]);
}
function statusKind(s: string): "ok" | "danger" | "warn" | "neutral" {
  if (["done", "ok", "completed", "approved"].includes(s)) return "ok";
  if (["failed", "error", "denied"].includes(s)) return "danger";
  if (["expired", "cancelled", "rejected"].includes(s)) return "warn";
  return "neutral";
}

// ── drill-down ──────────────────────────────────────────────────────────────

const drawer = ref(false);
const drawerTitle = ref("");
const drawerQuery = ref<AnalyticsCallsQuery>({});
const calls = ref<AnalyticsCall[]>([]);
const callsLoading = ref(false);

async function drill(title: string, q: AnalyticsCallsQuery): Promise<void> {
  drawerTitle.value = title;
  drawerQuery.value = { ...q, range: range.value };
  drawer.value = true;
  calls.value = [];
  callsLoading.value = true;
  try {
    calls.value = (await api().settingsAnalyticsCalls(drawerQuery.value)).items;
  } catch (e) {
    notifyError(e, "Could not load the calls");
  } finally {
    callsLoading.value = false;
  }
}
const drawerKind = computed(() => drawerQuery.value.kind ?? "llm");

function openRunChat(chatId: string | null): void {
  if (!chatId) return;
  drawer.value = false;
  openChat(chatId, { pin: true });
}
</script>

<template>
  <div v-if="!data" class="flex flex-center q-pa-lg"><q-spinner size="32px" /></div>
  <div v-else class="analytics">
    <!-- ── range + recording state ── -->
    <div class="row items-center q-gutter-sm q-mb-md no-wrap header">
      <SegmentedControl v-model="range" :options="RANGES" size="sm" aria-label="Range" />
      <q-space />
      <div class="text-caption text-muted ellipsis">
        <template v-if="data.ledger_since">Recording since {{ fullTime(data.ledger_since) }}</template>
        <template v-else>No usage recorded yet</template>
        · {{ data.timezone }}
      </div>
    </div>
    <q-banner v-if="!data.recording" dense class="pawn-banner warn q-mb-md">
      Usage recording is off (Settings → Portal → Record usage). Tokens and tool calls below stop at the moment it was
      turned off; runs, jobs and browser activity still count.
    </q-banner>

    <!-- ── tiles ── -->
    <div class="tiles q-mb-lg">
      <div v-for="t in tiles" :key="t.key" class="tile" :title="t.hint">
        <span class="tile-label">{{ t.label }}</span>
        <b class="tile-value">{{ t.value }}</b>
        <span class="tile-hint ellipsis">{{ t.hint }}</span>
        <span
          v-if="t.delta !== null"
          class="tile-delta"
          :class="{ up: t.delta > 0, down: t.delta < 0, bad: t.upIsBad ? t.delta > 0 : false }"
          title="Against the previous period of the same length"
        >
          {{ deltaText(t.delta) }}
        </span>
      </div>
    </div>

    <!-- ── tokens over time ── -->
    <div class="sub-label">Tokens over time</div>
    <div class="chart q-mb-lg">
      <div v-if="!chartMax" class="text-caption text-muted q-pa-md">No tokens in this range.</div>
      <template v-else>
        <div class="legend q-mb-xs">
          <span v-for="(m, j) in data.series_models" :key="m" class="legend-item">
            <span class="dot" :style="{ background: seriesColor(j, m) }" />
            <span class="mono">{{ m }}</span>
          </span>
          <q-space />
          <span class="text-caption text-muted">peak {{ compact(chartMax) }} / {{ data.bucket }}</span>
        </div>
        <svg
          class="bars"
          :viewBox="`0 0 100 ${CHART_H}`"
          preserveAspectRatio="none"
          role="img"
          aria-label="Tokens per bucket, stacked by model"
          @mouseleave="hover = null"
        >
          <g v-for="b in bars" :key="b.i" @mouseenter="hover = b.i">
            <rect :x="b.x" y="0" :width="b.w" :height="CHART_H" fill="transparent" />
            <rect
              v-for="s in b.segs.filter((s) => s.h > 0)"
              :key="s.model"
              :x="b.x + b.w * 0.12"
              :y="s.y"
              :width="b.w * 0.76"
              :height="s.h"
              :fill="s.color"
              :opacity="hover === null || hover === b.i ? 1 : 0.45"
            />
          </g>
        </svg>
        <div class="x-axis">
          <span v-for="t in xTicks" :key="t.x" class="x-tick" :style="{ left: t.x + '%' }">{{ t.label }}</span>
        </div>
        <div class="readout text-caption">
          <template v-if="hovered">
            <b>{{ fullTime(hovered.point.t) }}</b> · {{ compact(hovered.total) }} tokens · {{ hovered.point.calls }} calls ·
            {{ hovered.point.turns }} turns · {{ hovered.point.tool_calls }} tool calls
            <span v-for="s in hovered.segs.filter((s) => s.v)" :key="s.model" class="q-ml-sm">
              <span class="dot" :style="{ background: s.color }" /> {{ compact(s.v) }}
            </span>
          </template>
          <span v-else class="text-muted">Hover a bar for its breakdown.</span>
        </div>
      </template>
    </div>

    <!-- ── models ── -->
    <div class="sub-label">Models</div>
    <div v-if="!data.models.length" class="text-caption text-muted q-mb-lg">No LLM calls in this range.</div>
    <q-markup-table v-else flat bordered dense class="q-mb-lg click-rows">
      <thead>
        <tr>
          <th class="text-left">Model</th>
          <th class="text-right">Calls</th>
          <th class="text-right">In</th>
          <th class="text-right">Out</th>
          <th class="text-right">Reasoning</th>
          <th class="text-right">Avg</th>
          <th class="text-right">p95</th>
          <th class="text-right">Errors</th>
          <th v-if="data.priced" class="text-right">Cost</th>
          <th class="text-right">Last used</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="m in data.models" :key="m.model" @click="drill(m.model, { model: m.model })">
          <td class="mono">{{ m.model }}</td>
          <td class="text-right">{{ compact(m.calls) }}</td>
          <td class="text-right">{{ compact(m.prompt_tokens) }}</td>
          <td class="text-right">{{ compact(m.completion_tokens) }}</td>
          <td class="text-right">{{ m.reasoning_tokens ? compact(m.reasoning_tokens) : "—" }}</td>
          <td class="text-right">{{ ms(m.avg_ms) }}</td>
          <td class="text-right">{{ ms(m.p95_ms) }}</td>
          <td class="text-right" :class="{ 'text-negative': m.errors }">{{ m.errors || "—" }}</td>
          <td v-if="data.priced" class="text-right">{{ m.priced ? cost(m.cost) : "—" }}</td>
          <td class="text-right" :title="fullTime(m.last_used)">{{ ago(m.last_used) }}</td>
        </tr>
      </tbody>
    </q-markup-table>

    <!-- ── where tokens go ── -->
    <div class="sub-label">Where the tokens go</div>
    <div v-if="!data.sources.length" class="text-caption text-muted q-mb-lg">Nothing recorded.</div>
    <div v-else class="q-mb-lg">
      <div
        v-for="s in data.sources"
        :key="`${s.source}/${s.purpose}`"
        class="bar-row click"
        :title="`${s.calls} calls${s.runs ? ` in ${s.runs} runs` : ''}`"
        @click="drill(`${s.source} · ${s.purpose ?? 'unlabelled'}`, { source: s.source, purpose: s.purpose ?? undefined })"
      >
        <span class="bar-label ellipsis">
          <b>{{ s.source }}</b> <span class="mono text-muted">{{ s.purpose ?? "—" }}</span>
        </span>
        <span class="bar"><span class="bar-fill" :style="{ width: Math.max(1, (s.tokens / sourceMax) * 100) + '%' }" /></span>
        <span class="bar-size">{{ compact(s.tokens) }}<template v-if="data.priced"> · {{ cost(s.cost) }}</template></span>
      </div>
    </div>

    <!-- ── tools ── -->
    <div class="sub-label">Tool calls</div>
    <div v-if="!data.tools.length" class="text-caption text-muted q-mb-lg">No tool calls in this range.</div>
    <q-markup-table v-else flat bordered dense class="q-mb-lg click-rows">
      <thead>
        <tr>
          <th class="text-left">Tool</th>
          <th class="text-left">Skill</th>
          <th class="text-right">Calls</th>
          <th class="text-right">Failed</th>
          <th class="text-right">Avg</th>
          <th class="text-right">p95</th>
          <th class="text-right">Avg output</th>
          <th class="text-right">Last used</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="t in data.tools" :key="t.tool" @click="drill(t.tool, { kind: 'tool', tool: t.tool })">
          <td class="mono">{{ t.tool }}</td>
          <td class="text-muted">{{ t.top_skill ?? "—" }}</td>
          <td class="text-right">{{ compact(t.calls) }}</td>
          <td class="text-right" :class="{ 'text-negative': t.fail_rate >= 0.1, 'text-warning': t.fail_rate > 0 && t.fail_rate < 0.1 }">
            {{ t.failures ? `${t.failures} (${pct(t.fail_rate)})` : "—" }}
          </td>
          <td class="text-right">{{ ms(t.avg_ms) }}</td>
          <td class="text-right">{{ ms(t.p95_ms) }}</td>
          <td class="text-right">{{ compact(t.avg_output_chars) }} chars</td>
          <td class="text-right" :title="fullTime(t.last_used)">{{ ago(t.last_used) }}</td>
        </tr>
      </tbody>
    </q-markup-table>

    <!-- ── agent runs ── -->
    <div class="sub-label">Agent runs</div>
    <div v-if="!data.runs.by_source.length" class="text-caption text-muted q-mb-lg">No agent runs in this range.</div>
    <template v-else>
      <q-markup-table flat bordered dense class="q-mb-sm">
        <thead>
          <tr>
            <th class="text-left">Source</th>
            <th class="text-right">Runs</th>
            <th class="text-right">Completed</th>
            <th class="text-right">Failed</th>
            <th class="text-right">Running</th>
            <th class="text-right">Avg</th>
            <th class="text-right">p95</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in data.runs.by_source" :key="r.source">
            <td>{{ r.source }}</td>
            <td class="text-right">{{ compact(r.total) }}</td>
            <td class="text-right">{{ compact(r.completed) }}</td>
            <td class="text-right" :class="{ 'text-negative': r.failed }">{{ r.failed ? `${r.failed} (${pct(r.fail_rate)})` : "—" }}</td>
            <td class="text-right">{{ r.running || "—" }}</td>
            <td class="text-right">{{ secs(r.avg_s) }}</td>
            <td class="text-right">{{ secs(r.p95_s) }}</td>
          </tr>
        </tbody>
      </q-markup-table>
      <div v-if="data.runs.failures.length" class="failures q-mb-lg">
        <div class="text-caption text-muted q-mb-xs">Recent failures</div>
        <div
          v-for="f in data.runs.failures"
          :key="f.id"
          class="failure click"
          @click="drill(`Run ${f.id.slice(0, 8)}`, { run_id: f.id })"
        >
          <div class="row items-center no-wrap q-gutter-x-sm">
            <StatusBadge kind="danger" :label="f.source" />
            <span class="mono ellipsis">{{ f.model }}</span>
            <q-space />
            <span class="text-caption text-muted" :title="fullTime(f.created_at)">{{ ago(f.created_at) }}</span>
          </div>
          <div class="text-caption failure-msg">{{ f.error ?? "No error message." }}</div>
        </div>
      </div>
      <div v-else class="q-mb-lg" />
    </template>

    <!-- ── conversations ── -->
    <template v-if="data.conversations.length">
      <div class="sub-label">Busiest conversations</div>
      <q-markup-table flat bordered dense class="q-mb-lg click-rows">
        <thead>
          <tr>
            <th class="text-left">Conversation</th>
            <th class="text-right">Calls</th>
            <th class="text-right">Tokens</th>
            <th v-if="data.priced" class="text-right">Cost</th>
            <th class="text-right">Last</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="c in data.conversations"
            :key="c.conversation"
            @click="drill(c.title ?? c.conversation, { conversation: c.conversation })"
          >
            <td class="ellipsis conv">
              <a v-if="c.chat_id" href="#" class="link" @click.prevent.stop="openRunChat(c.chat_id)">{{ c.title || "Untitled chat" }}</a>
              <span v-else class="mono">{{ c.conversation }}</span>
            </td>
            <td class="text-right">{{ compact(c.calls) }}</td>
            <td class="text-right">{{ compact(c.tokens) }}</td>
            <td v-if="data.priced" class="text-right">{{ cost(c.cost) }}</td>
            <td class="text-right" :title="fullTime(c.last)">{{ ago(c.last) }}</td>
          </tr>
        </tbody>
      </q-markup-table>
    </template>

    <!-- ── jobs ── -->
    <div class="sub-label">Background jobs</div>
    <div v-if="!data.jobs.length" class="text-caption text-muted q-mb-lg">No jobs in this range.</div>
    <div v-else class="jobs q-mb-lg">
      <div v-for="j in data.jobs" :key="j.kind" class="job">
        <div class="row items-center no-wrap">
          <span class="mono">{{ j.kind }}</span>
          <q-space />
          <b>{{ compact(j.total) }}</b>
        </div>
        <div class="row q-gutter-xs q-mt-xs">
          <StatusBadge v-for="[s, n] in statusEntries(j.by_status)" :key="s" :kind="statusKind(s)" :label="`${s} ${n}`" />
        </div>
      </div>
    </div>

    <!-- ── browser ── -->
    <div class="sub-label">Browser</div>
    <div v-if="!browserCommands.length && !data.browser.pulses.length && !data.browser.workflows.length && !data.browser.trail.visits" class="text-caption text-muted q-mb-lg">
      No browser activity in this range.
    </div>
    <template v-else>
      <q-markup-table v-if="browserCommands.length" flat bordered dense class="q-mb-md">
        <thead>
          <tr>
            <th class="text-left">Browser</th>
            <th class="text-left">Command</th>
            <th class="text-right">Total</th>
            <th class="text-right">OK</th>
            <th class="text-right">Failed</th>
            <th class="text-right">Expired</th>
            <th class="text-right">Avg</th>
            <th class="text-right">p95</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="c in browserCommands" :key="`${c.device_id}/${c.tool}`">
            <td>{{ c.device }}</td>
            <td class="mono">{{ c.tool }}</td>
            <td class="text-right">{{ compact(c.total) }}</td>
            <td class="text-right">{{ compact(c.ok) }}</td>
            <td class="text-right" :class="{ 'text-negative': c.failed }">{{ c.failed || "—" }}</td>
            <td class="text-right" :class="{ 'text-warning': c.expired }">{{ c.expired || "—" }}</td>
            <td class="text-right">{{ ms(c.avg_ms) }}</td>
            <td class="text-right">{{ ms(c.p95_ms) }}</td>
          </tr>
        </tbody>
      </q-markup-table>
      <div class="cards q-mb-lg">
        <div class="card">
          <div class="card-title">Pulses</div>
          <div v-if="!data.browser.pulses.length" class="text-caption text-muted">No pulse runs.</div>
          <div v-for="p in data.browser.pulses" :key="p.pulse_id" class="kv">
            <span class="ellipsis">{{ p.name }}</span>
            <span>{{ p.runs }} runs · {{ p.new }} new · {{ p.changed }} changed · <b :class="{ 'text-warning': p.alerted }">{{ p.alerted }} alerts</b></span>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Workflows</div>
          <div v-if="!data.browser.workflows.length" class="text-caption text-muted">No workflow actions.</div>
          <div v-for="w in data.browser.workflows" :key="w.slug" class="kv">
            <span class="mono ellipsis">{{ w.slug }}</span>
            <span class="row q-gutter-xs no-wrap">
              <StatusBadge v-for="[s, n] in statusEntries(w.by_status)" :key="s" :kind="statusKind(s)" :label="`${s} ${n}`" />
            </span>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Trail</div>
          <div class="kv"><span>Visits</span><b>{{ compact(data.browser.trail.visits) }}</b></div>
          <div class="kv"><span>Pages</span><b>{{ compact(data.browser.trail.pages) }}</b></div>
          <div class="kv"><span>Time on pages</span><b>{{ duration(data.browser.trail.dwell_s) }}</b></div>
          <div v-for="h in data.browser.trail.top_hosts.slice(0, 5)" :key="h.domain" class="bar-row" :title="`${h.visits} visits`">
            <span class="bar-label mono ellipsis">{{ h.domain }}</span>
            <span class="bar"><span class="bar-fill" :style="{ width: Math.max(1, (h.dwell_s / hostMax) * 100) + '%' }" /></span>
            <span class="bar-size">{{ duration(h.dwell_s) }}</span>
          </div>
        </div>
      </div>
    </template>

    <!-- ── other devices ── -->
    <template v-if="deviceCommands.length">
      <div class="sub-label">Assistant devices</div>
      <q-markup-table flat bordered dense class="q-mb-lg">
        <thead>
          <tr>
            <th class="text-left">Device</th>
            <th class="text-left">Command</th>
            <th class="text-right">Total</th>
            <th class="text-right">Failed</th>
            <th class="text-right">Expired</th>
            <th class="text-right">Avg</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="c in deviceCommands" :key="`${c.device_id}/${c.tool}`">
            <td>{{ c.device }}</td>
            <td class="mono">{{ c.tool }}</td>
            <td class="text-right">{{ compact(c.total) }}</td>
            <td class="text-right" :class="{ 'text-negative': c.failed }">{{ c.failed || "—" }}</td>
            <td class="text-right">{{ c.expired || "—" }}</td>
            <td class="text-right">{{ ms(c.avg_ms) }}</td>
          </tr>
        </tbody>
      </q-markup-table>
    </template>

    <div class="text-caption text-muted">
      Generated {{ ago(data.generated_at) }}. Click a row for the calls behind it. Runs, jobs and browser activity come
      from their own tables; tokens and tool calls from the usage ledger.
    </div>

    <!-- ── drill-down drawer ── -->
    <q-dialog v-model="drawer" position="right" full-height>
      <q-card class="drawer column no-wrap">
        <q-card-section class="row items-center no-wrap q-pb-sm">
          <div class="col ellipsis">
            <div class="text-caption text-muted">{{ drawerKind === "tool" ? "Tool calls" : "LLM calls" }} · {{ range }}</div>
            <div class="drawer-title ellipsis mono">{{ drawerTitle }}</div>
          </div>
          <q-btn flat round dense icon="close" aria-label="Close" @click="drawer = false" />
        </q-card-section>
        <q-separator />
        <div class="col scroll q-pa-sm">
          <div v-if="callsLoading" class="flex flex-center q-pa-lg"><q-spinner size="24px" /></div>
          <div v-else-if="!calls.length" class="text-caption text-muted q-pa-md">No calls recorded for this row.</div>
          <div v-for="c in calls" :key="c.id" class="call" :class="{ failed: !c.ok }">
            <div class="row items-center no-wrap q-gutter-x-sm">
              <q-icon :name="c.ok ? 'check_circle' : 'error'" size="14px" :class="c.ok ? 'text-positive' : 'text-negative'" />
              <span class="mono ellipsis">{{ drawerKind === "tool" ? c.tool : c.model }}</span>
              <q-space />
              <span class="text-caption text-muted" :title="fullTime(c.ts)">{{ ago(c.ts) }}</span>
            </div>
            <div class="text-caption call-meta">
              <template v-if="drawerKind === 'tool'">
                exit {{ c.returncode }} · {{ ms(c.elapsed_ms) }} · {{ compact(c.output_chars ?? 0) }} chars
                <template v-if="c.skill"> · skill {{ c.skill }}</template>
              </template>
              <template v-else>
                {{ compact(c.prompt_tokens ?? 0) }} in · {{ compact(c.completion_tokens ?? 0) }} out
                <template v-if="c.reasoning_tokens"> · {{ compact(c.reasoning_tokens) }} reasoning</template>
                · {{ ms(c.elapsed_ms) }}
                <template v-if="data.priced && c.cost"> · {{ cost(c.cost) }}</template>
                <template v-if="c.error_kind"> · <span class="text-negative">{{ c.error_kind }}</span></template>
              </template>
            </div>
            <div class="text-caption text-muted call-meta">
              {{ c.source }}<template v-if="c.purpose"> · {{ c.purpose }}</template>
              <template v-if="c.run_id">
                · run <span class="mono">{{ c.run_id.slice(0, 8) }}</span>
              </template>
              <a v-if="c.chat_id" href="#" class="link q-ml-xs" @click.prevent="openRunChat(c.chat_id)">open chat</a>
            </div>
          </div>
        </div>
      </q-card>
    </q-dialog>
  </div>
</template>

<style scoped>
.header {
  min-width: 0;
}
.tiles {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 8px;
}
.tile {
  position: relative;
  display: flex;
  flex-direction: column;
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 8px 12px;
  min-width: 0;
}
.tile-label {
  font-size: 0.7rem;
  color: var(--pawn-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.tile-value {
  font-size: 1.4rem;
  line-height: 1.3;
}
.tile-hint {
  font-size: 0.72rem;
  color: var(--pawn-muted);
}
.tile-delta {
  position: absolute;
  top: 8px;
  right: 10px;
  font-size: 0.7rem;
  color: var(--pawn-muted);
}
.tile-delta.up {
  color: var(--q-positive);
}
.tile-delta.down {
  color: var(--pawn-muted);
}
.tile-delta.bad {
  color: var(--q-warning);
}
.chart {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 10px 12px;
}
.legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 14px;
  font-size: 0.75rem;
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
}
.dot {
  display: inline-block;
  width: 9px;
  height: 9px;
  border-radius: 2px;
  vertical-align: middle;
}
.bars {
  display: block;
  width: 100%;
  height: 140px;
}
.x-axis {
  position: relative;
  height: 16px;
  font-size: 0.68rem;
  color: var(--pawn-muted);
}
.x-tick {
  position: absolute;
  transform: translateX(-50%);
  white-space: nowrap;
}
.readout {
  min-height: 20px;
  margin-top: 2px;
}
.click-rows tbody tr,
.click {
  cursor: pointer;
}
.click-rows tbody tr:hover td {
  background: var(--pawn-hover, rgba(127, 127, 127, 0.08));
}
.bar-row {
  display: grid;
  grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr) auto;
  align-items: center;
  gap: 8px;
  font-size: 0.78rem;
  padding: 2px 4px;
  border-radius: 4px;
}
.bar-row.click:hover {
  background: var(--pawn-hover, rgba(127, 127, 127, 0.08));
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
  min-width: 64px;
  white-space: nowrap;
}
.failures {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.failure {
  border: 1px solid var(--pawn-border);
  border-left: 3px solid var(--q-negative);
  border-radius: 6px;
  padding: 6px 10px;
  min-width: 0;
}
.failure-msg {
  color: var(--pawn-muted);
  word-break: break-word;
  margin-top: 2px;
}
.jobs,
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 10px;
}
.job,
.card {
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  padding: 8px 12px;
  min-width: 0;
}
.card-title {
  font-weight: 500;
  margin-bottom: 4px;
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
  min-width: 0;
}
.conv {
  max-width: 340px;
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
.drawer {
  width: min(460px, 100vw);
  max-width: 100vw;
}
.drawer-title {
  font-size: 0.95rem;
}
.call {
  border-bottom: 1px solid var(--pawn-border);
  padding: 6px 4px;
}
.call.failed {
  background: color-mix(in srgb, var(--q-negative) 6%, transparent);
}
.call-meta {
  margin-left: 22px;
}
@media (max-width: 600px) {
  .header {
    flex-wrap: wrap;
  }
}
</style>
