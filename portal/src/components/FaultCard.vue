<script setup lang="ts">
// The issue behind a System chat: what broke, how often, on which models, the
// recorded steps, and what to do with it (docs/QUALITY.md#issues). Evidence is
// read from the API and never copied into the chat's messages.
import { computed, ref, watch } from "vue";
import { copyToClipboard, Notify } from "quasar";
import { api, type QualityHit, type QualityIssueDetail, type QualityStatus } from "@/api";
import { FLAG_REASONS } from "@/lib/flag";
import { errorText, notifyError } from "@/lib/errors";
import { fullTime, relativeTime } from "@/lib/time";
import { closeRef, openChat } from "@/router";
import { useChatsStore } from "@/stores/chats";
import { useQualityStore } from "@/stores/quality";

const props = defineProps<{ issueId: string }>();
const quality = useQualityStore();
const chats = useChatsStore();
const issue = ref<QualityIssueDetail | null>(null);
const error = ref("");

async function load(): Promise<void> {
  const id = props.issueId;
  try {
    const got = await api().qualityIssue(id);
    if (id !== props.issueId) return;
    issue.value = got;
    error.value = "";
  } catch (e) {
    error.value = errorText(e);
  }
}
watch(() => props.issueId, load, { immediate: true });
// New hits show up while the chat is open.
watch(
  () => quality.issues.find((i) => i.id === props.issueId)?.count,
  (n) => {
    if (n !== undefined && issue.value && n !== issue.value.count) void load();
  },
);

const STATUS: Record<QualityStatus, string> = { open: "Open", fixed: "Fixed", dismissed: "Dismissed" };
const FOUND: Record<string, string> = {
  user: "You",
  tool_syntax: "Check: tool syntax",
  malformed: "Check: malformed tool call",
  empty: "Check: empty answer",
  step_limit: "Check: step limit",
  tool_failing: "Check: failing tool",
  run_failed: "Check: failed turn",
};
const others = computed(() => quality.open.filter((i) => i.id !== props.issueId));

function said(h: QualityHit): string {
  const label = FLAG_REASONS.find((r) => r.value === h.reason)?.label;
  return [label, h.note].filter(Boolean).join(": ") || "Flagged by you";
}
function versions(h: QualityHit): string {
  const info = h.turn?.info ?? {};
  return ["pawn", "sallm"].filter((k) => info[k]).map((k) => `${k} ${String(info[k])}`).join(" · ");
}

function openSource(h: QualityHit): void {
  if (!h.source_chat) return;
  if (h.message_id) chats.requestFocus(h.source_chat.id, h.message_id);
  openChat(h.source_chat.id);
}

async function setStatus(status: QualityStatus): Promise<void> {
  if (await quality.setStatus(props.issueId, status)) await load();
}

async function mergeInto(id: string): Promise<void> {
  try {
    await api().mergeQualityIssue(props.issueId, id);
    closeRef("chat", `sys-${props.issueId}`);
    await quality.refresh();
    await quality.openIssue(id);
  } catch (e) {
    notifyError(e, "Could not merge the issues");
  }
}

async function copyBrief(): Promise<void> {
  try {
    await copyToClipboard(await api().qualityBrief(props.issueId));
    Notify.create({
      message: "Brief copied. It contains text from your chats as it is, so mind where you paste it.",
      timeout: 5000,
      position: "bottom-right",
    });
  } catch (e) {
    notifyError(e, "Could not copy the brief");
  }
}
</script>

<template>
  <section v-if="issue" class="fault q-mb-lg" :class="`fault--${issue.status}`" :aria-label="`Issue ${issue.code}`">
    <div class="fault__tape" aria-hidden="true" />
    <header class="fault__head">
      <span class="fault__code">{{ issue.code }}</span>
      <h2 class="fault__title">{{ issue.title }}</h2>
      <span class="fault__status">{{ STATUS[issue.status] }}</span>
    </header>
    <p v-if="issue.regressed" class="fault__back">This came back after it was marked as fixed.</p>

    <dl class="fault__facts">
      <div><dt>Seen</dt><dd>{{ issue.count }}×</dd></div>
      <div><dt>First</dt><dd>{{ relativeTime(issue.first_seen) }}<q-tooltip>{{ fullTime(issue.first_seen) }}</q-tooltip></dd></div>
      <div><dt>Last</dt><dd>{{ relativeTime(issue.last_seen) }}<q-tooltip>{{ fullTime(issue.last_seen) }}</q-tooltip></dd></div>
      <div><dt>Found by</dt><dd>{{ FOUND[issue.check] ?? issue.check }}</dd></div>
      <div class="fault__wide"><dt>Models</dt><dd>{{ issue.models.join(", ") || "unknown" }}</dd></div>
    </dl>

    <details v-for="(h, n) in issue.hits" :key="h.run_id ?? n" class="fault__hit" :open="n === 0">
      <summary>
        <span class="fault__when">{{ relativeTime(h.at) }}</span>
        <span class="col ellipsis-1">{{ h.flagged ? said(h) : (h.turn?.prompt ?? "No prompt") }}</span>
        <span v-if="h.turn" class="fault__src">{{ h.turn.source }}</span>
      </summary>
      <div class="fault__body">
        <template v-if="h.turn">
          <div class="fault__label">Asked</div>
          <pre class="fault__text">{{ h.turn.prompt }}</pre>
          <template v-for="(s, i) in h.turn.steps" :key="i">
            <template v-if="s.kind !== 'final'">
              <div class="fault__label">
                {{ String(i + 1).padStart(2, "0") }} {{ s.kind === "rejected" ? "Rejected reply" : s.kind === "action" ? "Tool step" : "Nudge" }}
              </div>
              <pre class="fault__text">{{ s.raw ?? s.nudge }}</pre>
              <details v-for="(c, j) in s.calls ?? []" :key="j" class="fault__call">
                <summary :class="{ bad: c.returncode }">{{ c.tool }} returned {{ c.returncode ?? 0 }}</summary>
                <pre class="fault__text">{{ c.output || "(no output)" }}</pre>
              </details>
            </template>
          </template>
          <div class="fault__label fault__label--bad">{{ h.turn.error ? "Error" : "Answer" }}</div>
          <pre class="fault__text fault__text--bad">{{ h.turn.error || h.turn.answer || "(empty)" }}</pre>
          <div class="fault__meta">{{ [h.turn.model, h.turn.skill, versions(h)].filter(Boolean).join(" · ") }}</div>
        </template>
        <p v-else class="text-muted q-my-sm">The steps of this turn were not recorded.</p>
        <q-btn v-if="h.source_chat" flat dense no-caps size="sm" icon="open_in_new" label="Open the answer" @click="openSource(h)" />
      </div>
    </details>

    <footer class="fault__actions">
      <template v-if="issue.status === 'open'">
        <q-btn flat dense no-caps size="sm" icon="check" label="Mark fixed" @click="setStatus('fixed')">
          <q-tooltip>It opens again if it happens after the next restart</q-tooltip>
        </q-btn>
        <q-btn flat dense no-caps size="sm" icon="block" label="Dismiss" @click="setStatus('dismissed')">
          <q-tooltip>It comes back after five more hits, or when you flag it</q-tooltip>
        </q-btn>
        <q-btn v-if="others.length" flat dense no-caps size="sm" icon="merge_type" label="Merge into…">
          <q-menu auto-close>
            <q-list dense style="min-width: 240px; max-width: 380px">
              <q-item v-for="o in others" :key="o.id" clickable @click="mergeInto(o.id)">
                <q-item-section><span class="ellipsis-1"><span class="sys-code">{{ o.code }}</span> {{ o.title }}</span></q-item-section>
              </q-item>
            </q-list>
          </q-menu>
        </q-btn>
      </template>
      <q-btn v-else flat dense no-caps size="sm" icon="undo" label="Open again" @click="setStatus('open')" />
      <q-space />
      <q-btn flat dense no-caps size="sm" icon="content_copy" label="Copy brief" @click="copyBrief">
        <q-tooltip>Evidence as Markdown, for a coding tool</q-tooltip>
      </q-btn>
    </footer>
  </section>
  <div v-else-if="error" class="text-center text-muted q-mb-lg">{{ error }}</div>
</template>

<style>
.fault {
  --fault: var(--pawn-hot, var(--pawn-fault));
  position: relative;
  border: 1px solid var(--pawn-border);
  border-radius: 8px;
  overflow: hidden;
}
.fault--fixed {
  --fault: var(--q-positive);
}
.fault--dismissed {
  --fault: var(--pawn-muted);
}
.fault__tape {
  height: 3px;
  background: var(--fault);
}
.fault__head {
  display: flex;
  align-items: baseline;
  gap: 10px;
  padding: 12px 14px 4px;
}
.fault__code,
.fault__status,
.fault__when,
.fault__src,
.fault__meta {
  font-family: var(--pawn-mono);
  font-size: 0.75rem;
}
.fault__code,
.fault__status {
  flex: none;
  color: var(--fault);
}
.fault__title {
  flex: 1;
  min-width: 0;
  margin: 0;
  font-size: 1.05rem;
  font-weight: 600;
  line-height: 1.35;
  letter-spacing: normal;
  overflow-wrap: anywhere;
}
.fault__back {
  margin: 0;
  padding: 0 14px;
  color: var(--fault);
}
.fault__facts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: 8px 14px;
  margin: 0;
  padding: 8px 14px 12px;
}
.fault__facts dt,
.fault__label {
  font-size: 0.7rem;
  color: var(--pawn-muted);
}
.fault__facts dd {
  margin: 0;
  overflow-wrap: anywhere;
}
.fault__wide {
  grid-column: 1 / -1;
}
.fault__hit {
  border-top: 1px solid var(--pawn-border);
}
.fault__hit > summary {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 7px 14px;
  cursor: pointer;
}
.fault__hit > summary:hover {
  background: var(--pawn-hover);
}
.fault__when,
.fault__src,
.fault__meta {
  flex: none;
  color: var(--pawn-muted);
}
.fault__body {
  padding: 0 14px 10px;
}
.fault__label {
  margin-top: 8px;
}
.fault__label--bad {
  color: var(--fault);
}
.fault__text {
  max-height: 220px;
  margin: 2px 0 0;
  padding: 6px 9px;
  overflow: auto;
  border-left: 2px solid var(--pawn-border);
  background: var(--pawn-code-bg);
  font-family: var(--pawn-mono);
  font-size: 0.78rem;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
.fault__text--bad {
  border-left-color: var(--fault);
}
.fault__call summary {
  padding: 3px 0;
  font-family: var(--pawn-mono);
  font-size: 0.75rem;
  cursor: pointer;
}
.fault__call summary.bad {
  color: var(--fault);
}
.fault__meta {
  margin: 8px 0 4px;
  overflow-wrap: anywhere;
}
.fault__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 6px 8px;
  border-top: 1px solid var(--pawn-border);
}

/* Cyberpunk: a notched incident readout under hazard tape. */
body.pawn-skin-cyberpunk .fault {
  border-radius: 0;
  border-color: color-mix(in srgb, var(--fault) 55%, transparent);
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px));
  background: linear-gradient(165deg, color-mix(in srgb, var(--fault) 9%, transparent), transparent 38%), var(--pawn-bg);
}
body.pawn-skin-cyberpunk .fault__tape {
  height: 7px;
  background: repeating-linear-gradient(-45deg, var(--fault) 0 9px, transparent 9px 18px);
}
body.pawn-skin-cyberpunk .fault__title {
  font-family: var(--pawn-mono);
  font-size: 0.98rem;
}
body.pawn-skin-cyberpunk .fault--open .fault__title {
  animation: fault-glitch 0.28s steps(3) 1;
}
body.pawn-skin-cyberpunk.body--dark .fault__code {
  text-shadow: 0 0 8px var(--fault);
}
body.pawn-skin-cyberpunk .fault__status::before {
  content: "[";
}
body.pawn-skin-cyberpunk .fault__status::after {
  content: "]";
}
body.pawn-skin-cyberpunk .fault__facts dt,
body.pawn-skin-cyberpunk .fault__label:not(.fault__label--bad) {
  font-family: var(--pawn-mono);
  color: var(--pawn-neon);
}
body.pawn-skin-cyberpunk .fault__facts dd {
  font-family: var(--pawn-mono);
  font-size: 0.82rem;
}
body.pawn-skin-cyberpunk .fault__actions {
  padding-left: 16px;
}
@keyframes fault-glitch {
  0% {
    transform: translateX(-3px);
    text-shadow: 3px 0 var(--pawn-hot), -3px 0 var(--pawn-neon);
  }
  50% {
    transform: translateX(2px);
    text-shadow: -2px 0 var(--pawn-hot), 2px 0 var(--pawn-neon);
  }
  100% {
    transform: none;
    text-shadow: none;
  }
}
@media (prefers-reduced-motion: reduce) {
  body.pawn-skin-cyberpunk .fault--open .fault__title {
    animation: none;
  }
}
</style>
