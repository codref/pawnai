<script setup lang="ts">
// Settings → Skills → Workflows: browser workflows (recipe notes with
// kind: workflow). Approve the exact version you reviewed (its setup script,
// slots and steps), choose whether its sends wait for your OK, and pick the
// browser it runs on. The agent can write a workflow but never approve it.
import { ref } from "vue";
import { Dialog, Notify } from "quasar";
import WorkflowEditor from "@/components/settings/WorkflowEditor.vue";
import { api, HttpError, type SkillAutonomy, type WorkflowRow } from "@/api";
import { notifyError } from "@/lib/errors";
import { relativeTime } from "@/lib/time";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";

const props = defineProps<{ rows: WorkflowRow[] }>();
const emit = defineEmits<{ (e: "changed"): void }>();

const expanded = ref<Set<string>>(new Set());
/** "" = closed, "new" = Watch me, else the slug being edited. */
const editing = ref("");

function edited(): void {
  editing.value = "";
  emit("changed");
}

function remove(w: WorkflowRow): void {
  Dialog.create({
    title: `Delete ${w.name ?? w.slug}?`,
    message: `This deletes ${w.path} and its approval. Skills that list it stop using it.`,
    cancel: true,
    ok: { label: "Delete", color: "negative", flat: true },
  }).onOk(async () => {
    try {
      await api().deleteWorkflow(w.slug);
      emit("changed");
    } catch (e) {
      notifyError(e, "Could not delete the workflow");
    }
  });
}
const STATUS: Record<string, { kind: StatusKind; label: string }> = {
  approved: { kind: "ok", label: "approved" },
  needs_approval: { kind: "warn", label: "needs approval" },
  changed: { kind: "warn", label: "changed, needs approval" },
  invalid: { kind: "danger", label: "invalid" },
};
const AUTONOMY = [
  { label: "Ask me before sending", value: "confirm" },
  { label: "Send without asking", value: "auto" },
];
const BROWSERS = [
  { label: "Recipe default", value: "" },
  { label: "Server browser", value: "server" },
  { label: "My browser", value: "my-browser" },
  { label: "Any", value: "auto" },
];

function toggle(slug: string): void {
  const next = new Set(expanded.value);
  if (next.has(slug)) next.delete(slug);
  else next.add(slug);
  expanded.value = next;
}

function replace(row: WorkflowRow): void {
  const i = props.rows.findIndex((r) => r.slug === row.slug);
  // eslint-disable-next-line vue/no-mutating-props -- the parent owns a plain list it re-fetches anyway
  if (i >= 0) props.rows.splice(i, 1, row);
}

async function approve(w: WorkflowRow): Promise<void> {
  try {
    replace(await api().approveWorkflow(w.slug, w.sha256 ?? ""));
    Notify.create({ message: `${w.name ?? w.slug} is approved`, position: "bottom-right", timeout: 1800 });
  } catch (e) {
    if (e instanceof HttpError && e.status === 409) {
      Notify.create({ message: "The note changed since you loaded it; review it again", position: "bottom-right" });
      emit("changed");
    } else notifyError(e, "Could not approve the workflow");
  }
}

async function patch(w: WorkflowRow, body: { autonomy?: SkillAutonomy; runs_on?: string; approved?: false }): Promise<void> {
  try {
    replace(await api().patchWorkflow(w.slug, body));
  } catch (e) {
    notifyError(e, "Could not change the workflow");
  }
}

function stepText(step: Record<string, unknown>): string {
  if (step.write) return `${step.submit ? "send" : "type"} {${String(step.from)}} into ${String(step.write)}`;
  if (step.click) return `click ${String(step.click)}`;
  if (step.read) return `read ${String(step.read)}${step.new ? " (new)" : ""}`;
  if (step.wait) return `wait for ${String(step.wait)}`;
  return JSON.stringify(step);
}
</script>

<template>
  <div>
    <div class="row items-center q-mt-lg">
      <div class="sub-label col">Workflows</div>
      <q-btn v-if="!editing" outline dense no-caps size="sm" icon="videocam" label="Watch me" @click="editing = 'new'" />
    </div>
    <WorkflowEditor
      v-if="editing"
      :key="editing"
      :existing="editing === 'new' ? null : rows.find((r) => r.slug === editing)"
      @done="edited"
    />
    <p class="text-caption text-muted q-mt-none">
      Browser workflows act on one site the same way every time (send a Teams message, ask a web copilot). A skill
      uses one by listing it under <span class="mono">workflows:</span>. Pawn can write a workflow; only you approve it.
    </p>
    <div v-if="!rows.length" class="text-caption text-muted q-mb-md">
      No workflows yet. Click <b>Watch me</b> and show Pawn what to do, or ask Pawn to “make a workflow” for a page.
    </div>
    <div v-for="w in rows" :key="w.slug" class="wf-card">
      <div class="row items-center no-wrap q-gutter-sm">
        <q-btn flat dense round size="sm" :icon="expanded.has(w.slug) ? 'expand_less' : 'expand_more'" @click="toggle(w.slug)" />
        <div class="col">
          <div class="row items-center q-gutter-xs">
            <span class="text-weight-medium">{{ w.name ?? w.slug }}</span>
            <span class="mono text-caption text-muted">{{ w.slug }}</span>
            <q-icon v-if="w.acts" name="send" size="14px" class="text-muted"><q-tooltip>Its run sends something</q-tooltip></q-icon>
            <q-icon v-if="w.kind === 'page_agent'" name="forum" size="14px" class="text-muted"><q-tooltip>Page agent: another assistant Pawn asks with page_agent_ask</q-tooltip></q-icon>
          </div>
          <div class="text-caption text-muted ellipsis">
            {{ w.error || (w.origins ?? []).join(", ") }}
            <span v-if="w.last_run_at"> · last run {{ relativeTime(w.last_run_at) }}</span>
          </div>
        </div>
        <StatusBadge :kind="(STATUS[w.status] ?? STATUS.invalid).kind" :label="(STATUS[w.status] ?? STATUS.invalid).label" />
        <q-btn
          v-if="w.status === 'needs_approval' || w.status === 'changed'"
          unelevated dense no-caps size="sm" color="primary" label="Approve"
          @click="approve(w)"
        />
      </div>
      <div v-if="expanded.has(w.slug) && w.status !== 'invalid'" class="q-mt-sm q-ml-lg">
        <div class="row q-col-gutter-sm q-mb-sm">
          <div class="col-12 col-sm-6">
            <q-select
              dense outlined emit-value map-options label="Sending"
              :options="AUTONOMY" :model-value="w.autonomy ?? 'confirm'"
              @update:model-value="(v: SkillAutonomy) => patch(w, { autonomy: v })"
            />
          </div>
          <div class="col-12 col-sm-6">
            <q-select
              dense outlined emit-value map-options label="Runs on"
              :options="BROWSERS" :model-value="w.runs_on ?? ''"
              @update:model-value="(v: string) => patch(w, { runs_on: v })"
            />
          </div>
        </div>
        <div class="text-caption q-mb-xs"><b>Opens</b> <span class="mono">{{ w.start_url }}</span></div>
        <div v-if="w.steps" class="text-caption q-mb-xs">{{ w.steps }}</div>
        <div class="text-caption q-mb-xs">
          <b>Params</b>
          <span v-if="!w.params?.length" class="text-muted"> none</span>
          <div v-for="p in w.params" :key="p.name" class="q-ml-sm">
            <span class="mono">{{ p.name }}</span><span v-if="!p.required" class="text-muted">?</span>
            <span class="text-muted"> {{ p.description }}</span>
          </div>
        </div>
        <div class="text-caption q-mb-xs">
          <b>Page areas</b>
          <div v-for="(s, name) in w.slots" :key="name" class="q-ml-sm">
            <span class="mono">{{ name }}</span>
            <span class="role">{{ s.role }}{{ s.mode ? ` · ${s.mode}` : "" }}</span>
            <span class="mono text-muted">{{ s.selector }}</span>
          </div>
        </div>
        <div v-if="w.run?.length" class="text-caption q-mb-xs">
          <b>Run</b>
          <ol class="q-my-none q-pl-lg">
            <li v-for="(s, i) in w.run" :key="i">{{ stepText(s) }}</li>
          </ol>
        </div>
        <div v-if="w.script" class="text-caption">
          <b>Setup script</b>
          <pre class="script">{{ w.script }}</pre>
        </div>
        <div class="row q-gutter-sm q-mt-xs">
          <span class="text-caption text-muted mono">{{ w.path }}</span>
          <q-space />
          <q-btn v-if="w.status === 'approved'" flat dense no-caps size="sm" label="Revoke approval" @click="patch(w, { approved: false })" />
          <q-btn flat dense no-caps size="sm" icon="edit" label="Edit" :disable="!!editing" @click="editing = w.slug" />
          <q-btn flat dense no-caps size="sm" color="negative" label="Delete" @click="remove(w)" />
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.wf-card {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.3));
  border-radius: 8px;
  padding: 6px 10px;
  margin-bottom: 8px;
}
.sub-label {
  font-weight: 600;
  margin: 12px 0 6px;
}
.role {
  font-size: 11px;
  padding: 0 6px;
  margin: 0 6px;
  border-radius: 4px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.12));
}
.script {
  font-size: 12px;
  max-height: 220px;
  overflow: auto;
  margin: 4px 0 0;
  padding: 6px;
  border-radius: 6px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.08));
  white-space: pre-wrap;
}
</style>
