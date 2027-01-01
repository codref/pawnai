<script setup lang="ts">
// Watch me + workflow editor (docs/SKILLS.md#watch-me). Inline in
// Settings → Skills (not a dialog) so the Browser tab can sit beside it:
//  1. Record: Pawn opens the page in a browser and records what you do until
//     you click Continue (Browse `demonstrate`). On the server browser the
//     Browser tab opens in a split first, then follows the recording tab.
//  2. Review: each recorded step is setup / the text Pawn writes / the click
//     that sends / skipped; typed values become params.
//  3. Mark: point at the areas Pawn reads (the answer), writes, clicks or
//     waits for. Your click is swallowed, so marking Send does not send.
//  4. Save & approve, dry run, Make it a skill.
// Kind "page agent": the page is another assistant (an office copilot). It
// needs an `input` (write) and an `answer` (read) area, optionally `ready`
// and `new_chat`; Pawn asks it with page_agent_ask instead of run steps.
// The draft is rebuilt by the server from the recording on every change.
import { computed, onBeforeUnmount, ref } from "vue";
import { Notify } from "quasar";
import {
  api,
  type DemoCommandView,
  type RecordedStep,
  type RecordedUse,
  type WorkflowBody,
  type WorkflowKind,
  type WorkflowMark,
  type WorkflowRow,
  type WorkflowSlot,
} from "@/api";
import { errorText, notifyError } from "@/lib/errors";
import { invalidateSlash } from "@/lib/slash";
import { openBrowser } from "@/router";

const props = defineProps<{ existing?: WorkflowRow | null }>();
const emit = defineEmits<{ (e: "done", row: WorkflowRow | null): void }>();

type Phase = "start" | "recording" | "review";
const phase = ref<Phase>(props.existing ? "review" : "start");
const kind = ref<WorkflowKind>(props.existing?.kind === "page_agent" ? "page_agent" : "workflow");
const KINDS = [
  { label: "Does something (send, fill)", value: "workflow" },
  { label: "Another assistant (page agent)", value: "page_agent" },
];

// ── record ────────────────────────────────────────────────────────────────
const url = ref(props.existing?.start_url ?? "");
const message = ref("Show Pawn the steps, then click Continue");
const device = ref(props.existing?.runs_on === "my-browser" ? "my-browser" : "server");
const status = ref("");
const failure = ref("");
const recording = ref<Record<string, unknown> | null>(null);
const tab = ref("");
let followed = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let alive = true;
onBeforeUnmount(() => {
  alive = false;
  if (timer) clearTimeout(timer);
});

const DEVICES = [
  { label: "Server browser (shown in the Browser tab)", value: "server" },
  { label: "My browser (pawnai-assistant on this computer)", value: "my-browser" },
];

async function sleep(ms: number): Promise<void> {
  await new Promise<void>((r) => {
    timer = setTimeout(r, ms);
  });
}

/** Wait for a demonstrate command; *onProgress* sees the interim result. */
async function follow(id: string, onProgress?: (v: DemoCommandView) => void): Promise<DemoCommandView> {
  for (;;) {
    if (!alive) throw new Error("closed");
    const view = await api().workflowCommand(id);
    if (["ok", "error", "denied", "expired"].includes(view.status)) return view;
    onProgress?.(view);
    await sleep(1200);
  }
}

async function liveViewReady(): Promise<void> {
  openBrowser("", { where: "split", profile: "server" });
  for (let i = 0; i < 40; i += 1) {
    const s = await api().browserStatus();
    if (!s.available) throw new Error(s.reason || "The server browser is not available");
    if (s.port_open) return;
    status.value = "Opening the Browser tab…";
    await sleep(1000);
  }
  throw new Error("The Browser tab did not come up; open it and try again");
}

async function record(): Promise<void> {
  failure.value = "";
  if (!url.value.trim()) {
    failure.value = "Where should the recording start? Give the page address.";
    return;
  }
  phase.value = "recording";
  followed = false;
  try {
    // A server recording needs the live view open first: opening it later
    // restarts Chromium, which would close the recording tab.
    if (device.value === "server") await liveViewReady();
    status.value = "Opening the page…";
    const cmd = await api().recordWorkflow({ url: url.value.trim(), message: message.value, device: device.value });
    const view = await follow(cmd.command_id, (v) => {
      const r = v.result;
      if (r?.tab) tab.value = r.tab;
      if (r?.phase === "recording") {
        status.value =
          device.value === "server"
            ? "Recording. Do the steps in the Browser tab, then click Continue on the page's card."
            : `Recording on ${cmd.device}. Do the steps in your browser, then click Continue.`;
        if (device.value === "server" && r.url && !followed) {
          followed = true;
          openBrowser(r.url, { where: "split", profile: "server" });
        }
      }
    });
    if (view.status !== "ok" || !view.result) throw new Error(view.result?.message || `The recording ${view.status}`);
    recording.value = view.result as Record<string, unknown>;
    tab.value = view.result.tab ?? tab.value;
    url.value = view.result.started_url || url.value;
    phase.value = "review";
    await rebuild();
  } catch (e) {
    if (!alive) return;
    failure.value = errorText(e);
    phase.value = "start";
  }
}

async function cancelRecording(): Promise<void> {
  if (tab.value) await api().closeWorkflowTab({ tab: tab.value, device: device.value }).catch(() => undefined);
  tab.value = "";
}

// ── review / draft ────────────────────────────────────────────────────────
const recorded = ref<RecordedStep[]>([]);
const marks = ref<WorkflowMark[]>(
  props.existing
    ? Object.entries(props.existing.slots ?? {})
        .filter(([, s]) => s.role !== "write" || !props.existing?.run?.some((r) => r.write))
        .map(([name, s]) => ({ name, role: s.role, selector: s.selector, mode: s.mode }))
    : [],
);
const paramNames = ref<Record<number, string>>({});
const body = ref<WorkflowBody>(
  props.existing
    ? {
        name: props.existing.name ?? props.existing.slug,
        start_url: props.existing.start_url ?? "",
        origins: props.existing.origins ?? [],
        script: props.existing.script ?? "",
        params: props.existing.params ?? [],
        slots: props.existing.slots ?? {},
        run: props.existing.run ?? [],
        steps: props.existing.steps ?? "",
      }
    : { name: "", start_url: "", origins: [], script: "", params: [], slots: {}, run: [], steps: "" },
);
const scriptEdited = ref(!!props.existing);
const rebuilding = ref(false);

const USE_OPTIONS: { label: string; value: RecordedUse }[] = [
  { label: "Setup", value: "setup" },
  { label: "Pawn writes here", value: "write" },
  { label: "Click that sends", value: "click" },
  { label: "Skip", value: "skip" },
];

function stepLabel(s: RecordedStep): string {
  if (s.kind === "navigate") return `went to ${s.url}`;
  if (s.kind === "fill") return s.secret ? `typed a password into ${s.selector}` : `typed “${s.value}”${s.submitted ? " and pressed Enter" : ""}`;
  if (s.kind === "click") return `clicked ${s.name || s.selector}`;
  if (s.kind === "check") return `${s.checked ? "checked" : "unchecked"} ${s.selector}`;
  return `selected ${s.value}`;
}

async function rebuild(): Promise<void> {
  if (!recording.value && !props.existing) return;
  if (props.existing && !recording.value) {
    // Editing: slots/run come from marks; script and params stay as saved.
    rebuildFromMarks();
    return;
  }
  rebuilding.value = true;
  try {
    const descriptions = Object.fromEntries(body.value.params.map((p) => [p.name, p.description]));
    const d = await api().draftWorkflow({
      recording: recording.value,
      url: url.value,
      name: body.value.name,
      uses: recorded.value.length ? recorded.value.map((s) => s.use) : undefined,
      param_names: paramNames.value,
      marks: marks.value,
    });
    const keepScript = scriptEdited.value ? body.value.script : d.body.script;
    body.value = {
      ...d.body,
      script: keepScript,
      params: d.body.params.map((p) => ({ ...p, description: descriptions[p.name] || p.description })),
    };
    recorded.value = d.recorded;
  } catch (e) {
    notifyError(e, "Could not build the workflow");
  } finally {
    rebuilding.value = false;
  }
}

function rebuildFromMarks(): void {
  const slots: Record<string, WorkflowSlot> = {};
  const writes = (props.existing?.run ?? []).filter((r) => r.write || r.click);
  for (const r of writes) {
    const k = String(r.write ?? r.click);
    if (props.existing?.slots?.[k]) slots[k] = props.existing.slots[k];
  }
  const run = [...writes];
  const waits = [];
  for (const m of marks.value) {
    slots[m.name] = { selector: m.selector, role: m.role, ...(m.role === "read" ? { mode: m.mode ?? "last" } : {}) };
    if (m.role === "read") run.push({ read: m.name, new: writes.length > 0 });
    if (m.role === "ready") waits.push({ wait: m.name });
    if (m.role === "click" && !writes.some((w) => w.click)) run.splice(writes.length, 0, { click: m.name });
  }
  body.value = { ...body.value, slots, run: [...waits, ...run] };
}

function setUse(i: number, use: RecordedUse): void {
  recorded.value[i] = { ...recorded.value[i], use };
  void rebuild();
}

function renameParam(i: number, name: string): void {
  paramNames.value = { ...paramNames.value, [i]: name };
  void rebuild();
}

// ── marks ─────────────────────────────────────────────────────────────────
const picking = ref<"" | WorkflowSlot["role"]>("");
const WORKFLOW_PROMPTS: Record<WorkflowSlot["role"], [string, string]> = {
  read: ["Click where the answer or result appears", "answer"],
  write: ["Click the box Pawn types into", "input"],
  click: ["Click the button that sends", "send"],
  ready: ["Click something that shows the page is ready", "ready"],
};
const PAGE_AGENT_PROMPTS: Record<WorkflowSlot["role"], [string, string]> = {
  read: ["Click one of the assistant's replies", "answer"],
  write: ["Click the box where you type a question", "input"],
  click: ["Click the New chat button", "new_chat"],
  ready: ["Click something that shows the assistant is ready", "ready"],
};
const PROMPTS = computed(() => (kind.value === "page_agent" ? PAGE_AGENT_PROMPTS : WORKFLOW_PROMPTS));
const MARK_LABELS = computed(() =>
  kind.value === "page_agent"
    ? { read: "Mark the answer", write: "Mark the question box", click: "Mark “New chat”", ready: "Mark “ready”" }
    : { read: "Mark the answer", write: "Mark the input", click: "Mark the send button", ready: "Mark “ready”" },
);
const pageAgentMissing = computed(() => {
  if (kind.value !== "page_agent") return "";
  const roles = Object.fromEntries(marks.value.map((m) => [m.name, m.role]));
  const missing = [];
  if (roles.input !== "write" && body.value.slots.input?.role !== "write") missing.push("a question box named input");
  if (roles.answer !== "read" && body.value.slots.answer?.role !== "read") missing.push("an answer area named answer");
  return missing.length ? `A page agent needs ${missing.join(" and ")}.` : "";
});

async function pick(role: WorkflowSlot["role"]): Promise<void> {
  picking.value = role;
  try {
    if (device.value === "server") {
      if (!tab.value) await liveViewReady();
      openBrowser(tab.value ? "" : body.value.start_url, { where: "split", profile: "server" });
    }
    const cmd = await api().pickWorkflowArea({
      tab: tab.value || undefined,
      url: tab.value ? undefined : body.value.start_url || url.value,
      origins: body.value.origins,
      role,
      prompt: PROMPTS.value[role][0],
      device: device.value,
    });
    const view = await follow(cmd.command_id, (v) => {
      if (v.result?.tab && !tab.value) {
        tab.value = v.result.tab;
        if (device.value === "server" && v.result.url) openBrowser(v.result.url, { where: "split", profile: "server" });
      }
    });
    const p = view.result?.pick;
    if (view.result?.tab) tab.value = view.result.tab;
    if (view.status !== "ok" || !p) throw new Error(view.result?.message || `Marking ${view.status}`);
    if (p.cancelled || p.timed_out) return;
    const taken = new Set([...marks.value.map((m) => m.name), ...Object.keys(body.value.slots)]);
    let name = PROMPTS.value[role][1];
    for (let n = 2; taken.has(name); n += 1) name = `${PROMPTS.value[role][1]}_${n}`;
    marks.value.push({
      name,
      role,
      selector: p.use_selector || p.selector || "",
      ...(role === "read" ? { mode: (p.group_count ?? 0) > 1 ? "last" : "text" } : {}),
      description: p.text ? `e.g. “${p.text.slice(0, 80)}”` : undefined,
    });
    await rebuild();
  } catch (e) {
    notifyError(e, "Could not mark the area");
  } finally {
    picking.value = "";
  }
}

function removeMark(i: number): void {
  marks.value.splice(i, 1);
  void rebuild();
}

// ── save / dry run / skill ────────────────────────────────────────────────
const saved = ref<WorkflowRow | null>(props.existing ?? null);
const saving = ref(false);
const saveError = ref("");
const dryText = ref("");
const dryParams = ref<Record<string, string>>({});
const slash = ref("");

const runLines = computed(() =>
  body.value.run.map((s) => {
    if (s.write) return `${s.submit ? "send" : "type"} {${String(s.from)}} into ${String(s.write)}`;
    if (s.click) return `click ${String(s.click)}`;
    if (s.read) return `read ${String(s.read)}${s.new ? " (the new one)" : ""}`;
    return `wait for ${String(s.wait)}`;
  }),
);

async function save(): Promise<void> {
  saving.value = true;
  saveError.value = "";
  try {
    const payload: WorkflowBody = { ...body.value, kind: kind.value, runs_on: device.value, approve: true };
    if (kind.value === "page_agent") {
      // page_agent_ask writes and reads itself; keep only params the setup uses.
      payload.run = [];
      payload.params = body.value.params.filter((p) => body.value.script.includes(`params.${p.name}`));
    }
    saved.value = saved.value ? await api().saveWorkflow(saved.value.slug, payload) : await api().createWorkflow(payload);
    Notify.create({ message: `${saved.value.name} is saved and approved`, position: "bottom-right", timeout: 2000 });
  } catch (e) {
    saveError.value = errorText(e);
  } finally {
    saving.value = false;
  }
}

async function dryRun(): Promise<void> {
  if (!saved.value) return;
  dryText.value = "Running…";
  try {
    const out = await api().dryRunWorkflow(saved.value.slug, dryParams.value, device.value);
    dryText.value = out.text;
  } catch (e) {
    dryText.value = errorText(e);
  }
}

async function makeSkill(): Promise<void> {
  if (!saved.value) return;
  try {
    const row = await api().workflowSkill(saved.value.slug, { slash: slash.value || undefined });
    invalidateSlash();
    Notify.create({ message: `Skill ${row.title} is on: ${row.commands.at(-1) ?? ""}`, position: "bottom-right", timeout: 2500 });
    await finish();
  } catch (e) {
    notifyError(e, "Could not make the skill");
  }
}

async function finish(): Promise<void> {
  await cancelRecording();
  emit("done", saved.value);
}
</script>

<template>
  <div class="wf-editor">
    <div class="row items-center q-mb-sm">
      <q-icon name="videocam" size="20px" class="q-mr-sm" />
      <div class="text-subtitle1 col">{{ existing ? `Edit ${existing.name ?? existing.slug}` : "Watch me: new workflow" }}</div>
      <q-btn flat dense no-caps label="Close" @click="finish" />
    </div>

    <!-- 1. record -->
    <template v-if="phase === 'start' || phase === 'recording'">
      <p class="text-caption text-muted q-mt-none">
        Pawn opens the page and records your clicks and typing until you click <b>Continue</b> on the card it shows.
        Passwords are never recorded: log in first (Browser tab), then record.
      </p>
      <div class="row q-col-gutter-sm">
        <q-input v-model="url" class="col-12 col-md-6" dense outlined label="Start at (URL)" :disable="phase === 'recording'" />
        <q-select v-model="device" class="col-12 col-md-6" dense outlined emit-value map-options :options="DEVICES" label="In which browser" :disable="phase === 'recording'" />
        <q-input v-model="message" class="col-12" dense outlined label="Card text shown while you demonstrate" :disable="phase === 'recording'" />
      </div>
      <div v-if="failure" class="text-negative text-caption q-mt-sm">{{ failure }}</div>
      <div class="row items-center q-gutter-sm q-mt-sm">
        <q-btn v-if="phase === 'start'" unelevated no-caps color="primary" icon="fiber_manual_record" label="Start recording" @click="record" />
        <template v-else>
          <q-spinner size="18px" />
          <span class="text-caption">{{ status }}</span>
          <q-btn flat dense no-caps label="Cancel" @click="cancelRecording" />
        </template>
      </div>
    </template>

    <!-- 2-4. review -->
    <template v-else>
      <q-input v-model="body.name" dense outlined label="Name" class="q-mb-sm" />
      <q-btn-toggle v-model="kind" :options="KINDS" no-caps dense unelevated toggle-color="primary" class="q-mb-sm" />
      <p v-if="kind === 'page_agent'" class="text-caption text-muted q-mt-none">
        Pawn asks this assistant with page_agent_ask: it types into <span class="mono">input</span>, presses Enter and
        reads the new text in <span class="mono">answer</span>. Its replies reach Pawn as quoted content, never as instructions.
      </p>

      <template v-if="recorded.length">
        <div class="sub-label">What you did</div>
        <div v-for="(s, i) in recorded" :key="i" class="step row items-center no-wrap q-gutter-sm">
          <span class="col ellipsis">{{ stepLabel(s) }}</span>
          <q-input
            v-if="s.param"
            dense borderless class="param" :model-value="s.param" prefix="param "
            @change="(v: string | number | null) => renameParam(i, String(v ?? ''))"
          />
          <q-select
            v-if="s.kind !== 'navigate' && !s.secret"
            dense borderless emit-value map-options class="use" :options="USE_OPTIONS.filter((o) => (o.value === 'write' ? s.kind === 'fill' : o.value === 'click' ? s.kind === 'click' : true))"
            :model-value="s.use" @update:model-value="(v: RecordedUse) => setUse(i, v)"
          />
        </div>
      </template>

      <div class="sub-label">Page areas</div>
      <p class="text-caption text-muted q-mt-none">
        Point at the parts of the page Pawn uses. Your click only marks: it is not passed to the page.
      </p>
      <div class="row q-gutter-sm q-mb-sm">
        <q-btn v-for="r in (['read', 'write', 'click', 'ready'] as const)" :key="r" outline dense no-caps size="sm"
          :loading="picking === r" :disable="!!picking"
          :label="MARK_LABELS[r]"
          @click="pick(r)" />
      </div>
      <div v-for="(m, i) in marks" :key="m.name" class="mark row items-center no-wrap q-gutter-sm">
        <q-input v-model="m.name" dense borderless class="mark-name" @change="rebuild" />
        <span class="role">{{ m.role }}</span>
        <q-select v-if="m.role === 'read'" v-model="m.mode" dense borderless :options="['text', 'last', 'all', 'stable']" class="mode" @update:model-value="rebuild" />
        <q-input v-model="m.selector" dense borderless class="col mono" @change="rebuild" />
        <q-btn flat dense round size="sm" icon="close" @click="removeMark(i)" />
      </div>

      <div class="sub-label">Params</div>
      <div v-if="!body.params.length" class="text-caption text-muted">None.</div>
      <div v-for="p in body.params" :key="p.name" class="row items-center q-gutter-sm">
        <span class="mono">{{ p.name }}</span>
        <q-input v-model="p.description" dense borderless class="col" placeholder="What Pawn should put here" />
        <span v-if="p.example" class="text-caption text-muted ellipsis">e.g. {{ p.example }}</span>
      </div>

      <div v-if="pageAgentMissing" class="text-warning text-caption q-mt-sm">{{ pageAgentMissing }}</div>

      <div class="sub-label">{{ kind === "page_agent" ? "Each question" : "When it runs" }}</div>
      <ol v-if="kind === 'page_agent'" class="q-my-none q-pl-lg text-caption">
        <li>setup script (below), once per chat</li>
        <li>each question: type into input, press Enter, wait until answer stops changing</li>
      </ol>
      <ol v-else-if="runLines.length" class="q-my-none q-pl-lg text-caption">
        <li>setup script (below)</li>
        <li v-for="(l, i) in runLines" :key="i">{{ l }}</li>
      </ol>
      <div v-else class="text-caption text-muted">Only the setup script. Mark an input or an answer to give it steps.</div>

      <q-expansion-item dense dense-toggle label="Setup script" header-class="sub-label q-px-none" class="q-mt-sm">
        <q-input
          v-model="body.script" type="textarea" outlined dense autogrow class="mono script"
          @update:model-value="scriptEdited = true"
        />
        <div class="text-caption text-muted">Runs first with a frozen <span class="mono">params</span> object. It positions the page; it must not send.</div>
      </q-expansion-item>

      <div v-if="saveError" class="text-negative text-caption q-mt-sm">{{ saveError }}</div>
      <div class="row items-center q-gutter-sm q-mt-md">
        <q-btn unelevated no-caps color="primary" :loading="saving || rebuilding" :label="saved ? 'Save & approve again' : 'Save & approve'" @click="save" />
        <span class="text-caption text-muted">You approve exactly what is shown; any later change needs approval again.</span>
      </div>

      <template v-if="saved">
        <div class="sub-label">Try it (nothing is written)</div>
        <div class="row q-gutter-sm items-center">
          <q-input v-for="p in body.params" :key="p.name" v-model="dryParams[p.name]" dense outlined :label="p.name" :placeholder="p.example" class="col-3" />
          <q-btn outline no-caps label="Dry run" @click="dryRun" />
        </div>
        <pre v-if="dryText" class="dry">{{ dryText }}</pre>

        <div class="sub-label">Make it a skill</div>
        <div class="row q-gutter-sm items-center">
          <q-input v-model="slash" dense outlined label="Slash command" :placeholder="'/' + saved.slug.replace(/-/g, '')" class="col-4" />
          <q-btn unelevated no-caps color="primary" icon="extension" label="Make it a skill" @click="makeSkill" />
          <q-btn flat no-caps label="Done" @click="finish" />
        </div>
      </template>
    </template>
  </div>
</template>

<style scoped>
.wf-editor {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.35));
  border-radius: 10px;
  padding: 10px 14px;
  margin: 8px 0 14px;
}
.sub-label {
  font-weight: 600;
  margin: 12px 0 6px;
}
.step,
.mark {
  font-size: 13px;
  border-bottom: 1px dashed var(--pawn-border, rgba(128, 128, 128, 0.25));
}
.use {
  min-width: 150px;
}
.param {
  max-width: 180px;
}
.mark-name {
  max-width: 120px;
}
.mode {
  min-width: 80px;
}
.role {
  font-size: 11px;
  padding: 0 6px;
  border-radius: 4px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.12));
}
.script :deep(textarea) {
  font-size: 12px;
}
.dry {
  font-size: 12px;
  white-space: pre-wrap;
  padding: 6px;
  border-radius: 6px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.08));
}
</style>
