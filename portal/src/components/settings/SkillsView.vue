<script setup lang="ts">
// Settings → Skills: user skills (vault notes under Pawn/Skills, approved by
// hash) and switches for the built-in skill modes. Saving here approves what
// you saved; a note the agent wrote or you edited in Obsidian waits for
// Approve (docs/SKILLS.md).
import { computed, onMounted, ref } from "vue";
import { Dialog, Notify } from "quasar";
import { api, HttpError, type SkillBody, type SkillRow, type SkillsPayload } from "@/api";
import { errorText, notifyError } from "@/lib/errors";
import { relativeTime } from "@/lib/time";
import StatusBadge, { type StatusKind } from "@/components/StatusBadge.vue";
import SkillProposalCard from "@/components/SkillProposalCard.vue";
import WorkflowsBlock from "@/components/settings/WorkflowsBlock.vue";
import { invalidateSlash } from "@/lib/slash";

const emit = defineEmits<{ (e: "loading", on: boolean): void }>();

const data = ref<SkillsPayload | null>(null);
const loading = ref(false);
const expanded = ref<Set<string>>(new Set());

async function refresh(): Promise<void> {
  if (loading.value) return;
  loading.value = true;
  emit("loading", true);
  try {
    data.value = await api().listSkills();
  } catch (e) {
    notifyError(e, "Could not load skills");
  } finally {
    loading.value = false;
    emit("loading", false);
  }
}
defineExpose({ refresh });
onMounted(() => void refresh());

const STATUS: Record<string, { kind: StatusKind; label: string }> = {
  active: { kind: "ok", label: "active" },
  disabled: { kind: "neutral", label: "off" },
  needs_approval: { kind: "warn", label: "needs approval" },
  changed: { kind: "warn", label: "changed, needs approval" },
  invalid: { kind: "danger", label: "invalid" },
};
const ORIGIN: Record<string, string> = { user: "", agent: "by Pawn", template: "template", builtin: "" };

const waiting = computed(() => (data.value?.user ?? []).filter((s) => s.status === "needs_approval" || s.status === "changed"));
const others = computed(() => (data.value?.user ?? []).filter((s) => !waiting.value.includes(s)));
const toolOptions = computed(() => (data.value?.tools ?? []).map((t) => ({ label: t.name, value: t.name, caption: t.summary })));

function toggle(slug: string): void {
  const next = new Set(expanded.value);
  if (next.has(slug)) next.delete(slug);
  else next.add(slug);
  expanded.value = next;
}

function replaceRow(row: SkillRow): void {
  invalidateSlash();
  if (!data.value) return;
  const list = row.kind === "builtin" ? data.value.builtin : data.value.user;
  const i = list.findIndex((r) => r.slug === row.slug);
  if (i >= 0) list.splice(i, 1, row);
  else list.push(row);
}

async function patch(row: SkillRow, body: Parameters<ReturnType<typeof api>["patchSkill"]>[1]): Promise<void> {
  try {
    replaceRow(await api().patchSkill(row.slug, body));
  } catch (e) {
    notifyError(e, "Could not change the skill");
  }
}

async function approve(row: SkillRow): Promise<void> {
  try {
    replaceRow(await api().approveSkill(row.slug, row.sha256 ?? ""));
    Notify.create({ message: `${row.title} is active`, position: "bottom-right", timeout: 1800 });
  } catch (e) {
    if (e instanceof HttpError && e.status === 409) {
      Notify.create({ message: "The note changed since you loaded it; check it again", position: "bottom-right" });
      await refresh();
    } else notifyError(e, "Could not approve the skill");
  }
}

function remove(row: SkillRow): void {
  Dialog.create({
    title: `Delete ${row.title}?`,
    message: `This deletes ${row.path} from the vault.`,
    cancel: true,
    ok: { label: "Delete", color: "negative", flat: true },
  }).onOk(async () => {
    try {
      await api().deleteSkill(row.slug);
      invalidateSlash();
      if (data.value) data.value.user = data.value.user.filter((r) => r.slug !== row.slug);
    } catch (e) {
      notifyError(e, "Could not delete the skill");
    }
  });
}

async function install(id: string): Promise<void> {
  try {
    const row = await api().installSkillTemplate(id);
    replaceRow(row);
    Notify.create({ message: `Added ${row.title} (${row.commands.at(-1)})`, position: "bottom-right", timeout: 2000 });
  } catch (e) {
    notifyError(e, "Could not add the template");
  }
}

// ── editor ──────────────────────────────────────────────────────────────────

const editing = ref<{ slug: string | null; body: SkillBody } | null>(null);
const saving = ref(false);
const editError = ref("");

function blank(): SkillBody {
  return { name: "", title: "", description: "", instructions: "## Instructions\n", tools: [], slash: "", auto_select: true, autonomy: "confirm", voice: false };
}

function openEditor(row?: SkillRow): void {
  editError.value = "";
  editing.value = row
    ? {
        slug: row.slug,
        body: {
          name: row.slug,
          title: row.title,
          description: row.description,
          instructions: row.instructions,
          tools: [...(row.tools ?? [])],
          workflows: [...(row.workflows ?? [])],
          slash: row.slash ?? "",
          auto_select: row.auto_select,
          autonomy: row.requested_autonomy ?? "confirm",
          voice: !!row.voice,
        },
      }
    : { slug: null, body: blank() };
}

async function save(): Promise<void> {
  if (!editing.value) return;
  saving.value = true;
  editError.value = "";
  const { slug, body } = editing.value;
  try {
    const row = slug ? await api().updateSkill(slug, { ...body, approve: true }) : await api().createSkill({ ...body, approve: true });
    replaceRow(row);
    editing.value = null;
  } catch (e) {
    editError.value = errorText(e);
    if (e instanceof HttpError) {
      // 422 from the server carries {"errors": [...]} as JSON text.
      try {
        const errs = (JSON.parse(e.detail) as { errors?: string[] }).errors;
        if (errs?.length) editError.value = errs.join("; ");
      } catch {
        /* plain text detail */
      }
    }
  } finally {
    saving.value = false;
  }
}
</script>

<template>
  <div v-if="data" class="skills-view">
    <p class="text-caption text-muted q-mt-none">
      A skill is a mode Pawn can switch into: instructions plus the tools it may use. Call one with its slash command
      (<span class="mono">/standup …</span>) or let Pawn pick it when <em>Auto</em> is on. Notes live in
      <span class="mono">{{ data.dir }}/</span>; a note edited outside this page waits for your approval.
    </p>

    <div class="row items-center q-gutter-sm q-mb-md">
      <q-btn unelevated color="primary" icon="add" label="New skill" no-caps @click="openEditor()" />
      <q-btn-dropdown v-if="data.templates.length" flat no-caps label="From a template">
        <q-list dense style="min-width: 280px">
          <q-item v-for="t in data.templates" :key="t.id" v-close-popup clickable @click="install(t.id)">
            <q-item-section>
              <q-item-label>{{ t.title }} <span class="mono text-muted">{{ t.slash }}</span></q-item-label>
              <q-item-label caption>{{ t.description }}</q-item-label>
            </q-item-section>
          </q-item>
        </q-list>
      </q-btn-dropdown>
    </div>

    <template v-if="data.proposals?.length">
      <div class="sub-label">Proposed by Pawn</div>
      <p class="text-caption text-muted q-mt-none">
        Pawn wrote these from your conversations. Nothing changes until you approve; a change to a skill you
        already use leaves the current version working meanwhile.
      </p>
      <SkillProposalCard
        v-for="p in data.proposals"
        :key="p.slug + p.sha256"
        :proposal="p"
        @resolved="refresh"
      />
    </template>

    <template v-for="block in [{ title: 'Waiting for approval', rows: waiting }, { title: 'Your skills', rows: others }]" :key="block.title">
      <div v-if="block.rows.length || block.title === 'Your skills'" class="sub-label">{{ block.title }}</div>
      <div v-if="block.title === 'Your skills' && !block.rows.length" class="text-caption text-muted q-mb-md">
        No skills yet. Start from a template or write a new one.
      </div>
      <div v-for="s in block.rows" :key="s.slug" class="skill-card">
        <div class="row items-center no-wrap q-gutter-sm">
          <q-btn flat dense round size="sm" :icon="expanded.has(s.slug) ? 'expand_less' : 'expand_more'" @click="toggle(s.slug)" />
          <div class="col">
            <div class="row items-center q-gutter-xs">
              <span class="text-weight-medium">{{ s.title }}</span>
              <span v-for="c in s.commands" :key="c" class="mono chip">{{ c }}</span>
              <StatusBadge :kind="STATUS[s.status]?.kind ?? 'neutral'" :label="STATUS[s.status]?.label ?? s.status" />
              <span v-if="ORIGIN[s.origin]" class="text-caption text-muted">{{ ORIGIN[s.origin] }}</span>
            </div>
            <div class="text-caption text-muted ellipsis">{{ s.description }}</div>
          </div>
          <template v-if="s.status === 'active' || s.status === 'disabled'">
            <q-toggle :model-value="s.enabled" dense label="On" @update:model-value="(v: boolean) => patch(s, { enabled: v })" />
            <q-toggle :model-value="s.auto_select" dense label="Auto" @update:model-value="(v: boolean) => patch(s, { auto_select: v })">
              <q-tooltip>Pawn may pick this skill on its own. Off: only by its slash command.</q-tooltip>
            </q-toggle>
          </template>
          <q-btn v-if="s.status === 'needs_approval' || s.status === 'changed'" unelevated dense no-caps color="primary" label="Approve" @click="approve(s)">
            <q-tooltip>Approve exactly this version (check the instructions and tools first)</q-tooltip>
          </q-btn>
          <q-btn flat dense round size="sm" icon="edit" aria-label="Edit" @click="openEditor(s)" />
          <q-btn flat dense round size="sm" icon="delete" aria-label="Delete" @click="remove(s)" />
        </div>
        <div v-if="expanded.has(s.slug) || s.status !== 'active'" class="skill-detail">
          <div v-if="s.errors?.length" class="text-negative text-caption q-mb-xs">{{ s.errors.join("; ") }}</div>
          <div class="text-caption">
            <b>Tools:</b>
            <span v-if="!s.tools?.length" class="text-muted"> none</span>
            <span v-for="t in s.tools ?? []" :key="t" class="mono chip">{{ t }}</span>
          </div>
          <div v-if="s.workflows?.length" class="text-caption"><b>Workflows:</b> {{ s.workflows.join(", ") }}</div>
          <div class="text-caption row items-center q-gutter-sm">
            <span><b>Sending and acting:</b></span>
            <q-btn-toggle
              :model-value="s.autonomy"
              dense
              no-caps
              unelevated
              size="sm"
              toggle-color="primary"
              :options="[
                { label: 'Ask me each time', value: 'confirm' },
                { label: 'Act on its own', value: 'auto', disable: s.requested_autonomy !== 'auto' },
              ]"
              @update:model-value="(v: 'confirm' | 'auto') => patch(s, { autonomy: v })"
            />
            <span v-if="s.approved_at" class="text-muted">approved {{ relativeTime(s.approved_at) }}</span>
          </div>
          <pre class="instructions">{{ s.instructions }}</pre>
          <div class="text-caption text-muted mono">{{ s.path }}</div>
        </div>
      </div>
    </template>

    <WorkflowsBlock :rows="data.workflows ?? []" @changed="refresh" />

    <div class="sub-label q-mt-lg">Built-in skills</div>
    <p class="text-caption text-muted q-mt-none">Turn a mode off, or keep it for when you ask for it by name (Auto off).</p>
    <div v-for="b in data.builtin" :key="b.slug" class="skill-card">
      <div class="row items-center no-wrap q-gutter-sm">
        <q-btn flat dense round size="sm" :icon="expanded.has('b:' + b.slug) ? 'expand_less' : 'expand_more'" @click="toggle('b:' + b.slug)" />
        <div class="col">
          <span class="mono">{{ b.slug }}</span>
          <div class="text-caption text-muted ellipsis">{{ b.description }}</div>
        </div>
        <q-toggle :model-value="b.enabled" :disable="b.locked" dense label="On" @update:model-value="(v: boolean) => patch(b, { enabled: v })" />
        <q-toggle :model-value="b.auto_select" :disable="b.locked || !b.enabled" dense label="Auto" @update:model-value="(v: boolean) => patch(b, { auto_select: v })" />
      </div>
      <div v-if="expanded.has('b:' + b.slug)" class="skill-detail">
        <div class="text-caption">
          <b>Tools:</b>
          <span v-if="b.tools === null" class="text-muted"> all</span>
          <span v-for="t in b.tools ?? []" :key="t" class="mono chip">{{ t }}</span>
        </div>
        <pre class="instructions">{{ b.instructions }}</pre>
      </div>
    </div>

    <q-dialog :model-value="!!editing" persistent @update:model-value="(v: boolean) => !v && (editing = null)">
      <q-card v-if="editing" style="width: 720px; max-width: 95vw">
        <q-card-section class="row items-center q-pb-sm">
          <div class="text-h6">{{ editing.slug ? `Edit ${editing.body.title || editing.slug}` : "New skill" }}</div>
          <q-space />
          <q-btn flat round dense icon="close" @click="editing = null" />
        </q-card-section>
        <q-card-section class="q-gutter-sm q-pt-none">
          <div class="row q-col-gutter-sm">
            <q-input v-model="editing.body.title" class="col-6" dense outlined label="Title" />
            <q-input v-model="editing.body.name" class="col-3" dense outlined label="Name" :disable="!!editing.slug" hint="a-z, 0-9, _" />
            <q-input v-model="editing.body.slash" class="col-3" dense outlined label="Slash" placeholder="/teams" />
          </div>
          <q-input
            v-model="editing.body.description"
            dense
            outlined
            autogrow
            label="When to use it"
            hint="Pawn reads this to decide when to pick the skill on its own."
          />
          <q-select
            v-model="editing.body.tools"
            :options="toolOptions"
            emit-value
            map-options
            multiple
            use-chips
            dense
            outlined
            options-dense
            label="Tools it may use"
          >
            <template #option="scope">
              <q-item v-bind="scope.itemProps">
                <q-item-section>
                  <q-item-label class="mono">{{ scope.opt.label }}</q-item-label>
                  <q-item-label caption>{{ scope.opt.caption }}</q-item-label>
                </q-item-section>
              </q-item>
            </template>
          </q-select>
          <q-input
            v-model="editing.body.instructions"
            type="textarea"
            outlined
            label="Instructions"
            input-class="mono"
            input-style="min-height: 220px"
          />
          <div class="row items-center q-gutter-md">
            <q-toggle v-model="editing.body.auto_select" label="Pawn may pick it on its own" />
            <q-toggle v-model="editing.body.voice" label="Available on voice" />
            <q-toggle
              :model-value="editing.body.autonomy === 'auto'"
              label="May act without asking"
              @update:model-value="(v: boolean) => editing && (editing.body.autonomy = v ? 'auto' : 'confirm')"
            >
              <q-tooltip>Lets you switch this skill to “act on its own” later. Off: every send or click is confirmed.</q-tooltip>
            </q-toggle>
          </div>
          <div v-if="editError" class="text-negative text-caption">{{ editError }}</div>
        </q-card-section>
        <q-card-actions align="right">
          <q-btn flat no-caps label="Cancel" @click="editing = null" />
          <q-btn unelevated no-caps color="primary" label="Save and approve" :loading="saving" @click="save" />
        </q-card-actions>
      </q-card>
    </q-dialog>
  </div>
</template>

<style scoped>
.skill-card {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.25));
  border-radius: 8px;
  padding: 6px 10px;
  margin-bottom: 8px;
}
.skill-detail {
  margin: 6px 0 2px 36px;
}
.chip {
  font-size: 11px;
  padding: 0 6px;
  border-radius: 4px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.12));
  margin-left: 4px;
}
.instructions {
  white-space: pre-wrap;
  font-size: 12px;
  max-height: 240px;
  overflow: auto;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.08));
  padding: 8px;
  border-radius: 6px;
  margin: 6px 0;
}
.sub-label {
  font-weight: 600;
  margin: 12px 0 6px;
}
</style>
