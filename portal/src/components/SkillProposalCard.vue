<script setup lang="ts">
// A skill Pawn proposed: what it would add or change (as a diff), with
// Approve / Reject. Shown under the chat answer that proposed it and in
// Settings → Skills. Approve sends the hash you were shown, so a proposal
// that changed since is refused.
import { onMounted, ref } from "vue";
import { Notify } from "quasar";
import { api, HttpError, type SkillProposal, type SkillProposalRef } from "@/api";
import { errorText, notifyError } from "@/lib/errors";
import { invalidateSlash } from "@/lib/slash";
import StatusBadge from "@/components/StatusBadge.vue";

const props = defineProps<{
  /** A ref from a chat answer (loads the detail), or the detail itself. */
  proposal: SkillProposalRef | SkillProposal;
  /** Start with the diff open (Settings). */
  open?: boolean;
}>();
const emit = defineEmits<{ (e: "resolved", slug: string, approved: boolean): void }>();

const detail = ref<SkillProposal | null>("diff" in props.proposal ? (props.proposal as SkillProposal) : null);
const showDiff = ref(!!props.open);
const busy = ref(false);
const done = ref<"" | "approved" | "rejected" | "gone">("");

onMounted(async () => {
  if (detail.value) return;
  try {
    detail.value = await api().getSkillProposal(props.proposal.slug);
    // A newer proposal for the same skill replaced the one this card was about.
    if (detail.value.sha256 !== props.proposal.sha256) done.value = "gone";
  } catch (e) {
    if (e instanceof HttpError && e.status === 404) done.value = "gone";
  }
});

function lineClass(line: string): string {
  if (line.startsWith("+++") || line.startsWith("---")) return "meta";
  if (line.startsWith("+")) return "add";
  if (line.startsWith("-")) return "del";
  if (line.startsWith("@@")) return "meta";
  return "";
}

async function approve(): Promise<void> {
  if (!detail.value) return;
  busy.value = true;
  try {
    const row = await api().approveSkillProposal(detail.value.slug, detail.value.sha256);
    invalidateSlash();
    done.value = "approved";
    Notify.create({ message: `${row.title} is on: ${row.commands.at(-1)}`, position: "bottom-right", timeout: 2200 });
    emit("resolved", detail.value.slug, true);
  } catch (e) {
    if (e instanceof HttpError && (e.status === 409 || e.status === 404)) {
      done.value = "gone";
      Notify.create({ message: `Not approved: ${errorText(e)}`, position: "bottom-right" });
    } else notifyError(e, "Could not approve the skill");
  } finally {
    busy.value = false;
  }
}

async function reject(): Promise<void> {
  busy.value = true;
  try {
    await api().rejectSkillProposal(props.proposal.slug);
    done.value = "rejected";
    emit("resolved", props.proposal.slug, false);
  } catch (e) {
    notifyError(e, "Could not reject the skill");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div class="skill-proposal">
    <div class="row items-center no-wrap q-gutter-sm">
      <q-icon name="extension" size="18px" />
      <div class="col">
        <div>
          <span class="text-weight-medium">{{ proposal.change ? "Change to" : "New skill" }} {{ proposal.title }}</span>
          <span v-for="c in proposal.commands" :key="c" class="mono chip">{{ c }}</span>
        </div>
        <div v-if="detail" class="text-caption text-muted ellipsis">{{ detail.description }}</div>
      </div>
      <StatusBadge v-if="done === 'approved'" kind="ok" label="approved" />
      <StatusBadge v-else-if="done === 'rejected'" kind="neutral" label="rejected" />
      <StatusBadge v-else-if="done === 'gone'" kind="neutral" label="replaced or resolved" />
      <template v-else>
        <q-btn flat dense no-caps size="sm" :label="showDiff ? 'Hide' : 'Review'" @click="showDiff = !showDiff" />
        <q-btn flat dense no-caps size="sm" label="Reject" :disable="busy" @click="reject" />
        <q-btn unelevated dense no-caps size="sm" color="primary" label="Approve" :loading="busy" :disable="!detail || !!detail.errors.length" @click="approve" />
      </template>
    </div>
    <div v-if="showDiff && detail && !done" class="q-mt-xs">
      <div v-if="detail.errors.length" class="text-negative text-caption">{{ detail.errors.join("; ") }}</div>
      <div class="text-caption">
        <b>Tools:</b>
        <span v-if="!detail.tools.length" class="text-muted"> none</span>
        <span v-for="t in detail.tools" :key="t" class="mono chip">{{ t }}</span>
        <span class="text-muted"> · {{ detail.auto_select ? "Pawn may pick it" : "slash only" }}</span>
      </div>
      <pre class="diff"><span v-for="(l, i) in detail.diff.split('\n')" :key="i" :class="lineClass(l)">{{ l }}
</span></pre>
    </div>
  </div>
</template>

<style scoped>
.skill-proposal {
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.3));
  border-radius: 8px;
  padding: 6px 10px;
  margin-top: 8px;
}
.chip {
  font-size: 11px;
  padding: 0 6px;
  border-radius: 4px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.12));
  margin-left: 4px;
}
.diff {
  font-size: 12px;
  max-height: 320px;
  overflow: auto;
  margin: 6px 0 0;
  padding: 6px;
  border-radius: 6px;
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.08));
  white-space: pre-wrap;
}
.add {
  color: var(--pawn-ok, #2e7d32);
}
.del {
  color: var(--pawn-danger, #c62828);
}
.meta {
  opacity: 0.6;
}
</style>
