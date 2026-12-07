<script setup lang="ts">
// Case and Matrix views of a user board (docs/plans/BOARDS_V2.md, phase 2):
// the board as a case file instead of a cork wall.
//
//   QUESTION · leaning claim · since you last looked
//   claim columns, least contradicted first, FOR | AGAINST side by side,
//     five facts a side (the rest fold), cross-claim chips
//   on the question · not sorted yet · context
//
// Strings are not drawn here: position says how a card relates. Hovering a
// card lights the claims it bears on. Click opens the dossier, shift-click
// adds to the selection the board chat asks about; "Show on the wall" in the
// dossier switches to the Web view focused on the card.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type BrainNode, type ItemAction } from "@/api";
import { useBrainmapStore } from "@/stores/brainmap";
import { useBoardsStore } from "@/stores/boards";
import { caseLayout, fold, sinceParts, type CaseFact, type Side } from "@/lib/brainmap/case";
import { confirmAction } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import CaseCard from "./CaseCard.vue";
import MatrixView from "./MatrixView.vue";
import DossierDrawer from "./DossierDrawer.vue";

const props = withDefaults(defineProps<{ board: string; mode: "case" | "matrix"; active?: boolean }>(), {
  active: true,
});
const emit = defineEmits<{ title: [title: string]; web: [focus: string] }>();

const store = useBrainmapStore(props.board);
const boards = useBoardsStore();
const PER_SIDE = 5;

onMounted(() => store.attach());
onBeforeUnmount(() => store.detach());

const layout = computed(() => caseLayout(store.graph));
const meta = computed(() => store.meta);
const claimTitles = computed(() => new Map(layout.value.claims.map((c) => [c.claim.id, c.claim.title])));
const canAsk = computed(() => meta.value?.kind !== "lens" && meta.value?.kind !== "items");

watch(
  () => meta.value?.title,
  (t) => t && emit("title", t),
  { immediate: true },
);

// ── the question ──────────────────────────────────────────────────────────
const editingQ = ref(false);
const qDraft = ref("");
const qInput = ref<HTMLInputElement | null>(null);
const saving = ref(false);

function editQuestion(): void {
  qDraft.value = layout.value.question?.title ?? "";
  editingQ.value = true;
  void nextTick(() => qInput.value?.focus());
}

async function useCandidate(question: string): Promise<void> {
  qDraft.value = question;
  await saveQuestion();
}

async function saveQuestion(): Promise<void> {
  const text = qDraft.value.trim();
  if (!text || saving.value) return;
  saving.value = true;
  try {
    boards.upsert(await api().setBoardQuestion(props.board, text));
    editingQ.value = false;
    await store.load();
  } catch (e) {
    notifyError(e, "Could not set the question");
  } finally {
    saving.value = false;
  }
}

const verdict = computed(() => meta.value?.verdict ?? null);
const leading = computed(() => {
  const id = verdict.value?.claim_id ? `subject:${verdict.value.claim_id}` : layout.value.leading;
  return id ? (claimTitles.value.get(id) ?? null) : null;
});
const CONF: Record<string, number> = { low: 1, medium: 2, high: 3 };

// ── since you last looked ────────────────────────────────────────────────
const since = computed(() => (meta.value?.seen_at ? sinceParts(store.graph) : []));
const seenLabel = computed(() => {
  const at = meta.value?.seen_at;
  if (!at) return "";
  const d = new Date(at.endsWith("Z") || at.includes("+") ? at : `${at}Z`);
  return d.toLocaleString(undefined, { weekday: "short", hour: "2-digit", minute: "2-digit" });
});

// ── claims ────────────────────────────────────────────────────────────────
const claimDraft = ref("");
const addingClaim = ref(false);

async function addClaim(): Promise<void> {
  const text = claimDraft.value.trim();
  if (!text || addingClaim.value) return;
  addingClaim.value = true;
  try {
    await api().addBoardClaim(props.board, text);
    claimDraft.value = "";
    await store.load();
  } catch (e) {
    notifyError(e, "Could not add the claim");
  } finally {
    addingClaim.value = false;
  }
}

async function claimVerb(node: BrainNode, verb: "accept" | "dismiss"): Promise<void> {
  if (verb === "dismiss" && !node.proposed) {
    const ok = await confirmAction("Retire claim", `Retire “${node.title.slice(0, 80)}”? Its evidence stays on the board.`);
    if (!ok) return;
  }
  await store.subjectStatus(node, verb === "accept" ? "active" : "dismissed");
}

// ── folds and hover ──────────────────────────────────────────────────────
const open = ref<Set<string>>(new Set());
function toggleFold(key: string): void {
  const next = new Set(open.value);
  if (next.has(key)) next.delete(key);
  else next.add(key);
  open.value = next;
}
function sideList(claimId: string, side: Side, list: CaseFact[]) {
  return fold(list, PER_SIDE, open.value.has(`${claimId}:${side}`));
}

const hover = ref<CaseFact | null>(null);
const litClaims = computed(() => {
  const f = hover.value;
  if (!f) return new Set<string>();
  const out = new Set(f.cross.map((c) => c.claim));
  const home = layout.value.claims.find((c) => Object.values(c.sides).some((l) => l.includes(f)));
  if (home) out.add(home.claim.id);
  return out;
});

// ── selection and dossier ────────────────────────────────────────────────
const selectedId = ref<string | null>(null);
const selected = computed(() => (selectedId.value ? (store.nodeById.get(selectedId.value) ?? null) : null));

function openCard(id: string, ev?: MouseEvent): void {
  if (ev?.shiftKey) {
    store.toggleSelect(id);
    return;
  }
  selectedId.value = selectedId.value === id ? null : id;
}

function linksOf(id: string): number {
  return store.graph.edges.filter((e) => e.from === id || e.to === id).length;
}

const ITEM_VERBS = new Set(["check", "todo", "file", "task", "later", "mute", "ignore", "delete", "approve", "reject"]);

async function onVerb(node: BrainNode, verb: string): Promise<void> {
  if (node.meta.proposal_id && (verb === "accept" || verb === "dismiss")) {
    await store.decide(node, verb === "accept" ? "accept" : "reject");
  } else if (verb === "remove") {
    await store.removeCards([node.id]);
    selectedId.value = null;
  } else if (ITEM_VERBS.has(verb)) {
    if (verb === "delete" && !(await confirmAction("Delete item", `Delete “${node.title.slice(0, 80)}”?`))) return;
    await store.itemAction(node, verb as ItemAction);
  } else if (verb === "accept") await store.subjectStatus(node, "active");
  else if (verb === "dismiss") {
    await store.subjectStatus(node, "dismissed");
    selectedId.value = null;
  } else if (verb === "done" || verb === "resolved") await store.subjectStatus(node, verb);
  else if (verb === "council" && node.meta.subject_id) {
    try {
      await api().emergenceCouncil(node.meta.subject_id);
      Notify.create({ message: "Council convened. The note appears when the personas finish.", position: "bottom-right" });
    } catch (e) {
      notifyError(e, "Could not convene the council");
    }
  } else emit("web", node.id); // pull the thread, pin elsewhere…: the wall does those
}

function onKey(ev: KeyboardEvent): void {
  if (!props.active) return;
  const t = ev.target as HTMLElement;
  if (t.closest("input, textarea, [contenteditable=true]")) return;
  if (ev.key === "Escape" && selectedId.value) {
    selectedId.value = null;
    ev.preventDefault();
  }
}
onMounted(() => window.addEventListener("keydown", onKey));
onBeforeUnmount(() => window.removeEventListener("keydown", onKey));

const SIDE_LABEL: Record<Side, string> = { for: "For", against: "Against", resolves: "Settles it", context: "Mentions" };
</script>

<template>
  <div class="case-file">
    <div class="case-scroll">
    <header class="q-block">
      <div class="q-label">
        QUESTION
      </div>
      <template v-if="editingQ || (!layout.question && canAsk)">
        <form class="q-form" @submit.prevent="saveQuestion">
          <input
            ref="qInput"
            v-model="qDraft"
            class="q-input"
            maxlength="300"
            :placeholder="layout.question ? 'Rephrase the question' : 'What is this board trying to answer? A question makes it a case file.'"
            @keydown.esc="editingQ = false"
          />
          <q-btn dense unelevated no-caps color="amber-8" text-color="black" label="Set" type="submit" :loading="saving" :disable="!qDraft.trim()" />
          <q-btn v-if="editingQ" dense flat no-caps label="Cancel" @click="editingQ = false" />
        </form>
      </template>
      <div v-else-if="layout.question" class="q-row">
        <h2 class="q-title" @dblclick="editQuestion">{{ layout.question.title }}</h2>
        <q-btn v-if="canAsk" dense flat round size="sm" icon="edit" class="q-edit" @click="editQuestion">
          <q-tooltip>Rephrase the question</q-tooltip>
        </q-btn>
      </div>
      <div v-if="layout.question && !editingQ" class="leaning" :class="{ none: !leading }">
        <template v-if="leading">
          Leaning: <b>{{ leading }}</b>
          <span v-if="verdict?.confidence" class="conf" :title="`${verdict.confidence} confidence`">
            <i v-for="i in 3" :key="i" :class="{ on: i <= (CONF[verdict.confidence] ?? 0) }" />
          </span>
          <span v-else class="by">by the evidence so far</span>
        </template>
        <template v-else>{{ layout.claims.length ? "No claim leads yet" : "No claims yet" }}</template>
      </div>
      <div v-else-if="!layout.question && !canAsk" class="q-none">A lens has no question: it collects what matches its query. Use the Web view, or start a question board from its cards.</div>
      <div v-if="meta?.state === 'concluded' && verdict?.summary" class="banner concluded">
        <q-icon name="gavel" size="15px" />
        <span><b>Concluded.</b> {{ verdict.summary }} New evidence against it reopens the board.</span>
      </div>
      <div v-else-if="verdict?.summary" class="verdict">{{ verdict.summary }}</div>
      <div v-if="verdict?.changed && meta?.state !== 'draft'" class="changed">
        <span class="g-label">CHANGED</span> {{ verdict.changed }}
      </div>
      <div v-if="meta?.state === 'stalled'" class="banner stalled">
        <q-icon name="front_hand" size="15px" />
        <span>
          <b>Stalled: Pawn needs you.</b>
          {{ verdict?.ask || "Nothing has moved for a few shifts. Add evidence, a claim, or rephrase the question." }}
        </span>
      </div>
      <div v-if="!layout.question && canAsk && verdict?.candidates?.length" class="candidates">
        <span class="g-label">PAWN SUGGESTS A QUESTION</span>
        <div v-for="(c, i) in verdict.candidates" :key="i" class="cand">
          <span class="cq">{{ c.question }}</span>
          <span class="cov">{{ Math.round((c.coverage ?? 0) * 100) }}% of the cards</span>
          <button type="button" :disabled="saving" @click="useCandidate(c.question)">Use this question</button>
        </div>
        <div v-if="verdict.themes?.length" class="themes">
          Themes: <span v-for="t in verdict.themes" :key="t.name" class="theme">{{ t.name }} ({{ t.cards.length }})</span>
        </div>
      </div>
      <div v-if="since.length" class="since">
        <q-icon name="schedule" size="13px" />
        Since you last looked<template v-if="seenLabel"> ({{ seenLabel }})</template>: {{ since.join(", ") }}
        <button type="button" @click="store.markSeen()">Mark seen</button>
      </div>
      <div v-if="verdict?.gaps?.length" class="gaps">
        <span class="g-label">GAPS</span>
        <span v-for="(g, i) in verdict.gaps" :key="i">{{ i + 1 }}. {{ g }}</span>
      </div>
    </header>

    <MatrixView v-if="mode === 'matrix'" :layout="layout" :selected="selectedId" @open="openCard" />

    <template v-else>
      <div v-if="layout.question" class="claims">
        <section
          v-for="c in layout.claims"
          :key="c.claim.id"
          class="claim"
          :class="{ leading: leading === c.claim.title, lit: litClaims.has(c.claim.id), hunch: c.claim.proposed }"
        >
          <div class="c-head" :class="{ selected: selectedId === c.claim.id }" @click="(e) => openCard(c.claim.id, e)">
            <div class="c-meta">
              <span class="c-kind">{{ c.claim.proposed ? "HUNCH" : "CLAIM" }}</span>
              <span v-if="c.claim.meta.new" class="new-dot" title="New since you last looked" />
              <q-space />
              <span class="tally f" title="Weighted evidence that fits">✓ {{ c.forWeight }}</span>
              <span class="tally a" title="Weighted evidence against: what ranks the claims">✗ {{ c.againstWeight }}</span>
            </div>
            <div class="c-title">{{ c.claim.title }}</div>
            <div v-if="c.claim.proposed" class="c-acts" @click.stop>
              <button type="button" @click="claimVerb(c.claim, 'accept')">Keep as a claim</button>
              <button type="button" class="hot" @click="claimVerb(c.claim, 'dismiss')">Burn</button>
            </div>
          </div>
          <div class="sides">
            <div v-for="side in ['for', 'against'] as Side[]" :key="side" class="side" :class="`s-${side}`">
              <div class="s-head">{{ SIDE_LABEL[side] }}</div>
              <CaseCard
                v-for="f in sideList(c.claim.id, side, c.sides[side]).shown"
                :key="f.node.id"
                :node="f.node"
                :side="f.side"
                :why="f.why"
                :weight="f.weight"
                :cross="f.cross"
                :claim-titles="claimTitles"
                :selected="selectedId === f.node.id || store.selection.has(f.node.id)"
                @open="(e) => openCard(f.node.id, e)"
                @hover="(on) => (hover = on ? f : null)"
              />
              <button
                v-if="sideList(c.claim.id, side, c.sides[side]).more"
                type="button"
                class="more"
                @click="toggleFold(`${c.claim.id}:${side}`)"
              >
                +{{ sideList(c.claim.id, side, c.sides[side]).more }} more
              </button>
              <button
                v-else-if="open.has(`${c.claim.id}:${side}`)"
                type="button"
                class="more"
                @click="toggleFold(`${c.claim.id}:${side}`)"
              >
                Fold
              </button>
              <div v-if="!c.sides[side].length" class="s-empty">—</div>
            </div>
          </div>
          <div v-if="c.sides.resolves.length || c.sides.context.length" class="also">
            <CaseCard
              v-for="f in [...c.sides.resolves, ...c.sides.context]"
              :key="f.node.id"
              :node="f.node"
              :side="f.side"
              :why="f.why"
              :weight="f.weight"
              :cross="f.cross"
              :claim-titles="claimTitles"
              :selected="selectedId === f.node.id"
              @open="(e) => openCard(f.node.id, e)"
              @hover="(on) => (hover = on ? f : null)"
            />
          </div>
        </section>

        <section class="claim add">
          <div class="c-head">
            <div class="c-meta"><span class="c-kind">NEW CLAIM</span></div>
            <form @submit.prevent="addClaim">
              <textarea
                v-model="claimDraft"
                rows="3"
                maxlength="200"
                placeholder="A candidate answer to the question. Keep two to five open."
                @keydown.enter.exact.prevent="addClaim"
              />
              <q-btn dense unelevated no-caps label="Add claim" color="cyan-9" type="submit" :loading="addingClaim" :disable="!claimDraft.trim()" />
            </form>
          </div>
        </section>
      </div>

      <div class="shelves">
        <section v-if="layout.onQuestion.length" class="shelf">
          <h3>On the question <small>bears on the question, not on one claim</small></h3>
          <div class="grid">
            <CaseCard
              v-for="f in layout.onQuestion"
              :key="f.node.id"
              :node="f.node"
              :side="f.side"
              :why="f.why"
              :weight="f.weight"
              :selected="selectedId === f.node.id || store.selection.has(f.node.id)"
              @open="(e) => openCard(f.node.id, e)"
            />
          </div>
        </section>
        <section v-if="layout.unsorted.length" class="shelf">
          <h3>Not sorted yet <small>on the board, not tied to {{ layout.question ? "the question or a claim" : "anything" }}</small></h3>
          <div class="grid">
            <CaseCard
              v-for="n in layout.unsorted"
              :key="n.id"
              :node="n"
              :why="(n.meta.why as string | null) ?? null"
              :weight="1 + (n.meta.stack?.length ?? 0)"
              :selected="selectedId === n.id || store.selection.has(n.id)"
              @open="(e) => openCard(n.id, e)"
            />
          </div>
        </section>
        <section v-if="layout.context.length" class="shelf">
          <h3>Context <small>threads, decisions and other subjects on the board</small></h3>
          <div class="grid">
            <CaseCard
              v-for="n in layout.context"
              :key="n.id"
              :node="n"
              :selected="selectedId === n.id || store.selection.has(n.id)"
              @open="(e) => openCard(n.id, e)"
            />
          </div>
        </section>
        <div
          v-if="store.loaded && !layout.claims.length && !layout.unsorted.length && !layout.context.length && !layout.onQuestion.length"
          class="empty"
        >
          Nothing on the board yet. Drop cards on it from the Inbox, a chat or the Web view: they wait in the tray (T).
        </div>
      </div>
    </template>
    </div>

    <DossierDrawer
      v-if="selected"
      :node="selected"
      :busy="store.busy.has(selected.id)"
      :links="linksOf(selected.id)"
      @close="selectedId = null"
      @verb="(v) => onVerb(selected!, v)"
      @focus="emit('web', selected!.id)"
    />
    <q-inner-loading :showing="store.loading && !store.loaded" dark color="accent" />
  </div>
</template>

<style scoped>
.case-file {
  position: absolute;
  inset: 0;
  overflow: hidden;
  background:
    radial-gradient(ellipse at top, rgba(92, 225, 255, 0.05), transparent 60%),
    #07090c;
  color: #dfe6ee;
}
.case-scroll {
  position: absolute;
  inset: 0;
  overflow-y: auto;
  padding-bottom: 70px;
}
.q-block {
  position: relative;
  padding: 10px 18px 10px;
  border-bottom: 1px solid rgba(255, 210, 63, 0.25);
  background: rgba(7, 9, 12, 0.96);
  z-index: 2;
}
.q-label {
  font-family: var(--pawn-mono, monospace);
  font-size: 10.5px;
  letter-spacing: 0.14em;
  color: #ffd23f;
  display: flex;
  gap: 8px;
  align-items: center;
}
.state {
  font-size: 10px;
  letter-spacing: 0.06em;
  padding: 0 5px;
  border-radius: 2px;
  border: 1px solid rgba(220, 230, 240, 0.3);
  color: rgba(220, 230, 240, 0.75);
  text-transform: uppercase;
}
.st-open {
  border-color: rgba(61, 255, 176, 0.5);
  color: #3dffb0;
}
.st-stalled {
  border-color: rgba(255, 158, 61, 0.6);
  color: #ff9e3d;
}
.st-concluded {
  border-color: rgba(255, 210, 63, 0.6);
  color: #ffd23f;
}
.q-row {
  display: flex;
  align-items: center;
  gap: 6px;
}
.q-title {
  margin: 2px 0 0;
  font-size: 19px;
  line-height: 1.3;
  font-weight: 500;
}
.q-edit {
  opacity: 0.45;
}
.q-edit:hover {
  opacity: 1;
}
.q-form {
  display: flex;
  gap: 8px;
  margin-top: 4px;
}
.q-input {
  flex: 1;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 210, 63, 0.4);
  border-radius: 3px;
  color: #fff;
  padding: 6px 10px;
  font-size: 15px;
}
.q-none {
  margin-top: 4px;
  color: rgba(223, 230, 238, 0.6);
  font-size: 13px;
}
.leaning {
  margin-top: 2px;
  font-size: 13px;
}
.leaning b {
  color: #ffd23f;
  font-weight: 500;
}
.leaning.none {
  color: rgba(223, 230, 238, 0.5);
}
.leaning .by {
  margin-left: 6px;
  font-size: 11px;
  color: rgba(223, 230, 238, 0.5);
}
.conf {
  display: inline-flex;
  gap: 3px;
  margin-left: 6px;
}
.conf i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  border: 1px solid #ffd23f;
}
.conf i.on {
  background: #ffd23f;
}
.verdict {
  margin-top: 4px;
  font-size: 13px;
  color: rgba(223, 230, 238, 0.8);
}
.changed {
  margin-top: 4px;
  font-size: 12px;
  color: rgba(223, 230, 238, 0.75);
}
.banner {
  margin-top: 8px;
  display: flex;
  align-items: flex-start;
  gap: 8px;
  padding: 6px 10px;
  border-radius: 4px;
  font-size: 12.5px;
}
.banner.concluded {
  border: 1px solid rgba(255, 210, 63, 0.5);
  background: rgba(255, 210, 63, 0.08);
  color: #f3e3a8;
}
.banner.stalled {
  border: 1px solid rgba(255, 158, 61, 0.55);
  background: rgba(255, 158, 61, 0.08);
  color: #ffd2a6;
}
.candidates {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12.5px;
}
.cand {
  display: flex;
  align-items: baseline;
  gap: 8px;
}
.cand .cq {
  color: #f0f4f8;
}
.cand .cov {
  color: rgba(220, 230, 240, 0.5);
  font-size: 11px;
}
.cand button {
  background: none;
  border: 1px solid rgba(255, 210, 63, 0.5);
  color: #ffd23f;
  border-radius: 3px;
  font-size: 11px;
  padding: 1px 7px;
  cursor: pointer;
}
.themes {
  color: rgba(220, 230, 240, 0.55);
  font-size: 11.5px;
}
.theme + .theme::before {
  content: " · ";
}
.since {
  margin-top: 6px;
  display: flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  color: #ffd23f;
}
.since button,
.c-acts button,
.more {
  background: none;
  border: 1px solid rgba(220, 230, 240, 0.25);
  color: rgba(220, 230, 240, 0.8);
  border-radius: 3px;
  font-size: 11px;
  padding: 1px 7px;
  cursor: pointer;
}
.since button {
  margin-left: 6px;
}
.gaps {
  margin-top: 6px;
  display: flex;
  flex-wrap: wrap;
  gap: 4px 14px;
  font-size: 12px;
}
.g-label {
  font-family: var(--pawn-mono, monospace);
  color: #ff9e3d;
  letter-spacing: 0.1em;
  font-size: 10.5px;
}
.claims {
  display: flex;
  gap: 12px;
  padding: 14px 18px 4px;
  align-items: flex-start;
  overflow-x: auto;
}
.claim {
  flex: 0 0 min(360px, 86vw);
  border: 1px solid rgba(220, 230, 240, 0.1);
  border-radius: 4px;
  background: rgba(255, 255, 255, 0.015);
  transition: border-color 0.12s;
}
.claim.leading {
  border-color: rgba(255, 210, 63, 0.45);
}
.claim.lit {
  border-color: rgba(92, 225, 255, 0.6);
}
.claim.hunch {
  border-style: dashed;
}
.claim.add {
  flex-basis: 260px;
  border-style: dashed;
}
.c-head {
  padding: 8px 10px;
  border-bottom: 1px solid rgba(220, 230, 240, 0.08);
  cursor: pointer;
}
.claim.add .c-head {
  cursor: default;
  border-bottom: none;
}
.c-head.selected {
  background: rgba(255, 210, 63, 0.08);
}
.c-meta {
  display: flex;
  align-items: center;
  gap: 6px;
  font-family: var(--pawn-mono, monospace);
  font-size: 10.5px;
}
.c-kind {
  letter-spacing: 0.12em;
  color: #ff4d9a;
}
.tally.f {
  color: #3dffb0;
}
.tally.a {
  color: #ff6b84;
}
.c-title {
  margin-top: 3px;
  font-size: 14px;
  line-height: 1.35;
}
.c-acts {
  display: flex;
  gap: 6px;
  margin-top: 6px;
}
.c-acts .hot {
  border-color: rgba(255, 59, 92, 0.5);
  color: #ff6b84;
}
.new-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #ffd23f;
  box-shadow: 0 0 6px #ffd23f;
}
.sides {
  display: grid;
  grid-template-columns: 1fr 1fr;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  min-width: 0;
}
.s-against {
  border-left: 1px solid rgba(220, 230, 240, 0.08);
}
.s-head {
  font-family: var(--pawn-mono, monospace);
  font-size: 10.5px;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.s-for .s-head {
  color: #3dffb0;
}
.s-against .s-head {
  color: #ff6b84;
}
.s-empty {
  color: rgba(223, 230, 238, 0.25);
  font-size: 12px;
}
.more {
  align-self: flex-start;
}
.also {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 0 8px 8px;
}
.claim.add form {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 6px;
}
.claim.add textarea {
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(92, 225, 255, 0.3);
  border-radius: 3px;
  color: #fff;
  padding: 6px 8px;
  font: inherit;
  font-size: 13px;
  resize: vertical;
}
.shelves {
  padding: 6px 18px 10px;
}
.shelf h3 {
  margin: 14px 0 6px;
  font-size: 12px;
  font-family: var(--pawn-mono, monospace);
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: rgba(220, 230, 240, 0.75);
  font-weight: 500;
}
.shelf h3 small {
  margin-left: 8px;
  text-transform: none;
  letter-spacing: 0;
  font-family: inherit;
  color: rgba(220, 230, 240, 0.45);
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
  gap: 8px;
}
.empty {
  padding: 40px 0;
  text-align: center;
  color: rgba(223, 230, 238, 0.55);
}
</style>
