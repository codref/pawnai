<script setup lang="ts">
// One fact in the Case view: why it is here, where it comes from and when,
// who said it, and how well it is corroborated (pips, one per source, so a
// fact with one source looks weaker than one with four). Cross-claim chips
// name the other claims the same fact bears on.
import { computed } from "vue";
import type { BrainNode } from "@/api";
import type { CaseLink, Side } from "@/lib/brainmap/case";
import { kindMeta } from "@/lib/brainmap/boards";
import { relativeTime } from "@/lib/time";
import { openBrainmap } from "@/router";

const props = defineProps<{
  node: BrainNode;
  side?: Side | null;
  why?: string | null;
  weight?: number;
  cross?: CaseLink[];
  claimTitles?: Map<string, string>;
  selected?: boolean;
  lit?: boolean;
}>();
const emit = defineEmits<{ open: [ev: MouseEvent]; hover: [on: boolean] }>();

const STAMP: Record<Side, string> = { for: "FOR", against: "AGAINST", resolves: "RESOLVES", context: "MENTIONS" };

const SOURCE: Record<string, { icon: string; label: string }> = {
  session: { icon: "graphic_eq", label: "meeting" },
  chat: { icon: "forum", label: "chat" },
  capture: { icon: "content_paste", label: "capture" },
  note: { icon: "description", label: "note" },
  web: { icon: "public", label: "web" },
  library: { icon: "local_library", label: "library" },
};

const source = computed(() => {
  const n = props.node;
  if (n.kind === "wire") return { icon: "rss_feed", label: String(n.meta.pulse_name ?? "wire") };
  if (n.kind === "note") return { icon: "sticky_note_2", label: "your note" };
  if (n.kind === "web" || n.kind === "article")
    return { icon: n.kind === "web" ? "public" : "local_library", label: String(n.meta.host ?? n.kind) };
  const kind = String(n.meta.source_kind ?? (n.meta.source_ref ? "session" : ""));
  if (kind && SOURCE[kind]) return SOURCE[kind];
  return n.kind === "item" ? { icon: "push_pin", label: "item" } : null;
});

const when = computed(() => {
  const at = (props.node.meta.at ?? props.node.meta.first_seen_at) as string | null | undefined;
  return at ? relativeTime(at) : "";
});

const pips = computed(() => Math.min(props.weight ?? 1, 6));
const pin = computed(() => kindMeta(props.node.kind).pin);
const speaker = computed(() => (props.node.meta.speaker || props.node.meta.owner || "") as string);
const url = computed(() => (["web", "article"].includes(props.node.kind) ? (props.node.meta.url as string | undefined) : undefined));
const alsoOn = computed(() => (props.node.meta.also_on ?? []) as { name: string; title: string }[]);
</script>

<template>
  <div
    class="case-card"
    :class="[side ? `side-${side}` : '', { selected, lit, proposed: node.proposed, fresh: node.meta.new }]"
    :style="{ '--pin': pin }"
    role="button"
    tabindex="0"
    @click="(e) => emit('open', e)"
    @keydown.enter="(e) => emit('open', e as unknown as MouseEvent)"
    @mouseenter="emit('hover', true)"
    @mouseleave="emit('hover', false)"
  >
    <div class="top">
      <span v-if="side" class="stamp">{{ STAMP[side] }}</span>
      <span v-else class="stamp kind">{{ kindMeta(node.kind).label.toUpperCase() }}</span>
      <span v-if="node.meta.new" class="new-dot" title="New since you last looked" />
      <q-space />
      <span class="pips" :title="`${weight ?? 1} source(s) say this`">
        <i v-for="i in pips" :key="i" />
        <b v-if="(weight ?? 1) > 6">+</b>
      </span>
    </div>
    <div class="title">{{ node.title }}</div>
    <div v-if="node.quote && url" class="quote">“{{ String(node.quote).slice(0, 180) }}”</div>
    <div v-if="why" class="why">↳ {{ why }}</div>
    <div class="foot">
      <span v-if="source" class="src"><q-icon :name="source.icon" size="12px" />{{ source.label }}</span>
      <span v-if="when">{{ when }}</span>
      <span v-if="speaker" class="who">· {{ speaker }}</span>
      <a v-if="url" class="open" :href="url" target="_blank" rel="noopener noreferrer" @click.stop>
        <q-icon name="open_in_new" size="12px" />
        <q-tooltip>{{ url }}</q-tooltip>
      </a>
    </div>
    <div v-if="alsoOn.length" class="also">
      <button v-for="b in alsoOn" :key="b.name" type="button" @click.stop="openBrainmap(b.name, node.id)">
        <q-icon name="dashboard" size="11px" />also on “{{ b.title.slice(0, 32) }}”
      </button>
    </div>
    <div v-if="cross?.length" class="cross">
      <span v-for="c in cross" :key="c.claim" :class="`x-${c.side}`">
        also {{ STAMP[c.side] }} “{{ (claimTitles?.get(c.claim) ?? c.claim).slice(0, 40) }}”
      </span>
    </div>
  </div>
</template>

<style scoped>
.quote {
  margin-top: 2px;
  font-style: italic;
  color: rgba(223, 230, 238, 0.7);
  font-size: 11.5px;
}
.open {
  color: #7ab8ff;
  margin-left: auto;
}
.also {
  margin-top: 4px;
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.also button {
  display: inline-flex;
  align-items: center;
  gap: 3px;
  font-size: 10.5px;
  color: #c9a3ff;
  background: rgba(201, 163, 255, 0.08);
  border: 1px solid rgba(201, 163, 255, 0.35);
  border-radius: 3px;
  padding: 0 5px;
  cursor: pointer;
}
.case-card {
  position: relative;
  padding: 7px 9px 6px 11px;
  background: rgba(14, 18, 24, 0.92);
  border: 1px solid rgba(220, 230, 240, 0.12);
  border-left: 3px solid var(--pin);
  border-radius: 3px;
  color: #dfe6ee;
  cursor: pointer;
  font-size: 12.5px;
  line-height: 1.35;
  transition:
    border-color 0.12s,
    box-shadow 0.12s;
}
.case-card:hover,
.case-card.lit {
  border-color: rgba(92, 225, 255, 0.55);
  box-shadow: 0 0 14px rgba(92, 225, 255, 0.18);
}
.case-card.selected {
  border-color: #ffd23f;
  box-shadow: 0 0 0 1px #ffd23f;
}
.case-card.proposed {
  border-style: dashed;
  opacity: 0.85;
}
.side-for {
  border-left-color: #3dffb0;
}
.side-against {
  border-left-color: #ff3b5c;
}
.side-resolves {
  border-left-color: #ffd23f;
}
.top {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 3px;
}
.stamp {
  font-family: var(--pawn-mono, monospace);
  font-size: 9.5px;
  letter-spacing: 0.08em;
  padding: 0 4px;
  border: 1px solid currentColor;
  border-radius: 2px;
  opacity: 0.85;
}
.side-for .stamp {
  color: #3dffb0;
}
.side-against .stamp {
  color: #ff6b84;
}
.side-resolves .stamp {
  color: #ffd23f;
}
.stamp.kind {
  color: var(--pin);
}
.new-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #ffd23f;
  box-shadow: 0 0 6px #ffd23f;
}
.pips {
  display: inline-flex;
  gap: 2px;
  align-items: center;
}
.pips i {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: #5ce1ff;
}
.pips b {
  font-size: 10px;
  color: #5ce1ff;
}
.title {
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.why {
  margin-top: 3px;
  font-size: 11.5px;
  color: rgba(223, 230, 238, 0.62);
  font-style: italic;
}
.foot {
  display: flex;
  gap: 5px;
  margin-top: 4px;
  font-size: 10.5px;
  color: rgba(223, 230, 238, 0.5);
  flex-wrap: wrap;
}
.src {
  display: inline-flex;
  gap: 2px;
  align-items: center;
}
.cross {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  margin-top: 5px;
}
.cross span {
  font-size: 10.5px;
  padding: 0 5px;
  border-radius: 8px;
  border: 1px dashed rgba(220, 230, 240, 0.35);
  color: rgba(223, 230, 238, 0.75);
}
.cross .x-for {
  border-color: rgba(61, 255, 176, 0.55);
}
.cross .x-against {
  border-color: rgba(255, 59, 92, 0.6);
}
</style>
