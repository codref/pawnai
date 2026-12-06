<script setup lang="ts">
// The hover card for sidebar rows (lib/peek.ts). Docks beside the sidebar at
// the hovered row's height, with a short lead line back to the row, so the
// list itself is never covered. Pointer-transparent: it only shows.
import { computed, nextTick, ref, watch } from "vue";
import { peek } from "@/lib/peek";
import { swatchVar } from "@/lib/palette";
import { useStylesStore } from "@/stores/styles";

const styles = useStylesStore();
const card = ref<HTMLElement | null>(null);
const height = ref(0);

const GAP = 12;
const MARGIN = 8;

watch(
  () => peek.seq,
  async () => {
    await nextTick();
    height.value = card.value?.offsetHeight ?? 0;
  },
);

const mid = computed(() => (peek.row ? (peek.row.top + peek.row.bottom) / 2 : 0));

const cardStyle = computed(() => {
  if (!peek.row) return {};
  const max = window.innerHeight - height.value - MARGIN;
  const top = Math.max(MARGIN, Math.min(peek.row.top - 6, max));
  return peek.side === "right"
    ? { top: `${top}px`, left: `${peek.edge + GAP}px` }
    : { top: `${top}px`, right: `${window.innerWidth - peek.edge + GAP}px` };
});

const leadStyle = computed(() => ({
  top: `${mid.value}px`,
  left: `${peek.side === "right" ? peek.edge : peek.edge - GAP}px`,
  width: `${GAP}px`,
}));

const tags = computed(() =>
  (peek.data?.tags ?? []).map((t) => ({ tag: t, color: swatchVar(styles.tagColor(t)?.key) })),
);
</script>

<template>
  <Teleport to="body">
    <template v-if="peek.data && peek.row">
      <div class="peek-lead" :class="peek.side" :style="leadStyle" aria-hidden="true" />
      <div :key="peek.seq" ref="card" class="row-peek" :class="peek.side" :style="cardStyle" role="tooltip">
        <div class="peek-head">
          <span class="peek-kind">{{ peek.data.kind }}</span>
          <span class="peek-rule" />
        </div>
        <div class="peek-title">
          <q-icon v-if="peek.data.icon" :name="peek.data.icon" size="16px" class="peek-icon" :style="peek.data.iconStyle ?? undefined" />
          <span>{{ peek.data.title }}</span>
        </div>
        <div v-if="peek.data.sub" class="peek-sub">{{ peek.data.sub }}</div>

        <div v-if="peek.data.quote" class="peek-quote">“{{ peek.data.quote }}”</div>

        <div v-if="tags.length" class="peek-tags">
          <span
            v-for="t in tags"
            :key="t.tag"
            class="tag-chip"
            :class="{ 'tag-chip-colored': t.color }"
            :style="{ '--tag-color': t.color ?? undefined }"
          >#{{ t.tag }}</span>
          <span v-if="peek.data.tagsAuto" class="peek-auto" title="Tagged by Pawn">auto</span>
        </div>

        <dl v-if="peek.data.facts?.length" class="peek-facts">
          <template v-for="f in peek.data.facts" :key="f.label">
            <dt><q-icon v-if="f.icon" :name="f.icon" size="12px" />{{ f.label }}</dt>
            <dd :class="{ hot: f.hot }" :title="f.title">{{ f.value }}</dd>
          </template>
        </dl>
      </div>
    </template>
  </Teleport>
</template>

<style>
/* Unscoped on purpose: the skin rules need `body.pawn-skin-cyberpunk …`
   selectors, and Vue collapses `x y` in scoped CSS to just `x`. */
.row-peek {
  position: fixed;
  z-index: 7000;
  width: 280px;
  max-width: calc(100vw - 24px);
  padding: 8px 12px 10px;
  border-radius: 8px;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-bg);
  color: inherit;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
  pointer-events: none;
  font-size: 0.78rem;
  line-height: 1.4;
  animation: peek-in 0.12s ease-out;
}
.row-peek.left {
  animation-name: peek-in-left;
}
.peek-lead {
  position: fixed;
  z-index: 6999;
  height: 1px;
  background: var(--pawn-border);
  pointer-events: none;
}
.peek-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 4px;
}
.peek-kind {
  font-family: var(--pawn-mono);
  font-size: 0.62rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--pawn-muted);
}
.peek-rule {
  flex: 1;
  height: 1px;
  background: var(--pawn-border);
}
.peek-title {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  font-weight: 600;
  font-size: 0.86rem;
  overflow-wrap: anywhere;
}
.peek-icon {
  margin-top: 1px;
  flex: none;
}
.peek-sub {
  margin-top: 2px;
  font-family: var(--pawn-mono);
  font-size: 0.68rem;
  color: var(--pawn-muted);
  overflow-wrap: anywhere;
}
.peek-quote {
  margin-top: 6px;
  padding-left: 8px;
  border-left: 2px solid var(--pawn-border);
  color: var(--pawn-muted);
  font-style: italic;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.peek-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 0;
  margin-top: 8px;
}
.peek-auto {
  font-family: var(--pawn-mono);
  font-size: 0.6rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--pawn-muted);
  align-self: center;
  margin-left: 2px;
  opacity: 0.8;
}
.peek-facts {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 2px 10px;
  margin: 8px 0 0;
  padding-top: 6px;
  border-top: 1px dashed var(--pawn-border);
}
.peek-facts dt {
  display: flex;
  align-items: center;
  gap: 4px;
  color: var(--pawn-muted);
  font-size: 0.7rem;
  white-space: nowrap;
}
.peek-facts dd {
  margin: 0;
  font-family: var(--pawn-mono);
  font-size: 0.72rem;
  text-align: right;
  overflow-wrap: anywhere;
}
.peek-facts dd.hot {
  color: var(--q-primary);
}

@keyframes peek-in {
  from {
    opacity: 0;
    transform: translateX(-4px);
  }
}
@keyframes peek-in-left {
  from {
    opacity: 0;
    transform: translateX(4px);
  }
}

/* Cyberpunk: notched corner, neon edge and lead, scanlines, a quick glitch in. */
body.pawn-skin-cyberpunk .row-peek {
  border-radius: 0;
  border-color: color-mix(in srgb, var(--pawn-neon) 55%, transparent);
  clip-path: polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 0 100%);
  background:
    repeating-linear-gradient(to bottom, transparent 0 2px, color-mix(in srgb, var(--pawn-neon) 4%, transparent) 2px 3px),
    linear-gradient(180deg, color-mix(in srgb, var(--pawn-neon) 7%, var(--pawn-bg)), var(--pawn-bg) 60%);
  box-shadow: inset 2px 0 0 var(--pawn-neon);
  animation: peek-glitch 0.16s steps(4, end);
}
body.pawn-skin-cyberpunk .row-peek.left {
  box-shadow: inset -2px 0 0 var(--pawn-neon);
}
/* The notch's diagonal, drawn back in neon. */
body.pawn-skin-cyberpunk .row-peek::after {
  content: "";
  position: absolute;
  top: 0;
  left: calc(100% - 12px);
  width: 17px;
  height: 1px;
  background: var(--pawn-neon);
  transform-origin: left center;
  transform: rotate(45deg);
}
body.pawn-skin-cyberpunk .peek-lead {
  background: var(--pawn-neon);
  box-shadow: 0 0 6px var(--pawn-neon);
}
body.pawn-skin-cyberpunk .peek-lead::before {
  content: "";
  position: absolute;
  top: -2px;
  width: 5px;
  height: 5px;
  background: var(--pawn-neon);
}
body.pawn-skin-cyberpunk .peek-lead.right::before {
  left: -2px;
}
body.pawn-skin-cyberpunk .peek-lead.left::before {
  right: -2px;
}
body.pawn-skin-cyberpunk .peek-kind {
  color: var(--pawn-neon);
}
body.pawn-skin-cyberpunk .peek-kind::before {
  content: "// ";
  color: var(--pawn-hot);
}
body.pawn-skin-cyberpunk .peek-rule {
  background: linear-gradient(90deg, color-mix(in srgb, var(--pawn-neon) 55%, transparent), transparent);
}
body.pawn-skin-cyberpunk .peek-quote {
  border-left-color: var(--pawn-hot);
}
body.pawn-skin-cyberpunk .peek-facts {
  border-top-color: color-mix(in srgb, var(--pawn-neon) 30%, transparent);
}
body.pawn-skin-cyberpunk .peek-facts dd.hot {
  color: var(--pawn-hot);
}
body.pawn-skin-cyberpunk.body--dark .peek-facts dd.hot {
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-hot) 60%, transparent);
}
body.pawn-skin-cyberpunk.body--dark .peek-title {
  text-shadow: 0 0 10px color-mix(in srgb, var(--pawn-neon) 25%, transparent);
}

@keyframes peek-glitch {
  0% {
    opacity: 0;
    transform: translateX(-6px) skewX(-6deg);
    filter: hue-rotate(60deg);
  }
  50% {
    opacity: 1;
    transform: translateX(2px);
  }
  75% {
    transform: translateX(-1px);
    filter: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  .row-peek,
  body.pawn-skin-cyberpunk .row-peek {
    animation: none;
  }
}
</style>
