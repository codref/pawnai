<script setup lang="ts">
// One feed entry as a card: linked title, host, typed fields as chips, a
// sparkline per tracked number, NEW / Δ / ALERT / GONE badges. Used in the
// cards view of a feed, in alert cards in chat, and in board dossiers.
import { computed } from "vue";
import type { PulseDisplay, PulseEntry } from "@/api";
import { formatNumber, hostOf, isUrl } from "@/lib/blocks";
import { entryLink, entryTitle, feedRows } from "@/lib/pulseDisplay";
import { relativeTime } from "@/lib/time";
import Sparkline from "./Sparkline.vue";

const props = withDefaults(defineProps<{ entry: PulseEntry; display?: PulseDisplay | null; compact?: boolean }>(), {
  display: null,
  compact: false,
});
const emit = defineEmits<{ (e: "open", url: string): void; (e: "visit", url: string): void }>();
defineSlots<{ actions?: () => unknown }>();

const title = computed(() => entryTitle(props.entry.data, props.display));
const link = computed(() => entryLink(props.entry.data, props.display));
const history = computed(() => feedRows([props.entry])[0].__history);
const image = computed(() => {
  const f = props.display?.image;
  return f && isUrl(props.entry.data[f]) ? (props.entry.data[f] as string) : null;
});
const fields = computed(() =>
  (props.display?.columns ?? [])
    .filter((c) => !c.hidden && c.field !== props.display?.title && c.type !== "image")
    .filter((c) => props.entry.data[c.field] !== undefined && props.entry.data[c.field] !== "")
    .slice(0, props.compact ? 3 : 8),
);

function onClick(ev: MouseEvent, url: string): void {
  if (ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) {
    emit("visit", url);
    return;
  }
  ev.preventDefault();
  emit("open", url);
}
</script>

<template>
  <div class="pawn-entry" :class="{ unread: !entry.read, gone: !!entry.gone_at, compact }">
    <img v-if="image && !compact" :src="image" alt="" loading="lazy" class="thumb" />
    <div class="body col">
      <div class="row items-baseline no-wrap q-gutter-x-xs">
        <span v-if="entry.alerted_at" class="badge hot">alert</span>
        <span v-else-if="entry.fresh" class="badge neon">new</span>
        <span v-else-if="entry.updated" class="badge">Δ</span>
        <span v-if="entry.gone_at" class="badge muted">gone</span>
        <q-icon v-if="entry.saved" name="bookmark" size="14px" class="text-warning" />
        <a
          v-if="link"
          class="ext-link title"
          :href="link"
          target="_blank"
          rel="noopener noreferrer"
          :title="link"
          @click="onClick($event, link)"
          @auxclick="emit('visit', link)"
          >{{ title }}</a
        >
        <span v-else class="title">{{ title }}</span>
      </div>
      <div class="meta row items-center q-gutter-x-sm">
        <span v-if="link" class="host">{{ hostOf(link) }}</span>
        <span v-for="c in fields" :key="c.field" class="field">
          <span class="k">{{ c.label || c.field }}</span>
          <template v-if="c.type === 'number'">
            <span class="v num">{{ formatNumber(entry.data[c.field]) }}</span>
            <Sparkline v-if="history[c.field]?.length > 1" :values="history[c.field]" :label="c.field" :width="40" :height="12" />
          </template>
          <a
            v-else-if="c.type === 'link' && isUrl(entry.data[c.field])"
            class="ext-link v"
            :href="entry.data[c.field] as string"
            target="_blank"
            rel="noopener noreferrer"
            @click="onClick($event, entry.data[c.field] as string)"
            >{{ hostOf(entry.data[c.field]) }}</a
          >
          <span v-else-if="c.type === 'date'" class="v">{{ relativeTime(String(entry.data[c.field])) }}</span>
          <span v-else class="v">{{ String(entry.data[c.field]).slice(0, 80) }}</span>
        </span>
        <span v-if="!compact" class="seen">seen {{ relativeTime(entry.first_seen_at) }}</span>
      </div>
    </div>
    <div v-if="$slots.actions" class="actions"><slot name="actions" /></div>
  </div>
</template>

<style scoped>
.pawn-entry {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  padding: 6px 8px;
  border-left: 2px solid transparent;
  border-bottom: 1px solid color-mix(in srgb, var(--pawn-border) 60%, transparent);
}
.pawn-entry.unread {
  border-left-color: var(--pawn-neon, var(--q-primary));
  background: color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 3%, transparent);
}
.pawn-entry.gone {
  opacity: 0.55;
}
.pawn-entry.compact {
  padding: 3px 6px;
}
.body {
  min-width: 0;
}
.title {
  color: inherit;
  text-decoration: none;
  font-weight: 500;
  overflow: hidden;
  text-overflow: ellipsis;
}
a.title:hover {
  color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 6px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 45%, transparent);
}
.pawn-entry:not(.unread) a.title {
  color: var(--pawn-muted);
}
.meta {
  font-size: 11px;
  color: var(--pawn-muted);
  margin-top: 1px;
}
.host,
.num {
  font-family: var(--pawn-mono, monospace);
}
.field .k {
  margin-right: 3px;
  opacity: 0.7;
}
.field .v {
  color: var(--pawn-ink, inherit);
}
.field a.v {
  color: var(--pawn-neon, var(--q-primary));
  text-decoration: none;
}
.badge {
  font-size: 9px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  padding: 0 4px;
  border: 1px solid var(--pawn-border);
  color: var(--pawn-muted);
  white-space: nowrap;
}
.badge.neon {
  color: var(--pawn-neon, var(--q-primary));
  border-color: var(--pawn-neon, var(--q-primary));
  text-shadow: 0 0 4px color-mix(in srgb, var(--pawn-neon, var(--q-primary)) 60%, transparent);
}
.badge.hot {
  color: var(--pawn-hot, var(--q-accent));
  border-color: var(--pawn-hot, var(--q-accent));
}
.badge.muted {
  opacity: 0.7;
}
.thumb {
  width: 72px;
  height: 48px;
  object-fit: cover;
  border: 1px solid var(--pawn-border);
}
.actions {
  margin-left: auto;
  white-space: nowrap;
}
</style>
