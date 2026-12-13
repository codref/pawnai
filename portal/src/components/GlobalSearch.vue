<script setup lang="ts">
// Search box in the header (centre). Results drop down below it; arrows move,
// Enter opens (Ctrl+Enter pins), Esc closes then clears. Ctrl/Cmd+K focuses it
// from anywhere. On a narrow screen it collapses to an icon.
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";
import { useQuasar } from "quasar";
import { useSearchStore } from "@/stores/search";
import SearchResults from "./SearchResults.vue";

const search = useSearchStore();
const $q = useQuasar();
const narrow = computed(() => $q.screen.lt.md);
const expanded = ref(false);
const showInput = computed(() => !narrow.value || expanded.value);

const box = ref<HTMLElement | null>(null);
const input = ref<{ focus: () => void; select?: () => void; blur?: () => void } | null>(null);
const list = ref<InstanceType<typeof SearchResults> | null>(null);

const panelOpen = computed(() => search.open && Boolean(search.query?.trim()));
const panelStyle = ref<Record<string, string>>({});

function place(): void {
  const r = box.value?.getBoundingClientRect();
  if (!r) return;
  const width = Math.min(Math.max(r.width, 520), window.innerWidth - 16);
  const left = Math.min(Math.max(8, r.left + r.width / 2 - width / 2), window.innerWidth - width - 8);
  panelStyle.value = { top: `${r.bottom + 6}px`, left: `${left}px`, width: `${width}px` };
}
watch(panelOpen, (open) => open && void nextTick(place));

async function focusInput(): Promise<void> {
  expanded.value = true;
  await nextTick();
  input.value?.focus();
  input.value?.select?.();
  if (search.query?.trim()) search.open = true;
}
watch(() => search.focusSeq, () => void focusInput());

function close(): void {
  search.open = false;
  if (narrow.value && !search.query?.trim()) expanded.value = false;
}

function onKeydown(ev: KeyboardEvent): void {
  if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
    ev.preventDefault();
    if (!search.open) search.open = true;
    list.value?.move(ev.key === "ArrowDown" ? 1 : -1);
  } else if (ev.key === "Enter") {
    if (list.value?.activate(ev.ctrlKey || ev.metaKey)) ev.preventDefault();
  } else if (ev.key === "Escape") {
    ev.preventDefault();
    if (search.open && search.query?.trim()) search.open = false;
    else {
      search.clear();
      input.value?.blur?.();
      expanded.value = false;
    }
  }
}

function onFocus(): void {
  if (search.query?.trim()) search.open = true;
}

function picked(): void {
  close();
  input.value?.blur?.();
}

// A click anywhere but the box, the panel or a menu opened from it closes the
// panel; the query stays for next time.
function onPointerDown(ev: PointerEvent): void {
  if (!search.open && !expanded.value) return;
  const el = ev.target instanceof Element ? ev.target : null;
  if (el?.closest(".global-search, .search-panel, .q-menu, .context-menu")) return;
  close();
}

function onGlobalKey(ev: KeyboardEvent): void {
  if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    void focusInput();
  }
}

onMounted(() => {
  window.addEventListener("keydown", onGlobalKey);
  window.addEventListener("resize", place);
  document.addEventListener("pointerdown", onPointerDown, true);
});
onBeforeUnmount(() => {
  window.removeEventListener("keydown", onGlobalKey);
  window.removeEventListener("resize", place);
  document.removeEventListener("pointerdown", onPointerDown, true);
});
</script>

<template>
  <q-btn
    v-if="!showInput"
    flat
    dense
    round
    icon="search"
    aria-label="Search"
    class="global-search"
    @click="focusInput"
  >
    <q-tooltip>Search everything · Ctrl K</q-tooltip>
  </q-btn>
  <div v-else ref="box" class="global-search" :class="{ expanded: narrow }">
    <q-input
      ref="input"
      v-model="search.query"
      dense
      dark
      standout
      rounded
      clearable
      placeholder="Search chats, vault, sessions…"
      debounce="0"
      class="search-input"
      @keydown="onKeydown"
      @focus="onFocus"
      @clear="search.clear()"
    >
      <template #prepend><q-icon name="search" size="18px" /></template>
      <template #append>
        <q-spinner v-if="search.searching" size="16px" />
        <span v-else-if="!search.query" class="kbd">Ctrl K</span>
      </template>
    </q-input>
  </div>

  <Teleport to="body">
    <div v-if="panelOpen" class="search-panel pawn-scroll" :style="panelStyle" role="listbox">
      <div class="search-hint text-caption text-muted">
        Chats, messages, files (incl. PDFs, docs, images), sessions, clips, annotations. Filter with
        <code>#tag</code>. ↑↓ to move, Enter to open, Ctrl+Enter or Ctrl-click to pin.
      </div>
      <SearchResults v-if="search.results" ref="list" :results="search.results" @picked="picked" />
      <div v-else class="text-caption text-muted q-pa-md text-center">Searching…</div>
    </div>
  </Teleport>
</template>

<style scoped>
.global-search {
  width: 100%;
  max-width: 560px;
}
.global-search.expanded {
  position: absolute;
  inset: 0;
  max-width: none;
  display: flex;
  align-items: center;
  padding: 0 8px;
  z-index: 2;
  background: var(--q-primary);
}
.search-input {
  width: 100%;
}
.search-input :deep(.q-field__control) {
  height: 34px;
  min-height: 34px;
}
.search-input :deep(.q-field__marginal) {
  height: 34px;
}
.kbd {
  font-size: 0.68rem;
  opacity: 0.75;
  border: 1px solid currentColor;
  border-radius: 4px;
  padding: 0 4px;
}
.search-panel {
  position: fixed;
  z-index: 5500; /* above drawers and the header, below menus (6000) and the row peek */
  max-height: 70vh;
  overflow-y: auto;
  background: var(--pawn-bg);
  color: var(--pawn-text, inherit);
  border: 1px solid var(--pawn-border);
  border-radius: 10px;
  box-shadow: 0 12px 36px rgba(0, 0, 0, 0.3);
}
.search-hint {
  padding: 8px 12px 4px;
}
</style>
