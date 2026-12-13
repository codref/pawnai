<script setup lang="ts">
// The vault in overlay mode: an edge handle that slides the vault over the
// page. A click outside or Esc slides it back; the pin in its header docks it.
// Lives inside the page area, so `left: 0` is right after the left drawer.
import { computed, onBeforeUnmount, onMounted } from "vue";
import { useFilesStore } from "@/stores/files";
import { ICONS } from "@/lib/icons";
import { vaultPeek, vaultWidth } from "@/lib/sidebarLayout";
import FilesSidebar from "./FilesSidebar.vue";
import ResizeHandle from "./ResizeHandle.vue";

const props = defineProps<{ edge: "left" | "right" }>();

const files = useFilesStore();
const unseen = computed(() => files.unseen.length);

// Portalled things opened from inside the flyout (menus, dialogs, the row
// peek, notifications) don't count as "outside".
const INSIDE = ".vault-flyout, .vault-handle, .q-menu, .q-dialog, .q-notification, .row-peek, .q-tooltip";

function onPointerDown(ev: PointerEvent): void {
  if (!vaultPeek.value) return;
  const el = ev.target instanceof Element ? ev.target : null;
  if (el?.closest(INSIDE)) return;
  vaultPeek.value = false;
}

function onKey(ev: KeyboardEvent): void {
  if (ev.key !== "Escape" || !vaultPeek.value || ev.defaultPrevented) return;
  // Esc belongs to an open menu or dialog first.
  if (document.querySelector(".q-menu, .q-dialog")) return;
  vaultPeek.value = false;
}

onMounted(() => {
  document.addEventListener("pointerdown", onPointerDown, true);
  document.addEventListener("keydown", onKey);
});
onBeforeUnmount(() => {
  document.removeEventListener("pointerdown", onPointerDown, true);
  document.removeEventListener("keydown", onKey);
});

// The resize strip sits on the flyout's inner edge.
const resizeSide = computed(() => (props.edge === "right" ? "right" : "left"));
</script>

<template>
  <button
    v-show="!vaultPeek"
    type="button"
    class="vault-handle"
    :class="`edge-${edge}`"
    aria-label="Show the vault"
    @click="vaultPeek = true"
  >
    <q-icon :name="ICONS.folder" size="18px" />
    <span v-if="unseen" class="unseen-dot" />
    <span class="vault-handle-label">Vault</span>
    <q-tooltip :anchor="edge === 'right' ? 'center left' : 'center right'" :self="edge === 'right' ? 'center right' : 'center left'">
      Vault · g f
    </q-tooltip>
  </button>
  <!-- Clips the slid-out panel: off-page it would otherwise widen the page and add scrollbars. -->
  <div class="vault-clip">
    <div
      class="vault-flyout"
      :class="[`edge-${edge}`, { open: vaultPeek }]"
      :style="{ width: `${vaultWidth}px` }"
      :aria-hidden="!vaultPeek"
      :inert="!vaultPeek"
    >
      <FilesSidebar />
      <ResizeHandle v-model:width="vaultWidth" :side="resizeSide" />
    </div>
  </div>
</template>

<style scoped>
.vault-handle {
  position: absolute;
  top: 38%;
  z-index: 55;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 6px;
  width: 22px;
  padding: 10px 0;
  border: 1px solid var(--pawn-border);
  background: var(--pawn-bg);
  color: var(--pawn-muted);
  cursor: pointer;
  opacity: 0.75;
  transition:
    opacity 0.15s,
    width 0.15s,
    color 0.15s;
}
.vault-handle:hover,
.vault-handle:focus-visible {
  opacity: 1;
  width: 26px;
  color: var(--q-primary);
}
.vault-handle.edge-right {
  right: 0;
  border-right: none;
  border-radius: 8px 0 0 8px;
}
.vault-handle.edge-left {
  left: 0;
  border-left: none;
  border-radius: 0 8px 8px 0;
}
.vault-handle-label {
  writing-mode: vertical-rl;
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.vault-handle.edge-left .vault-handle-label {
  transform: rotate(180deg);
}
.vault-clip {
  position: absolute;
  inset: 0;
  overflow: hidden;
  pointer-events: none;
  z-index: 70;
}
.vault-flyout {
  pointer-events: auto;
  position: absolute;
  top: 0;
  bottom: 0;
  z-index: 70; /* above floating windows (60), below menus and the row peek */
  max-width: calc(100% - 24px);
  background: var(--pawn-bg);
  border: 1px solid var(--pawn-border);
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
  visibility: hidden;
  transition:
    transform 0.18s ease,
    visibility 0s linear 0.18s;
}
.vault-flyout.open {
  visibility: visible;
  transform: none;
  transition:
    transform 0.18s ease,
    visibility 0s;
}
.vault-flyout.edge-right {
  right: 0;
  border-right: none;
  transform: translateX(100%);
}
.vault-flyout.edge-left {
  left: 0;
  border-left: none;
  transform: translateX(-100%);
}
.vault-flyout.open.edge-left,
.vault-flyout.open.edge-right {
  transform: none;
}
</style>
