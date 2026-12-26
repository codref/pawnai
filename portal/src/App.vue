<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { useQuasar } from "quasar";
import { api, DEMO_ENABLED, MOCK_ENABLED } from "@/api";
import { useAuthStore } from "@/stores/auth";
import { useChatsStore } from "@/stores/chats";
import { useStylesStore } from "@/stores/styles";
import { useFilesStore } from "@/stores/files";
import { useInboxStore } from "@/stores/inbox";
import { useLibraryStore } from "@/stores/library";
import { useJobsStore } from "@/stores/jobs";
import { useSessionsStore } from "@/stores/sessions";
import {
  openAssistants,
  openBrowser,
  openBrainmap,
  openDay,
  openDrops,
  openWebNotes,
  openTrail,
  openShares,
  openInbox,
  openLibrary,
  openPulses,
  openSessions,
  openSettings,
  openSpeakers,
} from "@/router";
import { useTabsStore } from "@/stores/tabs";
import {
  effectiveMode,
  hideVault,
  leftOpen,
  leftTab,
  leftWidth,
  pinVault,
  toggleVault,
  vaultMode,
  vaultPeek,
  vaultPlace,
  vaultWidth,
  type LeftTab,
} from "@/lib/sidebarLayout";
import type { SegmentOption } from "@/lib/segment";
import SegmentedControl from "@/components/SegmentedControl.vue";
import VaultFlyout from "@/components/VaultFlyout.vue";
import GlobalSearch from "@/components/GlobalSearch.vue";
import { applyAppearance, cycleMode, mode, skin, skinLabel } from "@/lib/theme";
import { pageStyle } from "@/lib/layout";
import { ICONS } from "@/lib/icons";
import { quickDropOpen } from "@/lib/quickDrop";
import { docsMenuOpen, newNote } from "@/lib/newNote";
import DocsMenu from "@/components/DocsMenu.vue";
import NoteKeyDialog from "@/components/NoteKeyDialog.vue";
import { useDraftsStore } from "@/stores/drafts";
import ChatSidebar from "@/components/ChatSidebar.vue";
import ContextMenu from "@/components/ContextMenu.vue";
import FilesSidebar from "@/components/FilesSidebar.vue";
import ResizeHandle from "@/components/ResizeHandle.vue";
import TokenDialog from "@/components/TokenDialog.vue";
import QuickDropDialog from "@/components/QuickDropDialog.vue";
import ShareDialog from "@/components/ShareDialog.vue";
import { useSharesStore } from "@/stores/shares";
import LinkPreviewDialog from "@/components/LinkPreviewDialog.vue";
import BoardPicker from "@/components/BoardPicker.vue";
import AppearanceDialog from "@/components/style/AppearanceDialog.vue";
import Workspace from "@/components/Workspace.vue";
import RowPeek from "@/components/RowPeek.vue";
import PlayerDeck from "@/components/deck/PlayerDeck.vue";
import { useDeckStore } from "@/stores/deck";
import { useQualityStore } from "@/stores/quality";

const auth = useAuthStore();
const chats = useChatsStore();
const styles = useStylesStore();
const files = useFilesStore();
const tabs = useTabsStore();
const inbox = useInboxStore();
const library = useLibraryStore();
let libraryTimer: ReturnType<typeof setInterval> | undefined;
const sessions = useSessionsStore();
const jobs = useJobsStore();
const deck = useDeckStore();
const drafts = useDraftsStore();

const ready = ref(false);

// ── sidebars: chats on the left, the vault where the user put it ─────────
const $q = useQuasar();
const narrow = computed(() => $q.screen.lt.md);
const vaultShown = computed(() => effectiveMode(vaultMode.value, narrow.value));
const rightDocked = computed(() => vaultPlace.value === "right" && vaultShown.value === "docked");
const columnDocked = computed(() => vaultPlace.value === "left-column" && vaultShown.value === "docked");
const vaultTab = computed(() => vaultPlace.value === "left-tab");
const flyoutEdge = computed<"left" | "right" | null>(() =>
  vaultPlace.value === "left-tab" || vaultShown.value !== "overlay"
    ? null
    : vaultPlace.value === "right"
      ? "right"
      : "left",
);

const leftDrawerOpen = computed({
  get: () => leftOpen.value || columnDocked.value,
  set: (v: boolean) => {
    leftOpen.value = v;
    if (!v && columnDocked.value) hideVault();
  },
});
const leftDrawerWidth = computed(() => {
  const w = (leftOpen.value ? leftWidth.value : 0) + (columnDocked.value ? vaultWidth.value : 0);
  return w || leftWidth.value;
});
const rightDrawerOpen = computed({
  get: () => rightDocked.value,
  set: (v: boolean) => (v ? pinVault() : hideVault()),
});
const leftTabs = computed<SegmentOption<LeftTab>[]>(() => [
  { value: "chats", label: "Chats", icon: ICONS.chat },
  { value: "vault", label: "Vault", icon: ICONS.folder, count: files.unseen.length },
]);
const vaultButtonIcon = computed(() => (vaultPlace.value === "right" ? ICONS.rightPanel : ICONS.folder));
const vaultButtonOn = computed(() =>
  vaultTab.value ? leftOpen.value && leftTab.value === "vault" : vaultShown.value === "docked" || vaultPeek.value,
);

applyAppearance();

async function start(): Promise<void> {
  if (ready.value) return;
  ready.value = true;
  await Promise.all([chats.refreshAll(), styles.refresh(), chats.loadModels(), files.load(""), tabs.hydrate()]);
  drafts.start();
  void files.startEvents();
  void useSharesStore().refresh().catch(() => undefined);
  deck.connect();
  inbox.watch();
  void inbox.refreshCounts();
  void library.refreshCounts();
  libraryTimer = setInterval(() => void library.refreshCounts(), 60_000);
  useQualityStore().watch();
  sessions.watch();
  void sessions.refreshCount();
}

let chord = false;
let chordTimer: ReturnType<typeof setTimeout> | undefined;

function typingTarget(target: EventTarget | null): boolean {
  const el = target instanceof HTMLElement ? target : null;
  return Boolean(el?.closest("input, textarea, select, [contenteditable='true'], .cm-content"));
}

/** Show the vault sidebar with the scratchpad as the target folder. */
function openScratchpad(): void {
  if (!vaultButtonOn.value) toggleVault(narrow.value);
  void files.load(files.scratchDir);
}

function onGlobalKey(ev: KeyboardEvent): void {
  // Works while typing too. `code`: Alt changes `key` on some layouts.
  if (ev.ctrlKey && ev.altKey && !ev.shiftKey && !ev.metaKey && ev.code === "KeyN" && ready.value) {
    ev.preventDefault();
    void newNote();
    return;
  }
  if (ev.metaKey || ev.ctrlKey || ev.altKey || typingTarget(ev.target)) {
    chord = false;
    return;
  }
  const key = ev.key.toLowerCase();
  if (!chord) {
    if (key === "q" && ready.value) {
      ev.preventDefault();
      quickDropOpen.value = true;
      return;
    }
    if (key === "g") {
      chord = true;
      clearTimeout(chordTimer);
      chordTimer = setTimeout(() => {
        chord = false;
      }, 800);
    }
    return;
  }
  chord = false;
  clearTimeout(chordTimer);
  if (!ready.value) return;
  const go: Record<string, () => void> = {
    d: () => openDay(),
    s: () => openSessions(),
    i: () => openInbox(),
    p: () => openSpeakers(),
    u: () => openPulses(),
    a: () => openAssistants(),
    b: () => openBrowser(),
    q: () => openDrops(),
    l: () => openLibrary(),
    n: () => openWebNotes(),
    h: () => openTrail(),
    x: () => openShares(),
    w: () => openBrainmap("wall"),
    m: () => (deck.prefs.mode = deck.prefs.mode === "console" ? "chip" : "console"),
    f: () => toggleVault(narrow.value),
    e: () => void newNote(),
    r: () => (docsMenuOpen.value = true),
  };
  if (!go[key]) return;
  ev.preventDefault();
  go[key]();
}

onMounted(() => {
  window.addEventListener("keydown", onGlobalKey);
  if (MOCK_ENABLED || !auth.needsToken) void start();
});
onBeforeUnmount(() => {
  clearInterval(libraryTimer);
  window.removeEventListener("keydown", onGlobalKey);
  clearTimeout(chordTimer);
  files.stopEvents();
  jobs.stop();
  deck.disconnect();
});

async function onToken(token: string): Promise<string | null> {
  auth.setToken(token);
  try {
    await api().checkToken();
  } catch (e) {
    auth.rejected();
    return e instanceof Error ? e.message : String(e);
  }
  ready.value = false;
  await start();
  return null;
}

function signOut(): void {
  files.stopEvents();
  jobs.stop();
  deck.disconnect();
  ready.value = false;
  auth.signOut();
}
</script>

<template>
  <q-layout view="hHh LpR fFf">
    <q-header bordered class="bg-primary text-white">
      <q-toolbar dense>
        <q-btn flat dense round :icon="ICONS.leftPanel" aria-label="Chats" @click="leftOpen = !leftOpen">
          <q-tooltip>{{ leftOpen ? "Hide" : "Show" }} chats</q-tooltip>
        </q-btn>
        <div class="text-subtitle1 brand q-ml-sm">
          <span class="brand-mark" aria-hidden="true">♟</span>Pawn
          <q-badge v-if="DEMO_ENABLED" color="orange" class="q-ml-sm" label="demo">
            <q-tooltip>Demo data, resets on reload</q-tooltip>
          </q-badge>
          <q-badge v-else-if="MOCK_ENABLED" color="orange" class="q-ml-sm" label="mock" />
        </div>
        <div class="col row justify-center no-wrap header-search-slot">
          <GlobalSearch v-if="ready" />
        </div>
        <DocsMenu :disable="!ready" @scratchpad="openScratchpad" />
        <q-btn flat dense round :icon="ICONS.today" aria-label="Day" :disable="!ready" @click="openDay()">
          <q-tooltip>Day · g d</q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="ICONS.drops" aria-label="Drops" :disable="!ready" @click="openDrops()">
          <q-tooltip>Drops · q to drop a thought · g q</q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="ICONS.sessions" aria-label="Sessions" :disable="!ready" @click="openSessions()">
          <q-badge
            v-if="sessions.needsSpeakers"
            floating
            color="orange"
            rounded
            :label="sessions.needsSpeakers > 99 ? '99+' : sessions.needsSpeakers"
          />
          <q-tooltip>Sessions · {{ sessions.needsSpeakers }} need speakers · g s</q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="ICONS.inbox" aria-label="Inbox" :disable="!ready" @click="openInbox()">
          <q-badge v-if="inbox.total" floating color="orange" rounded :label="inbox.total > 99 ? '99+' : inbox.total" />
          <q-tooltip>
            Inbox · {{ inbox.counts.items }} items · {{ inbox.counts.ideas }} ideas · {{ inbox.counts.captures }} captures · g i
          </q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="ICONS.library" aria-label="Library" :disable="!ready" @click="openLibrary()">
          <q-badge v-if="library.badge" floating color="pink" rounded :label="library.badge > 99 ? '99+' : library.badge" />
          <q-tooltip>
            Library · {{ library.counts?.shelves.intake ?? 0 }} intake · {{ library.counts?.unread ?? 0 }} unread
            <template v-if="library.counts?.shelves.dead"> · {{ library.counts.shelves.dead }} dead</template> · g l
          </q-tooltip>
        </q-btn>
        <q-btn flat dense round :icon="ICONS.more" aria-label="More" :disable="!ready">
          <q-tooltip>More</q-tooltip>
          <q-menu anchor="bottom right" self="top right">
            <q-list dense style="min-width: 200px">
              <q-item v-close-popup clickable @click="openLibrary()">
                <q-item-section avatar><q-icon :name="ICONS.library" /></q-item-section>
                <q-item-section>Library</q-item-section>
                <q-item-section side class="text-caption text-muted">g l</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openWebNotes()">
                <q-item-section avatar><q-icon name="sticky_note_2" /></q-item-section>
                <q-item-section>Web notes</q-item-section>
                <q-item-section side class="text-caption text-muted">g n</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openTrail()">
                <q-item-section avatar><q-icon name="route" /></q-item-section>
                <q-item-section>Trail (history)</q-item-section>
                <q-item-section side class="text-caption text-muted">g h</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openShares()">
                <q-item-section avatar><q-icon name="vpn_key" /></q-item-section>
                <q-item-section>Dead drops (shares)</q-item-section>
                <q-item-section side class="text-caption text-muted">g x</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openSpeakers()">
                <q-item-section avatar><q-icon :name="ICONS.speakers" /></q-item-section>
                <q-item-section>Speakers</q-item-section>
                <q-item-section side class="text-caption text-muted">g p</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openBrainmap('wall')">
                <q-item-section avatar><q-icon name="view_quilt" /></q-item-section>
                <q-item-section>Case wall</q-item-section>
                <q-item-section side class="text-caption text-muted">g w</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openPulses()">
                <q-item-section avatar><q-icon :name="ICONS.pulses" /></q-item-section>
                <q-item-section>Pulses</q-item-section>
                <q-item-section side class="text-caption text-muted">g u</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openAssistants()">
                <q-item-section avatar><q-icon :name="ICONS.assistants" /></q-item-section>
                <q-item-section>Assistants</q-item-section>
                <q-item-section side class="text-caption text-muted">g a</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openBrowser()">
                <q-item-section avatar><q-icon :name="ICONS.browser" /></q-item-section>
                <q-item-section>Browser</q-item-section>
                <q-item-section side class="text-caption text-muted">g b</q-item-section>
              </q-item>
              <q-item v-close-popup clickable @click="openSettings()">
                <q-item-section avatar><q-icon :name="ICONS.settings" /></q-item-section>
                <q-item-section>Settings</q-item-section>
              </q-item>
            </q-list>
          </q-menu>
        </q-btn>
        <q-btn
          flat
          dense
          round
          :icon="mode === 'auto' ? ICONS.modeAuto : mode === 'dark' ? ICONS.modeDark : ICONS.modeLight"
          :aria-label="`Theme: ${skinLabel(skin)}, ${mode}`"
          @click="cycleMode"
        >
          <q-tooltip>Theme: {{ skinLabel(skin) }} · {{ mode }}</q-tooltip>
        </q-btn>
        <q-btn v-if="!MOCK_ENABLED" flat dense round :icon="ICONS.key" aria-label="Change token" @click="signOut">
          <q-tooltip>Change token</q-tooltip>
        </q-btn>
        <q-btn
          flat
          dense
          round
          :icon="vaultButtonIcon"
          aria-label="Vault"
          :class="{ 'vault-btn-on': vaultButtonOn }"
          @click="toggleVault(narrow)"
        >
          <q-tooltip>{{ vaultButtonOn ? "Hide" : "Show" }} the vault · g f</q-tooltip>
        </q-btn>
      </q-toolbar>
    </q-header>

    <q-drawer v-model="leftDrawerOpen" side="left" bordered :width="leftDrawerWidth">
      <div class="row no-wrap full-height">
        <div v-show="leftOpen" class="relative-position full-height column no-wrap" :style="{ width: `${leftWidth}px` }">
          <div v-if="vaultTab" class="q-px-sm q-pt-sm left-tabs">
            <SegmentedControl v-model="leftTab" :options="leftTabs" size="sm" stretch aria-label="Left sidebar" />
          </div>
          <div class="col" style="min-height: 0">
            <ChatSidebar v-if="ready" v-show="!vaultTab || leftTab === 'chats'" />
            <FilesSidebar v-if="ready && vaultTab" v-show="leftTab === 'vault'" />
          </div>
          <ResizeHandle v-model:width="leftWidth" side="left" />
        </div>
        <div
          v-if="columnDocked"
          class="relative-position full-height vault-column"
          :class="{ 'with-chats': leftOpen }"
          :style="{ width: `${vaultWidth}px` }"
        >
          <FilesSidebar v-if="ready" />
          <ResizeHandle v-model:width="vaultWidth" side="left" />
        </div>
      </div>
    </q-drawer>

    <q-drawer v-model="rightDrawerOpen" side="right" bordered :width="vaultWidth">
      <FilesSidebar v-if="ready && rightDocked" />
      <ResizeHandle v-model:width="vaultWidth" side="right" />
    </q-drawer>

    <q-page-container>
      <q-page :style-fn="pageStyle" class="relative-position">
        <Workspace v-if="ready" />
        <VaultFlyout v-if="ready && flyoutEdge" :key="flyoutEdge" :edge="flyoutEdge" />
      </q-page>
    </q-page-container>

    <ContextMenu v-if="ready" />
    <TokenDialog v-if="!MOCK_ENABLED && auth.needsToken" :submit="onToken" />
    <QuickDropDialog v-if="ready" />
    <NoteKeyDialog v-if="ready" />
    <ShareDialog v-if="ready" />
    <BoardPicker v-if="ready" />
    <AppearanceDialog v-if="ready" />
    <LinkPreviewDialog v-if="ready" />
    <RowPeek v-if="ready" />
    <PlayerDeck v-if="ready" />
  </q-layout>
</template>

<style scoped>
.header-search-slot {
  min-width: 0;
  padding: 0 12px;
}
.vault-btn-on {
  background: rgba(255, 255, 255, 0.16);
}
.left-tabs {
  flex: none;
}
.vault-column.with-chats {
  border-left: 1px solid var(--pawn-border);
}
</style>
