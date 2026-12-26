<script setup lang="ts">
// Always in the header: a new document, and the ones edited last.
import { computed } from "vue";
import { openFile } from "@/router";
import { useDraftsStore } from "@/stores/drafts";
import { useNoteKeyStore } from "@/stores/noteKey";
import { ICONS } from "@/lib/icons";
import { docsMenuOpen, newNote } from "@/lib/newNote";
import { noteName } from "@/lib/noteText";
import { relativeTime } from "@/lib/time";

const props = defineProps<{ disable?: boolean }>();
const emit = defineEmits<{ scratchpad: [] }>();
const drafts = useDraftsStore();
const noteKey = useNoteKeyStore();
const waiting = computed(() => drafts.attention.length);
</script>

<template>
  <q-btn flat dense round :icon="ICONS.noteAdd" aria-label="New document" :disable="props.disable" @click="newNote()">
    <q-badge v-if="waiting" floating color="orange" rounded :label="waiting" />
    <q-tooltip>New document · g e · Ctrl+Alt+N</q-tooltip>
  </q-btn>
  <q-btn flat dense icon="expand_more" size="sm" class="docs-more" aria-label="Recent documents" :disable="props.disable">
    <q-tooltip>Recent documents · g r</q-tooltip>
    <q-menu v-model="docsMenuOpen" anchor="bottom right" self="top right" @before-show="drafts.refreshRecent()">
      <q-list dense style="width: 300px">
        <q-item v-close-popup clickable @click="newNote()">
          <q-item-section avatar><q-icon :name="ICONS.noteAdd" /></q-item-section>
          <q-item-section>New note</q-item-section>
          <q-item-section side class="text-caption text-muted">g e</q-item-section>
        </q-item>
        <q-item v-close-popup clickable @click="newNote(true)">
          <q-item-section avatar><q-icon name="lock" /></q-item-section>
          <q-item-section>New encrypted note</q-item-section>
        </q-item>
        <template v-if="waiting">
          <q-separator />
          <div class="section-label">Not on the server yet</div>
          <q-item v-for="s in drafts.attention" :key="s.key" v-close-popup clickable @click="openFile(s.key, { pin: true, edit: true })">
            <q-item-section class="ellipsis-1">{{ noteName(s.key) }}</q-item-section>
            <q-item-section side>
              <span class="pawn-status" :class="s.status === 'conflict' ? 'danger' : 'warn'">
                {{ s.status === "conflict" ? "conflict" : "local only" }}
              </span>
            </q-item-section>
          </q-item>
        </template>
        <q-separator />
        <div class="section-label">Latest edited</div>
        <q-item v-for="r in drafts.recent" :key="r.key" v-close-popup clickable @click="openFile(r.key, { pin: true })">
          <q-item-section avatar><q-icon :name="r.encrypted ? 'lock' : ICONS.markdown" /></q-item-section>
          <q-item-section>
            <q-item-label class="ellipsis-1">{{ r.title }}</q-item-label>
          </q-item-section>
          <q-item-section side class="text-caption text-muted">{{ relativeTime(r.edited_at) }}</q-item-section>
        </q-item>
        <q-item v-if="!drafts.recent.length">
          <q-item-section class="text-muted">Documents you edit show up here.</q-item-section>
        </q-item>
        <q-separator />
        <q-item v-close-popup clickable @click="emit('scratchpad')">
          <q-item-section avatar><q-icon :name="ICONS.scratch" /></q-item-section>
          <q-item-section>Open the scratchpad</q-item-section>
        </q-item>
        <q-item v-if="noteKey.unlocked" v-close-popup clickable @click="drafts.lockNotes()">
          <q-item-section avatar><q-icon name="lock_reset" /></q-item-section>
          <q-item-section>Lock encrypted notes</q-item-section>
        </q-item>
      </q-list>
    </q-menu>
  </q-btn>
</template>

<style scoped>
.docs-more {
  min-width: 18px;
  padding: 0;
  margin-left: -4px;
}
</style>
