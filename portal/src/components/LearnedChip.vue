<script setup lang="ts">
// One thing Pawn learned about you from a turn, with Undo. An undone fact is
// not learned again. The note itself is Pawn/About me.md (/me shows it).
import { ref, watch } from "vue";
import { api, type LearnedFact } from "@/api";
import { notifyError } from "@/lib/errors";

const props = defineProps<{ fact: LearnedFact }>();
const undone = ref(props.fact.undone);
const busy = ref(false);

watch(
  () => props.fact.undone,
  (v) => (undone.value = v),
);

async function undo(): Promise<void> {
  busy.value = true;
  try {
    await api().undoLearned(props.fact.id);
    undone.value = true;
  } catch (e) {
    notifyError(e, "Could not undo");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div class="learned row items-center no-wrap q-mt-sm text-caption" :class="{ undone }">
    <q-icon name="person_add_alt" size="14px" class="q-mr-xs" />
    <span class="text-muted q-mr-xs">{{ fact.op === "remove" ? "Forgot" : "Learned" }}:</span>
    <span class="what">
      <s v-if="fact.op === 'replace' && fact.old_text" class="text-muted">{{ fact.old_text }}</s>
      {{ fact.op === "remove" ? fact.old_text : fact.text }}
    </span>
    <span v-if="undone" class="text-muted q-ml-sm">undone</span>
    <q-btn v-else flat dense no-caps size="sm" label="Undo" class="q-ml-xs" :loading="busy" @click="undo" />
  </div>
</template>

<style scoped>
.learned {
  max-width: 100%;
}
.what {
  overflow-wrap: anywhere;
}
.undone .what {
  text-decoration: line-through;
  opacity: 0.6;
}
</style>
