<script setup lang="ts">
// Settings → Agent: Pawn's own space. You can open it and start it over;
// there is no way to edit it.
import { onMounted, ref } from "vue";
import { Notify } from "quasar";
import { api, type OwnSpace } from "@/api";
import { confirmAction } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { openFile } from "@/router";

const space = ref<OwnSpace | null>(null);
const busy = ref(false);

async function load(): Promise<void> {
  try {
    space.value = await api().ownSpace();
  } catch {
    space.value = null; // older server, or the migration has not run yet
  }
}
onMounted(load);

async function reset(): Promise<void> {
  const ok = await confirmAction(
    "Reset Pawn's own space",
    "Pawn starts over with an empty page. The old text is kept under Pawn/Self/.",
    "Reset",
  );
  if (!ok) return;
  busy.value = true;
  try {
    const { archived } = await api().resetOwnSpace();
    Notify.create({ message: archived ? `Kept as ${archived}` : "It was already empty", position: "bottom-right" });
    await load();
  } catch (e) {
    notifyError(e, "Could not reset it");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <div v-if="space" class="row items-center no-wrap q-mb-md q-gutter-x-sm">
    <q-icon name="self_improvement" size="20px" />
    <div class="col">
      <div class="text-weight-medium">Pawn's own space</div>
      <div class="text-caption text-muted">
        <template v-if="space.exists">
          {{ space.entries }} {{ space.entries === 1 ? "entry" : "entries" }}, {{ space.carry_chars }} characters carried
          into every chat{{ space.enabled ? "" : " (paused)" }}.
        </template>
        <template v-else>Nothing written yet.</template>
      </div>
    </div>
    <q-btn v-if="space.exists" flat dense no-caps label="Read" @click="openFile(space.path)" />
    <q-btn v-if="space.exists" flat dense no-caps color="negative" label="Reset" :loading="busy" @click="reset" />
  </div>
</template>
