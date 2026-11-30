<script setup lang="ts">
// "Send to board": one dialog for every place that pins cards elsewhere (brainmap
// card verb, dossier, selection, Inbox item). Driven by `boards.picker`.
import { computed, ref, watch } from "vue";
import { useBoardsStore } from "@/stores/boards";

const boards = useBoardsStore();
const target = ref<string | null>(null);
const title = ref("");
const withWeb = ref(true);

const pick = computed(() => boards.picker);
const extra = computed(() => (pick.value?.web ? pick.value.web.length - pick.value.ids.length : 0));
const options = computed(() =>
  boards.dropTargets.filter((b) => b.name !== pick.value?.from).map((b) => ({ label: b.title, value: b.name })),
);
const itemsOnly = computed(() => !!pick.value && pick.value.ids.every((i) => i.startsWith("item:")));

watch(pick, (p) => {
  target.value = null;
  title.value = p?.title ?? "";
  withWeb.value = true;
});

function close(): void {
  boards.picker = null;
}

async function submit(): Promise<void> {
  const p = pick.value;
  if (!p || (!target.value && !title.value.trim())) return;
  const ids = withWeb.value && p.web?.length ? p.web : p.ids;
  close();
  await boards.sendToBoard(target.value ? { name: target.value } : { title: title.value }, ids, p.from);
}
</script>

<template>
  <q-dialog :model-value="!!pick" @update:model-value="(v) => !v && close()">
    <q-card v-if="pick" style="min-width: 340px; max-width: 420px">
      <q-card-section>
        <div class="text-overline text-muted">
          {{ itemsOnly ? `${pick.ids.length} ITEM(S)` : `${pick.ids.length} CARD(S)` }}
        </div>
        <div class="text-h6">Send to a board</div>
        <div v-if="itemsOnly" class="text-caption text-muted">
          Filed items leave the Items board. Take them off the board to bring them back.
        </div>
      </q-card-section>
      <q-card-section class="q-pt-none">
        <q-checkbox
          v-if="extra > 0"
          v-model="withWeb"
          dense
          class="q-mb-sm"
          :label="`Bring its strings (${extra} connected card${extra > 1 ? 's' : ''})`"
        />
        <q-select
          v-model="target"
          outlined
          dense
          clearable
          emit-value
          map-options
          autofocus
          :options="options"
          label="Existing board"
          @update:model-value="(v: string | null) => v && submit()"
        />
        <div class="text-caption text-muted q-my-sm">or start a new one</div>
        <q-input
          v-model="title"
          outlined
          dense
          label="New board name"
          :disable="!!target"
          @keydown.enter="submit"
        />
      </q-card-section>
      <q-card-actions align="right">
        <q-btn flat no-caps label="Cancel" @click="close" />
        <q-btn
          unelevated
          no-caps
          color="primary"
          :label="target ? 'Send' : 'New board'"
          :disable="!target && !title.trim()"
          @click="submit"
        />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>
