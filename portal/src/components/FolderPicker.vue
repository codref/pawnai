<script setup lang="ts">
// Pick a vault folder, or type a new path. Opened through promptFolder()
// (lib/dialogs.ts); resolves to a path without slashes at the ends, "" = root.
import { computed, onMounted, ref } from "vue";
import { useDialogPluginComponent } from "quasar";
import { api } from "@/api";
import { notifyError } from "@/lib/errors";

const props = withDefaults(
  defineProps<{ title: string; message?: string; value?: string; ok?: string; exclude?: string }>(),
  { message: "", value: "", ok: "Move", exclude: "" },
);
defineEmits([...useDialogPluginComponent.emits]);
const { dialogRef, onDialogHide, onDialogOK, onDialogCancel } = useDialogPluginComponent<string>();
void dialogRef; // bound in the template

const path = ref(props.value);
/** The list follows typing, not the starting value. */
const typed = ref(false);
const folders = ref<string[]>([]);
const loading = ref(true);

const clean = computed(() => path.value.trim().replace(/^\/+|\/+$/g, "").replace(/\/{2,}/g, "/"));
const options = computed(() =>
  // A folder cannot go into itself.
  props.exclude ? folders.value.filter((f) => !`${f}/`.startsWith(`${props.exclude}/`)) : folders.value,
);
const shown = computed(() => {
  const words = typed.value ? clean.value.toLowerCase().split(/\s+/).filter(Boolean) : [];
  return options.value.filter((f) => words.every((w) => f.toLowerCase().includes(w))).slice(0, 300);
});
const isNew = computed(() => Boolean(clean.value) && !loading.value && !folders.value.includes(clean.value));

function pick(folder: string): void {
  path.value = folder;
  typed.value = false;
}

onMounted(async () => {
  try {
    folders.value = await api().listVaultFolders();
  } catch (e) {
    notifyError(e, "Could not list folders");
  } finally {
    loading.value = false;
  }
});
</script>

<template>
  <q-dialog ref="dialogRef" @hide="onDialogHide">
    <q-card class="picker column no-wrap">
      <q-card-section class="q-pb-sm">
        <div class="text-h6">{{ title }}</div>
        <div v-if="message" class="text-caption text-muted ellipsis-1">{{ message }}</div>
      </q-card-section>
      <q-card-section class="q-py-none">
        <q-input
          v-model="path"
          outlined
          dense
          autofocus
          label="Folder"
          stack-label
          placeholder="Vault root"
          :hint="isNew ? 'New folder: it will be created' : clean ? '' : 'Vault root'"
          @update:model-value="typed = true"
          @keydown.enter="onDialogOK(clean)"
        />
      </q-card-section>
      <q-card-section class="col list pawn-scroll q-pt-xs">
        <q-spinner v-if="loading" size="20px" class="q-ma-sm" />
        <q-list v-else dense>
          <q-item v-if="!typed || !clean" clickable :active="!clean" @click="pick('')" @dblclick="onDialogOK('')">
            <q-item-section avatar class="icon"><q-icon name="home" size="18px" /></q-item-section>
            <q-item-section>Vault root</q-item-section>
          </q-item>
          <q-item
            v-for="f in shown"
            :key="f"
            clickable
            :active="f === clean"
            :style="{ paddingLeft: `${16 + (typed ? 0 : f.split('/').length - 1) * 14}px` }"
            @click="pick(f)"
            @dblclick="onDialogOK(f)"
          >
            <q-item-section avatar class="icon"><q-icon name="folder" size="18px" /></q-item-section>
            <q-item-section class="ellipsis-1">{{ typed ? f : f.split("/").pop() }}</q-item-section>
          </q-item>
        </q-list>
      </q-card-section>
      <q-card-actions align="right">
        <q-btn flat no-caps label="Cancel" @click="onDialogCancel" />
        <q-btn flat no-caps color="primary" :label="ok" @click="onDialogOK(clean)" />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.picker {
  width: 440px;
  max-width: 92vw;
  height: 520px;
  max-height: 80vh;
}
.list {
  min-height: 0;
}
.icon {
  min-width: 30px;
}
</style>
