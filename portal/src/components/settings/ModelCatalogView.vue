<script setup lang="ts">
// Settings → Models: every catalog model by provider, which ones the pickers
// show, and whether a local server's own list is used.
import { computed, ref } from "vue";
import { api, HttpError, type CatalogPatch, type ModelCatalog, type ModelChoice, type SettingsPayload } from "@/api";
import { notifyError } from "@/lib/errors";
import { ICONS } from "@/lib/icons";
import { isSallama, modelDetails, providerLabel } from "@/lib/models";

const props = defineProps<{ catalog: ModelCatalog }>();
const emit = defineEmits<{ (e: "updated", payload: SettingsPayload): void }>();
const busy = ref(false);

const sections = computed(() =>
  (props.catalog.providers ?? []).map((p) => ({
    ...p,
    label: providerLabel(p.id, props.catalog.providers),
    sallama: isSallama(p.id, props.catalog.providers),
    models: props.catalog.models.filter((m) => m.provider === p.id),
  })),
);

async function run(call: () => Promise<SettingsPayload>): Promise<void> {
  busy.value = true;
  try {
    emit("updated", await call());
  } catch (e) {
    notifyError(readable(e), "Could not change the model list");
  } finally {
    busy.value = false;
  }
}

function readable(e: unknown): unknown {
  if (!(e instanceof HttpError) || e.status !== 422) return e;
  try {
    const { errors } = JSON.parse(e.detail) as { errors?: Record<string, string> };
    return errors ? new Error(Object.values(errors).join("; ")) : e;
  } catch {
    return e;
  }
}

const patch = (body: CatalogPatch) => run(() => api().patchCatalog(body));
const show = (list: ModelChoice[], on: boolean) =>
  patch({ hidden: Object.fromEntries(list.filter((m) => !locked(m)).map((m) => [m.id, !on])) });
/** The default model is always offered. */
const locked = (m: ModelChoice) => m.id === props.catalog.background;
</script>

<template>
  <section v-for="p in sections" :key="p.id" class="q-mb-lg">
    <div class="row items-center q-gutter-x-sm q-mb-xs">
      <span class="backend" :class="{ sallama: p.sallama }">
        <q-icon :name="p.local ? 'dns' : 'cloud'" size="14px" />
        {{ p.label }}
      </span>
      <span v-if="p.label !== p.id" class="mono text-caption text-muted">{{ p.id }}@…</span>
      <span v-if="p.online === false" class="text-caption text-negative">not answering, showing the last known list</span>
      <q-space />
      <q-btn flat dense no-caps size="sm" label="Show all" :disable="busy" @click="show(p.models, true)" />
      <q-btn flat dense no-caps size="sm" label="Hide all" :disable="busy" @click="show(p.models, false)" />
      <q-btn
        v-if="p.fetch_models"
        flat
        dense
        round
        size="sm"
        :icon="ICONS.refresh"
        aria-label="Fetch the list again"
        :loading="busy"
        @click="run(() => api().refreshCatalog())"
      />
    </div>
    <q-toggle
      v-if="p.local || p.fetch_models"
      dense
      class="q-mb-sm"
      :model-value="p.fetch_models"
      :disable="busy"
      label="Fetch models from server"
      @update:model-value="(on: boolean) => patch({ fetch: { [p.id]: on } })"
    />
    <q-markup-table flat bordered dense>
      <thead>
        <tr><th class="text-left">Model</th><th>Vision</th><th>In picker</th></tr>
      </thead>
      <tbody>
        <tr v-for="m in p.models" :key="m.id" :class="{ off: m.hidden && !locked(m) }">
          <td>
            <span class="mono">{{ m.model }}</span>
            <q-badge v-if="locked(m)" color="primary" label="default" class="q-ml-xs" />
            <q-badge v-if="m.missing" outline color="warning" label="not installed" class="q-ml-xs" />
            <div v-if="modelDetails(m)" class="text-caption text-muted">{{ modelDetails(m) }}</div>
          </td>
          <td class="text-center"><q-icon v-if="m.vision" name="visibility" aria-label="Sees images" /></td>
          <td class="text-center">
            <q-toggle
              dense
              :model-value="locked(m) || (!m.hidden && !m.missing)"
              :disable="busy || locked(m) || m.missing"
              :aria-label="`Show ${m.model} in the model picker`"
              @update:model-value="(on: boolean) => show([m], on)"
            />
          </td>
        </tr>
      </tbody>
    </q-markup-table>
  </section>
  <div class="text-caption text-muted q-mb-md">
    Hidden models still work where they are already set. Providers, keys and per-model options are edited in pawnai.yaml.
  </div>
</template>

<style scoped>
.backend {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-weight: 600;
}
.backend.sallama {
  padding: 1px 8px;
  color: var(--pawn-neon, var(--q-primary));
  border: 1px solid currentColor;
}
.off td:first-child {
  opacity: 0.55;
}
</style>
