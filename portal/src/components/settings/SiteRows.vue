<script setup lang="ts">
// Settings → Tor: a name for each onion address you use.
type Row = { key: string; value: string };
const rows = defineModel<Row[]>({ required: true });

function set(i: number, part: Partial<Row>): void {
  rows.value = rows.value.map((r, at) => (at === i ? { ...r, ...part } : r));
}
</script>

<template>
  <div>
    <div v-for="(row, i) in rows" :key="i" class="sites__row">
      <q-input :model-value="row.key" dense outlined placeholder="Name" aria-label="Name" class="sites__name" @update:model-value="(v) => set(i, { key: String(v ?? '') })" />
      <q-input
        :model-value="row.value"
        dense
        outlined
        spellcheck="false"
        placeholder="Onion address"
        aria-label="Onion address"
        class="sites__url"
        @update:model-value="(v) => set(i, { value: String(v ?? '') })"
      />
      <q-btn flat dense round size="sm" icon="close" aria-label="Remove" @click="rows = rows.filter((_, at) => at !== i)" />
    </div>
    <q-btn flat dense no-caps size="sm" icon="add" label="Add site" @click="rows = [...rows, { key: '', value: '' }]" />
  </div>
</template>

<style scoped>
.sites__row {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
}
.sites__name {
  width: 150px;
}
.sites__url {
  flex: 1;
}
</style>
