<script setup lang="ts">
// One dialog for an entry's appearance (icon, tint, header) or a tag's
// colour. Every pick saves at once; mounted once in App, opened through
// styles.openEditor (docs/PORTAL.md#appearance).
import { computed, ref, watch } from "vue";
import type { HeaderStyle } from "@/api";
import { GRADIENTS, SWATCHES, gradientCss, swatchVar } from "@/lib/palette";
import { ICON_GROUPS, isIconName, searchIcons } from "@/lib/iconCatalog";
import { useStylesStore } from "@/stores/styles";
import HeaderBanner from "./HeaderBanner.vue";

const styles = useStylesStore();

const open = computed({
  get: () => styles.editing !== null,
  set: (v: boolean) => {
    if (!v) styles.editing = null;
  },
});
const target = computed(() => styles.editing);
const entryTarget = computed(() => (target.value && target.value.kind !== "tag" ? target.value : null));
const tagTarget = computed(() => (target.value && target.value.kind === "tag" ? target.value : null));

const current = computed(() => (entryTarget.value ? styles.entry(entryTarget.value.kind, entryTarget.value.ref) : null));
const iconName = computed(() => current.value?.icon || entryTarget.value?.defaultIcon || "");

// ── icon ──
const query = ref("");
watch(target, () => (query.value = ""));
const results = computed(() => searchIcons(query.value));
/** A typed name outside the catalog can still be used. */
const typed = computed(() => {
  const q = query.value.trim().toLowerCase().replace(/\s+/g, "_");
  return q && isIconName(q) && !results.value.includes(q) ? q : null;
});

function setIcon(icon: string | null): void {
  const t = entryTarget.value;
  if (t) void styles.setEntry(t.kind, t.ref, { icon });
}
function setTint(icon_tint: string | null): void {
  const t = entryTarget.value;
  if (t) void styles.setEntry(t.kind, t.ref, { icon_tint });
}

// ── header ──
type Mode = "none" | "solid" | "gradient";
const mode = ref<Mode>("none");
watch(
  current,
  (c) => {
    mode.value = c?.header?.type ?? "none";
  },
  { immediate: true },
);
function setHeader(header: HeaderStyle | null): void {
  const t = entryTarget.value;
  if (t) void styles.setEntry(t.kind, t.ref, { header });
}
function onMode(m: Mode): void {
  mode.value = m;
  if (m === "none") setHeader(null);
  else if (m === "solid" && current.value?.header?.type !== "solid") setHeader({ type: "solid", swatch: "neon" });
  else if (m === "gradient" && current.value?.header?.type !== "gradient")
    setHeader({ type: "gradient", gradient: "synthwave" });
}
const solidKey = computed(() => (current.value?.header?.type === "solid" ? current.value.header.swatch : null));
const gradientKey = computed(() =>
  current.value?.header?.type === "gradient" ? current.value.header.gradient : null,
);

function reset(): void {
  const t = entryTarget.value;
  if (t) void styles.setEntry(t.kind, t.ref, { icon: null, icon_tint: null, header: null });
}

// ── tag ──
const tagOwn = computed(() => (tagTarget.value ? (styles.tags[tagTarget.value.tag] ?? null) : null));
const tagInherited = computed(() => {
  const t = tagTarget.value;
  if (!t || tagOwn.value) return null;
  return styles.tagColor(t.tag)?.key ?? null;
});
function setTagColor(color: string | null): void {
  if (tagTarget.value) void styles.setTag(tagTarget.value.tag, color);
}
</script>

<template>
  <q-dialog v-model="open">
    <q-card v-if="entryTarget" class="appearance-card">
      <HeaderBanner
        v-if="current?.header"
        :header="current.header"
        :icon="iconName"
        :title="entryTarget.title"
        :icon-tint="current?.icon_tint"
      />
      <q-card-section class="row items-center no-wrap q-pb-sm">
        <q-icon
          :name="iconName"
          size="22px"
          class="q-mr-sm"
          :style="current?.icon_tint ? { color: swatchVar(current.icon_tint) ?? undefined } : undefined"
        />
        <div class="col ellipsis-1 text-subtitle2">{{ entryTarget.title }}</div>
        <q-btn flat dense no-caps size="sm" label="Reset" :disable="!current" @click="reset" />
      </q-card-section>

      <q-card-section class="q-pt-none">
        <div class="sub-label">Icon</div>
        <q-input v-model="query" dense outlined clearable placeholder="Search icons" class="q-mb-xs">
          <template #prepend><q-icon name="search" size="18px" /></template>
        </q-input>
        <div class="icon-grid pawn-scroll">
          <template v-if="query.trim()">
            <button
              v-for="name in results"
              :key="name"
              type="button"
              class="icon-cell"
              :class="{ selected: current?.icon === name }"
              :title="name"
              @click="setIcon(name)"
            >
              <q-icon :name="name" size="18px" />
            </button>
            <button v-if="typed" type="button" class="icon-cell" :title="`Use “${typed}”`" @click="setIcon(typed)">
              <q-icon :name="typed" size="18px" />
            </button>
            <div v-if="!results.length && !typed" class="text-caption text-muted q-pa-xs">No match.</div>
          </template>
          <template v-else>
            <template v-for="g in ICON_GROUPS" :key="g.label">
              <div class="icon-group-label">{{ g.label }}</div>
              <button
                v-for="name in g.icons"
                :key="name"
                type="button"
                class="icon-cell"
                :class="{ selected: current?.icon === name }"
                :title="name"
                @click="setIcon(name)"
              >
                <q-icon :name="name" size="18px" />
              </button>
            </template>
          </template>
        </div>
        <div class="row items-center q-mt-xs">
          <q-btn
            flat
            dense
            no-caps
            size="sm"
            icon="undo"
            label="Default icon"
            :disable="!current?.icon"
            @click="setIcon(null)"
          />
        </div>

        <div class="sub-label q-mt-sm">Icon tint</div>
        <div class="row items-center swatch-row">
          <span
            class="sw-dot empty"
            :class="{ selected: !current?.icon_tint }"
            title="Default"
            @click="setTint(null)"
          />
          <span
            v-for="s in SWATCHES"
            :key="s.key"
            class="sw-dot"
            :class="{ selected: current?.icon_tint === s.key }"
            :style="{ background: swatchVar(s.key) ?? undefined }"
            :title="s.label"
            @click="setTint(s.key)"
          />
        </div>

        <div class="sub-label q-mt-sm">Header</div>
        <q-btn-toggle
          :model-value="mode"
          dense
          no-caps
          unelevated
          size="sm"
          toggle-color="primary"
          :options="[
            { label: 'None', value: 'none' },
            { label: 'Solid', value: 'solid' },
            { label: 'Gradient', value: 'gradient' },
          ]"
          @update:model-value="onMode"
        />
        <div v-if="mode === 'solid'" class="row items-center swatch-row q-mt-sm">
          <span
            v-for="s in SWATCHES"
            :key="s.key"
            class="sw-dot"
            :class="{ selected: solidKey === s.key }"
            :style="{ background: swatchVar(s.key) ?? undefined }"
            :title="s.label"
            @click="setHeader({ type: 'solid', swatch: s.key })"
          />
        </div>
        <div v-else-if="mode === 'gradient'" class="gradient-grid q-mt-sm">
          <button
            v-for="g in GRADIENTS"
            :key="g.key"
            type="button"
            class="gradient-bar"
            :class="{ selected: gradientKey === g.key }"
            :style="{ background: gradientCss(g.key) ?? undefined }"
            :title="g.label"
            @click="setHeader({ type: 'gradient', gradient: g.key })"
          >
            <span>{{ g.label }}</span>
          </button>
        </div>
        <div v-if="entryTarget.kind === 'folder' && mode !== 'none'" class="text-caption text-muted q-mt-xs">
          Folders show their header as the stripe and icon colour in the sidebar.
        </div>
      </q-card-section>
      <q-card-actions align="right">
        <q-btn v-close-popup flat no-caps label="Done" color="primary" />
      </q-card-actions>
    </q-card>

    <q-card v-else-if="tagTarget" class="appearance-card">
      <q-card-section class="q-pb-sm">
        <div class="text-subtitle2">#{{ tagTarget.tag }}</div>
        <div class="text-caption text-muted">
          Shown as a dot on chats, boards and files. Sub-tags inherit it unless they have their own.
        </div>
      </q-card-section>
      <q-card-section class="q-pt-none">
        <div class="row items-center swatch-row">
          <span
            class="sw-dot empty"
            :class="{ selected: !tagOwn }"
            :title="tagInherited ? 'Inherit from parent' : 'None'"
            @click="setTagColor(null)"
          />
          <span
            v-for="s in SWATCHES"
            :key="s.key"
            class="sw-dot"
            :class="{ selected: tagOwn === s.key, inherited: tagInherited === s.key }"
            :style="{ background: swatchVar(s.key) ?? undefined }"
            :title="s.label"
            @click="setTagColor(s.key)"
          />
        </div>
        <div v-if="tagInherited" class="text-caption text-muted q-mt-xs">
          Now inheriting from a parent tag (ringed).
        </div>
      </q-card-section>
      <q-card-actions align="right">
        <q-btn v-close-popup flat no-caps label="Done" color="primary" />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.appearance-card {
  width: 340px;
  max-width: calc(100vw - 32px);
  overflow: hidden;
}
.icon-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(30px, 1fr));
  gap: 2px;
  max-height: 168px;
  overflow-y: auto;
  padding: 2px;
}
.icon-group-label {
  grid-column: 1 / -1;
  font-size: 0.65rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--pawn-muted);
  padding: 4px 2px 0;
}
.icon-cell {
  all: unset;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 30px;
  border-radius: 6px;
  cursor: pointer;
  color: var(--pawn-muted);
}
.icon-cell:hover {
  background: var(--pawn-hover);
  color: inherit;
}
.icon-cell.selected {
  background: var(--pawn-active);
  color: var(--q-primary);
}
.swatch-row {
  gap: 8px;
}
.sw-dot.inherited {
  outline: 1.5px dashed var(--pawn-muted);
  outline-offset: 2px;
}
.gradient-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
}
.gradient-bar {
  all: unset;
  height: 26px;
  border-radius: 6px;
  cursor: pointer;
  display: flex;
  align-items: flex-end;
  padding: 0 6px 2px;
  box-sizing: border-box;
  border: 1px solid var(--pawn-border);
}
.gradient-bar span {
  font-size: 0.62rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #fff;
  text-shadow: 0 0 3px rgba(0, 0, 0, 0.6);
}
.gradient-bar.selected {
  outline: 2px solid var(--q-primary);
  outline-offset: 2px;
}
</style>
