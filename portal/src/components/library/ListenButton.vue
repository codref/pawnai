<script lang="ts">
import { api, type LibraryLanguages } from "@/api";

// One fetch per page load, shared by every button (module scope, not per instance).
let cached: Promise<LibraryLanguages> | null = null;

function loadVoices(): Promise<LibraryLanguages> {
  cached ??= api()
    .libraryLanguages()
    .catch((e) => {
      cached = null;
      throw e;
    });
  return cached;
}
</script>

<script setup lang="ts">
// Listen / Narrate split button (docs/LIBRARY.md#listen, docs/TTS.md): the
// main click narrates with the defaults (library.narration_language and
// library.voices / default_voice). The arrow opens a two-step menu: pick a
// language (optional), then click a voice to narrate with both.
import { computed, onMounted, ref } from "vue";
import type { LibraryVoice } from "@/api";

const props = defineProps<{
  label?: string;
  icon?: string;
  tooltip?: string;
  loading?: boolean;
  disable?: boolean;
}>();
const emit = defineEmits<{ (e: "listen", lang: string, voice: string): void }>();

const info = ref<LibraryLanguages | null>(null);
const lang = ref("");

onMounted(async () => {
  try {
    info.value = await loadVoices();
  } catch {
    /* the main click still works */
  }
});

function langName(code: string): string {
  return info.value?.languages.find((l) => l.code === code)?.name ?? code;
}

const defaultLang = computed(() => (info.value?.default ? langName(info.value.default) : "article's language"));

/** Voices that speak the picked language (XTTS ones for "Default": they speak them all). */
const voices = computed<LibraryVoice[]>(() => {
  const all = info.value?.voices ?? [];
  return lang.value ? all.filter((v) => v.languages.includes(lang.value)) : all.filter((v) => v.engine !== "kokoro");
});

const defaultVoice = computed(() => {
  const per = info.value?.per_language ?? {};
  return (lang.value && per[lang.value]) || info.value?.default_voice || "kokoro";
});

function voiceLabel(v: LibraryVoice): string {
  return v.engine === "kokoro" ? v.name : `${v.name} · XTTS`;
}

function go(voice: string): void {
  emit("listen", lang.value, voice);
}
</script>

<template>
  <span class="lb">
    <q-btn-dropdown
      split
      flat
      dense
      no-caps
      size="sm"
      :icon="props.icon ?? 'headphones'"
      :label="props.label"
      :loading="props.loading"
      :disable="props.disable"
      dropdown-icon="translate"
      @click="emit('listen', '', '')"
    >
      <div class="lb__menu">
        <div class="lb__head">Language</div>
        <div class="lb__chips">
          <button type="button" class="lb__chip" :class="{ 'lb__chip--on': !lang }" @click="lang = ''">
            Default · {{ defaultLang }}
          </button>
          <button
            v-for="l in info?.languages ?? []"
            :key="l.code"
            type="button"
            class="lb__chip"
            :class="{ 'lb__chip--on': lang === l.code }"
            :title="l.engines?.join(', ')"
            @click="lang = l.code"
          >
            {{ l.name }}
          </button>
        </div>
        <div class="lb__head">Voice <span class="lb__hint">(click to narrate)</span></div>
        <q-list dense>
          <q-item v-close-popup clickable @click="go('')">
            <q-item-section>Default voice</q-item-section>
            <q-item-section side class="text-caption">{{ defaultVoice }}</q-item-section>
          </q-item>
          <q-item v-for="v in voices" :key="v.id" v-close-popup clickable @click="go(v.id)">
            <q-item-section avatar class="lb__avatar">
              <q-icon :name="v.cloned ? 'record_voice_over' : v.engine === 'xtts' ? 'graphic_eq' : 'volume_up'" size="16px" />
            </q-item-section>
            <q-item-section>{{ voiceLabel(v) }}</q-item-section>
            <q-item-section v-if="v.cloned" side class="text-caption">cloned</q-item-section>
          </q-item>
          <q-item v-if="!lang && !voices.length">
            <q-item-section class="text-caption">Pick a language to see its Kokoro voices</q-item-section>
          </q-item>
        </q-list>
      </div>
    </q-btn-dropdown>
    <q-tooltip v-if="props.tooltip">{{ props.tooltip }}</q-tooltip>
  </span>
</template>

<style scoped>
.lb {
  display: inline-flex;
}
.lb__menu {
  width: 280px;
  max-height: 70vh;
  overflow-y: auto;
  padding-bottom: 4px;
}
.lb__head {
  padding: 8px 12px 4px;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  opacity: 0.7;
}
.lb__hint {
  text-transform: none;
  letter-spacing: 0;
}
.lb__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 0 12px 4px;
}
.lb__chip {
  border: 1px solid currentColor;
  border-radius: 10px;
  background: transparent;
  color: inherit;
  opacity: 0.6;
  font-size: 11px;
  padding: 1px 8px;
  cursor: pointer;
}
.lb__chip--on {
  opacity: 1;
  color: var(--pawn-neon, var(--q-primary));
}
.lb__avatar {
  min-width: 24px;
}
</style>
