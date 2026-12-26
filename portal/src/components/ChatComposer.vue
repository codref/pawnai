<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from "vue";
import { api } from "@/api";
import { useChatsStore } from "@/stores/chats";
import { DND_FILE, hasOsFiles, hasType } from "@/lib/dnd";
import { notifyError } from "@/lib/errors";
import { isSallama, providerLabel } from "@/lib/models";
import { filterSlash, loadSlash, slashQuery, type SlashOption } from "@/lib/slash";
import type { SlashPayload } from "@/api";
import {
  imageProblem,
  isImageFile,
  pendingImage,
  releaseImage,
  type PendingImage,
} from "@/lib/attachments";

const props = defineProps<{ modelValue: string; streaming: boolean; notes: string[] }>();
const emit = defineEmits<{
  (e: "update:modelValue", v: string): void;
  (e: "send", images: File[]): void;
  (e: "stop"): void;
  (e: "note", path: string): void;
  (e: "remove-note", path: string): void;
}>();

const chats = useChatsStore();
const input = ref<{ focus: () => void } | null>(null);
const picker = ref<HTMLInputElement | null>(null);
const images = ref<PendingImage[]>([]);
const dropping = ref(false);
const uploading = ref(0);
const search = ref("");
const menu = ref(false);

const vision = computed(() => Boolean(chats.choice?.vision));
const canSend = computed(() => !!props.modelValue.trim() || images.value.length > 0);

const EFFORT_LABEL: Record<string, string> = { none: "Off", low: "Low", medium: "Med", high: "High" };
const effortLabel = (v: string) => EFFORT_LABEL[v] ?? v;

const groups = computed(() => {
  const q = search.value.trim().toLowerCase();
  const out = new Map<string, NonNullable<typeof chats.models>["models"]>();
  for (const m of chats.models?.models ?? []) {
    if (q && !m.id.toLowerCase().includes(q)) continue;
    out.set(m.provider, [...(out.get(m.provider) ?? []), m]);
  }
  return [...out.entries()];
});

const chipLabel = computed(() => {
  const c = chats.choice;
  return c ? c.model : chats.model || "model";
});

const chipTitle = computed(() => {
  const c = chats.choice;
  return c ? `${c.id}, served by ${providerLabel(c.provider, chats.models?.providers)}` : "";
});

/** Ask again on open: a model pulled on the local server shows up at once. */
function openMenu(): void {
  search.value = "";
  void chats.loadModels();
}

function baseName(path: string): string {
  return path.split("/").pop() ?? path;
}

function addFiles(list: File[]): void {
  const plain: File[] = [];
  for (const f of list) {
    if (!isImageFile(f)) {
      plain.push(f);
      continue;
    }
    if (!vision.value) {
      notifyError(new Error("This model can't see images. Pick a vision model."));
      continue;
    }
    const problem = imageProblem(f, images.value.length);
    if (problem) {
      notifyError(new Error(problem));
      continue;
    }
    images.value = [...images.value, pendingImage(f)];
  }
  if (plain.length) void uploadPlain(plain);
}

/** Non-images land in the vault scratch folder and ride along as context notes. */
async function uploadPlain(list: File[]): Promise<void> {
  for (const f of list) {
    uploading.value++;
    try {
      const stat = await api().uploadFile(f);
      emit("note", stat.key);
    } catch (e) {
      notifyError(e, `Could not upload ${f.name}`);
    } finally {
      uploading.value--;
    }
  }
}

function removeImage(id: string): void {
  const img = images.value.find((i) => i.id === id);
  if (img) releaseImage(img);
  images.value = images.value.filter((i) => i.id !== id);
}

function onPaste(ev: ClipboardEvent): void {
  const files = Array.from(ev.clipboardData?.files ?? []);
  if (!files.length) return;
  ev.preventDefault();
  addFiles(files);
}

function onPick(ev: Event): void {
  const el = ev.target as HTMLInputElement;
  addFiles(Array.from(el.files ?? []));
  el.value = "";
}

function onDragOver(ev: DragEvent): void {
  if (!hasType(ev, DND_FILE) && !hasOsFiles(ev)) return;
  ev.preventDefault();
  dropping.value = true;
}

function onDrop(ev: DragEvent): void {
  dropping.value = false;
  const path = ev.dataTransfer?.getData(DND_FILE);
  if (path) {
    ev.preventDefault();
    emit("note", path);
    return;
  }
  if (hasOsFiles(ev)) {
    ev.preventDefault();
    addFiles(Array.from(ev.dataTransfer?.files ?? []));
  }
}

function submit(): void {
  if (props.streaming || !canSend.value) return;
  const files = images.value.map((i) => i.file);
  images.value.forEach(releaseImage);
  images.value = [];
  emit("send", files);
}

// ── "/" menu: built-in commands and the user's skills ──
const slashData = ref<SlashPayload | null>(null);
const slashIndex = ref(0);
const slashClosed = ref(false);
const slashWord = computed(() => slashQuery(props.modelValue));
const slashOptions = computed<SlashOption[]>(() =>
  slashWord.value === null || slashClosed.value ? [] : filterSlash(slashData.value, slashWord.value),
);
watch(slashWord, (w, prev) => {
  slashIndex.value = 0;
  if (w === null) slashClosed.value = false;
  if (w !== null && prev === null) {
    loadSlash()
      .then((d) => (slashData.value = d))
      .catch(() => {
        /* the menu is a convenience; typing still works */
      });
  }
});

function pickSlash(opt: SlashOption): void {
  emit("update:modelValue", opt.command + " ");
  slashClosed.value = true;
  input.value?.focus();
}

function onKeydown(ev: KeyboardEvent): void {
  if (slashOptions.value.length && !ev.isComposing) {
    const n = slashOptions.value.length;
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      slashIndex.value = (slashIndex.value + (ev.key === "ArrowDown" ? 1 : n - 1)) % n;
      return;
    }
    if (ev.key === "Tab" || (ev.key === "Enter" && !ev.shiftKey)) {
      ev.preventDefault();
      pickSlash(slashOptions.value[slashIndex.value]);
      return;
    }
    if (ev.key === "Escape") {
      ev.preventDefault();
      slashClosed.value = true;
      return;
    }
  }
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
    ev.preventDefault();
    submit();
  }
}

function pickModel(id: string): void {
  chats.setModel(id);
}

onBeforeUnmount(() => images.value.forEach(releaseImage));
defineExpose({ focus: () => input.value?.focus() });
</script>

<template>
  <div
    class="composer q-px-md q-pb-md q-pt-sm"
    @dragover="onDragOver"
    @dragleave="dropping = false"
    @drop="onDrop"
  >
    <div class="thread">
      <div v-if="slashOptions.length" class="slash-menu" role="listbox" aria-label="Commands and skills">
        <button
          v-for="(o, i) in slashOptions"
          :key="o.command"
          type="button"
          role="option"
          class="slash-item"
          :class="{ active: i === slashIndex }"
          :aria-selected="i === slashIndex"
          @mousedown.prevent="pickSlash(o)"
          @mouseenter="slashIndex = i"
        >
          <q-icon :name="o.kind === 'skill' ? 'extension' : 'bolt'" size="14px" class="slash-icon" />
          <span class="mono slash-cmd">{{ o.usage }}</span>
          <span class="slash-help ellipsis">{{ o.help }}</span>
        </button>
      </div>

      <div class="console" :class="{ dropping, busy: streaming }">
        <div v-if="notes.length || images.length || uploading" class="tray">
          <div v-for="img in images" :key="img.id" class="thumb">
            <img :src="img.url" :alt="img.file.name" />
            <button type="button" class="thumb-x" :aria-label="`Remove ${img.file.name}`" @click="removeImage(img.id)">
              <q-icon name="close" size="12px" />
            </button>
          </div>
          <span v-for="p in notes" :key="p" class="tag-chip note-chip">
            <q-icon name="attach_file" size="12px" />
            {{ baseName(p) }}
            <button type="button" class="chip-x" :aria-label="`Remove ${baseName(p)}`" @click="emit('remove-note', p)">
              <q-icon name="close" size="12px" />
            </button>
            <q-tooltip>{{ p }}</q-tooltip>
          </span>
          <span v-if="uploading" class="tag-chip note-chip"><q-spinner size="12px" /> uploading</span>
        </div>

        <q-input
          ref="input"
          :model-value="modelValue"
          type="textarea"
          autogrow
          borderless
          dense
          class="console-input"
          placeholder="Message Pawn…"
          input-style="max-height: 200px; min-height: 24px"
          @update:model-value="(v) => emit('update:modelValue', String(v ?? ''))"
          @keydown="onKeydown"
          @paste="onPaste"
        />

        <div class="toolbar">
          <q-btn flat dense round size="sm" icon="attach_file" aria-label="Attach files or images" @click="picker?.click()">
            <q-tooltip>Attach images or files · paste or drop works too</q-tooltip>
          </q-btn>
          <input ref="picker" type="file" multiple hidden @change="onPick" />

          <button type="button" class="chip model-chip" :title="chipTitle">
            <q-icon name="smart_toy" size="14px" />
            <span class="ellipsis-1 chip-text">{{ chipLabel }}</span>
            <q-icon v-if="vision" name="visibility" size="13px" class="chip-flag" />
            <template v-if="chats.reasoning">
              <span class="chip-sep">//</span>
              <span class="chip-effort">{{ effortLabel(chats.reasoning) }}</span>
            </template>
            <q-icon name="expand_less" size="14px" />
            <q-menu v-model="menu" anchor="top left" self="bottom left" :offset="[0, 6]" class="model-menu" @before-show="openMenu">
              <div class="menu-body">
                <q-input v-model="search" dense borderless autofocus placeholder="Search models" class="menu-search" @keydown.stop>
                  <template #prepend><q-icon name="search" size="16px" /></template>
                </q-input>

                <div v-if="chats.choice?.reasoning?.length" class="menu-sec">
                  <div class="sub-label">Effort</div>
                  <div class="opts">
                    <button
                      v-for="r in chats.choice.reasoning"
                      :key="r"
                      type="button"
                      class="opt"
                      :class="{ on: chats.reasoning === r }"
                      @click="chats.setTuning({ reasoning: r })"
                    >
                      {{ effortLabel(r) }}
                    </button>
                  </div>
                </div>
                <div v-if="chats.choice?.routes?.length" class="menu-sec">
                  <div class="sub-label">Route</div>
                  <div class="opts">
                    <button
                      v-for="r in chats.choice.routes"
                      :key="r"
                      type="button"
                      class="opt"
                      :class="{ on: chats.route === r }"
                      @click="chats.setTuning({ route: r })"
                    >
                      {{ r }}
                    </button>
                  </div>
                </div>

                <div class="menu-list pawn-scroll">
                  <template v-for="[provider, list] in groups" :key="provider">
                    <div class="sub-label menu-provider" :class="{ sallama: isSallama(provider, chats.models?.providers) }">
                      {{ providerLabel(provider, chats.models?.providers) }}
                    </div>
                    <button
                      v-for="m in list"
                      :key="m.id"
                      type="button"
                      class="menu-item"
                      :class="{ on: m.id === chats.model }"
                      @click="pickModel(m.id); menu = false"
                    >
                      <span class="ellipsis-1 col">{{ m.model }}</span>
                      <q-icon v-if="m.vision" name="visibility" size="14px"><q-tooltip>Sees images</q-tooltip></q-icon>
                      <q-icon v-if="m.reasoning?.length" name="psychology" size="14px"><q-tooltip>Adjustable effort</q-tooltip></q-icon>
                    </button>
                  </template>
                  <div v-if="!groups.length" class="text-caption text-muted q-pa-sm">No matching model.</div>
                </div>
              </div>
            </q-menu>
          </button>

          <q-space />
          <span class="kbd-hint">ENTER ↵ send · SHIFT ↵ line</span>
          <q-btn v-if="streaming" unelevated dense class="send-btn stop" icon="stop" aria-label="Stop" @click="emit('stop')" />
          <q-btn v-else unelevated dense class="send-btn" icon="send" aria-label="Send" :disable="!canSend" @click="submit" />
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.thread {
  position: relative;
  max-width: 820px;
  margin: 0 auto;
}
.composer {
  border-top: 1px solid var(--pawn-border);
}
.console {
  --stripe: var(--pawn-neon, #5ce1ff);
  position: relative;
  background: linear-gradient(180deg, color-mix(in srgb, var(--pawn-tabbar) 92%, var(--stripe)), var(--pawn-tabbar));
  border: 1px solid color-mix(in srgb, var(--stripe) 42%, transparent);
  box-shadow: inset 3px 0 0 var(--stripe);
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);
  padding: 8px 12px 6px 14px;
  transition: border-color 0.15s, box-shadow 0.15s;
}
.console:focus-within {
  border-color: var(--stripe);
  box-shadow: inset 3px 0 0 var(--stripe), 0 0 14px color-mix(in srgb, var(--stripe) 35%, transparent);
}
.console.dropping {
  --stripe: var(--pawn-hot, #ff4d9a);
  border-style: dashed;
}
.console.busy {
  --stripe: var(--pawn-hot, #ff4d9a);
}
.console-input :deep(textarea) {
  font-family: var(--pawn-mono, monospace);
  font-size: 13px;
  line-height: 1.5;
  padding: 2px 0;
}
.console-input :deep(textarea::placeholder) {
  color: var(--pawn-muted);
  opacity: 0.8;
}
.tray {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
}
.thumb {
  position: relative;
  width: 56px;
  height: 56px;
  border: 1px solid color-mix(in srgb, var(--stripe) 50%, transparent);
  clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.thumb-x,
.chip-x {
  all: unset;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.thumb-x {
  position: absolute;
  top: 0;
  right: 0;
  width: 16px;
  height: 16px;
  background: rgba(0, 0, 0, 0.7);
  color: var(--pawn-hot, #ff4d9a);
}
.chip-x:hover,
.thumb-x:hover {
  color: var(--pawn-hot, #ff4d9a);
}
.note-chip {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 4px;
  padding-top: 4px;
  border-top: 1px dashed color-mix(in srgb, var(--stripe) 22%, transparent);
}
.chip {
  all: unset;
  box-sizing: border-box;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  max-width: 100%;
  min-width: 0;
  padding: 2px 8px;
  font-family: var(--pawn-mono, monospace);
  font-size: 11px;
  letter-spacing: 0.04em;
  color: var(--pawn-neon, #5ce1ff);
  border: 1px solid color-mix(in srgb, var(--pawn-neon, #5ce1ff) 35%, transparent);
}
.chip:hover,
.chip:focus-visible {
  background: color-mix(in srgb, var(--pawn-neon, #5ce1ff) 12%, transparent);
}
.chip-text {
  max-width: 180px;
}
.chip-sep {
  color: var(--pawn-hot, #ff4d9a);
}
.chip-effort {
  text-transform: uppercase;
}
.chip-flag {
  opacity: 0.8;
}
.kbd-hint {
  font-family: var(--pawn-mono, monospace);
  font-size: 10px;
  letter-spacing: 0.08em;
  color: var(--pawn-muted);
  white-space: nowrap;
}
@media (max-width: 640px) {
  .kbd-hint {
    display: none;
  }
}
.send-btn {
  min-width: 34px;
  background: color-mix(in srgb, var(--pawn-neon, #5ce1ff) 18%, transparent);
  color: var(--pawn-neon, #5ce1ff);
  border: 1px solid var(--pawn-neon, #5ce1ff);
  border-radius: 0;
  clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 0 100%);
}
.send-btn.stop {
  color: var(--pawn-hot, #ff4d9a);
  border-color: var(--pawn-hot, #ff4d9a);
  background: color-mix(in srgb, var(--pawn-hot, #ff4d9a) 18%, transparent);
}
.menu-body {
  width: 300px;
  max-width: 90vw;
  padding: 6px;
}
.menu-search {
  border-bottom: 1px solid var(--pawn-border);
  padding: 0 4px;
}
.opts {
  display: flex;
  gap: 4px;
  margin-top: 4px;
}
.opt {
  all: unset;
  cursor: pointer;
  flex: 1;
  text-align: center;
  padding: 3px 0;
  font-family: var(--pawn-mono, monospace);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  border: 1px solid var(--pawn-border);
}
.opt:hover,
.opt:focus-visible {
  border-color: var(--pawn-neon, #5ce1ff);
}
.opt.on {
  color: var(--pawn-neon, #5ce1ff);
  border-color: var(--pawn-neon, #5ce1ff);
  background: color-mix(in srgb, var(--pawn-neon, #5ce1ff) 14%, transparent);
}
.menu-sec {
  padding: 8px 4px 2px;
}
.menu-list {
  max-height: 260px;
  overflow-y: auto;
  margin-top: 6px;
}
.menu-provider {
  padding: 6px 4px 2px;
}
.menu-provider.sallama {
  color: var(--pawn-neon, var(--q-primary));
}
.menu-item {
  all: unset;
  box-sizing: border-box;
  width: 100%;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 8px;
  cursor: pointer;
  font-family: var(--pawn-mono, monospace);
  font-size: 12px;
  border-left: 2px solid transparent;
}
.menu-item:hover,
.menu-item:focus-visible {
  background: var(--pawn-hover);
}
.menu-item.on {
  border-left-color: var(--pawn-hot, #ff4d9a);
  background: var(--pawn-active);
}
.slash-menu {
  position: absolute;
  left: 8px;
  right: 8px;
  bottom: calc(100% + 4px);
  z-index: 20;
  max-height: 280px;
  overflow: auto;
  padding: 4px;
  border-radius: 8px;
  border: 1px solid var(--pawn-border, rgba(128, 128, 128, 0.3));
  background: var(--pawn-tabbar, #1e1e1e);
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
}
.slash-item {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 5px 8px;
  border: 0;
  border-radius: 6px;
  background: transparent;
  color: inherit;
  text-align: left;
  cursor: pointer;
}
.slash-item.active {
  background: var(--pawn-surface-2, rgba(128, 128, 128, 0.15));
}
.slash-cmd {
  font-size: 12px;
  white-space: nowrap;
}
.slash-help {
  font-size: 12px;
  opacity: 0.7;
  min-width: 0;
}
.slash-icon {
  opacity: 0.7;
}
</style>
