<script setup lang="ts">
// A board's Sources and web budget (docs/plans/BOARDS_V2.md, phase 4): which
// sites Pawn's shifts may read for this board, on top of Settings → Boards.
// Open by default (any site but the blocked ones); "Only these sources from
// now on" keeps Pawn to the sites whose pages are still on the wall. Every
// change is logged and can be undone from the desk's Activity.
import { computed, ref, watch } from "vue";
import { Notify } from "quasar";
import { api, type BoardRead, type BoardSources } from "@/api";
import { useBoardsStore } from "@/stores/boards";
import { notifyError } from "@/lib/errors";
import { relativeTime } from "@/lib/time";

const props = defineProps<{ board: string; modelValue: boolean }>();
const emit = defineEmits<{ "update:modelValue": [open: boolean]; saved: [] }>();

const boards = useBoardsStore();
const row = computed(() => boards.byName.get(props.board) ?? null);

const mode = ref<BoardSources["mode"]>("open");
const allow = ref<string[]>([]);
const deny = ref<string[]>([]);
const pages = ref<number | null>(null);
const addAllow = ref("");
const addDeny = ref("");
const reads = ref<BoardRead[]>([]);
const onWall = ref<string[]>([]);
const busy = ref(false);

watch(
  () => props.modelValue,
  async (open) => {
    if (!open) return;
    const src = row.value?.sources ?? { mode: "open", allow: [], deny: [] };
    mode.value = src.mode;
    allow.value = [...src.allow];
    deny.value = [...src.deny];
    pages.value = row.value?.budget?.max_pages ?? null;
    try {
      const r = await api().boardReads(props.board);
      reads.value = r.reads;
      onWall.value = r.hosts;
    } catch (e) {
      notifyError(e, "Could not load the pages Pawn read");
    }
  },
  { immediate: true },
);

/** Pages read per site, newest site first. */
const sites = computed(() => {
  const by = new Map<string, { host: string; cited: number; read: number; refused: number; at: string }>();
  for (const r of reads.value) {
    const s = by.get(r.host) ?? { host: r.host, cited: 0, read: 0, refused: 0, at: r.created_at ?? "" };
    s[r.status]++;
    by.set(r.host, s);
  }
  return [...by.values()];
});

function host(value: string): string {
  const v = value.trim().toLowerCase();
  try {
    return new URL(v.includes("://") ? v : `https://${v}`).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
}

function add(list: "allow" | "deny"): void {
  const box = list === "allow" ? addAllow : addDeny;
  const h = host(box.value);
  if (!h || !h.includes(".")) return;
  const target = list === "allow" ? allow : deny;
  if (!target.value.includes(h)) target.value = [...target.value, h];
  box.value = "";
}

async function save(): Promise<void> {
  busy.value = true;
  try {
    boards.upsert(await api().setBoardSources(props.board, { mode: mode.value, allow: allow.value, deny: deny.value }));
    const before = row.value?.budget?.max_pages ?? null;
    if (pages.value !== before) {
      const rest = { ...(row.value?.budget ?? {}) };
      delete rest.max_pages;
      await boards.patch(props.board, { budget: pages.value === null ? rest : { ...rest, max_pages: pages.value } });
    }
    emit("saved");
    emit("update:modelValue", false);
  } catch (e) {
    notifyError(e, "Could not save the sources");
  } finally {
    busy.value = false;
  }
}

async function onlyThese(): Promise<void> {
  busy.value = true;
  try {
    const b = await api().allowOnlyBoardSources(props.board);
    boards.upsert(b);
    mode.value = "allow_only";
    allow.value = [...(b.sources?.allow ?? [])];
    Notify.create({ message: `Only ${allow.value.length} site(s) from now on.`, position: "bottom-right" });
    emit("saved");
  } catch (e) {
    notifyError(e, "Could not narrow the sources");
  } finally {
    busy.value = false;
  }
}
</script>

<template>
  <q-dialog :model-value="modelValue" @update:model-value="(v) => emit('update:modelValue', v)">
    <q-card dark class="sources-card">
      <q-card-section class="row items-center q-pb-sm">
        <div class="text-subtitle1">Sources for this board</div>
        <q-space />
        <q-btn flat dense round icon="close" @click="emit('update:modelValue', false)" />
      </q-card-section>
      <q-card-section class="q-pt-none">
        <div class="hint">
          Which sites Pawn's shifts may read for this board, on top of Settings → Boards. A site covers its
          subdomains. Changes are logged and undoable.
        </div>
        <q-option-group
          v-model="mode"
          dense
          dark
          inline
          :options="[
            { label: 'Open: any site but the blocked ones', value: 'open' },
            { label: 'Only the allowed sites', value: 'allow_only' },
          ]"
        />
        <div class="lists">
          <div>
            <div class="lbl">ALLOWED</div>
            <q-chip
              v-for="h in allow"
              :key="h"
              dense
              dark
              removable
              color="teal-9"
              @remove="allow = allow.filter((x) => x !== h)"
            >
              {{ h }}
            </q-chip>
            <q-input v-model="addAllow" dense dark outlined placeholder="add a site" @keydown.enter.prevent="add('allow')" />
          </div>
          <div>
            <div class="lbl">BLOCKED</div>
            <q-chip
              v-for="h in deny"
              :key="h"
              dense
              dark
              removable
              color="red-10"
              @remove="deny = deny.filter((x) => x !== h)"
            >
              {{ h }}
            </q-chip>
            <q-input v-model="addDeny" dense dark outlined placeholder="block a site" @keydown.enter.prevent="add('deny')" />
          </div>
        </div>
        <div class="pages row items-center q-gutter-sm">
          <span>Web pages per shift</span>
          <q-input
            :model-value="pages ?? ''"
            dense
            dark
            outlined
            type="number"
            min="0"
            style="width: 90px"
            placeholder="default"
            @update:model-value="(v) => (pages = v === '' || v === null ? null : Math.max(0, Number(v)))"
          />
          <span class="muted">0 keeps this board off the web</span>
        </div>
        <div v-if="sites.length" class="read">
          <div class="lbl">PAGES PAWN READ FOR THIS BOARD</div>
          <div v-for="s in sites" :key="s.host" class="site">
            <span class="h">{{ s.host }}</span>
            <span class="n">{{ s.cited }} used · {{ s.read }} read<template v-if="s.refused"> · {{ s.refused }} skipped</template></span>
            <span class="muted">{{ s.at ? relativeTime(s.at) : "" }}</span>
            <q-btn
              v-if="!deny.includes(s.host)"
              flat
              dense
              no-caps
              size="sm"
              label="Block"
              @click="deny = [...deny, s.host]"
            />
          </div>
        </div>
      </q-card-section>
      <q-card-actions align="between">
        <q-btn
          flat
          no-caps
          icon="filter_alt"
          label="Only these sources from now on"
          :disable="busy || !onWall.length"
          @click="onlyThese"
        >
          <q-tooltip>
            {{ onWall.length ? `Allow only ${onWall.join(", ")}: the sites whose pages are on the wall` : "No web evidence on the wall yet" }}
          </q-tooltip>
        </q-btn>
        <q-btn unelevated no-caps color="primary" label="Save" :loading="busy" @click="save" />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.sources-card {
  width: 560px;
  max-width: 95vw;
  background: #0b0f14;
  border: 1px solid rgba(92, 225, 255, 0.3);
}
.hint,
.muted {
  color: rgba(220, 230, 240, 0.55);
  font-size: 12px;
}
.hint {
  margin-bottom: 8px;
}
.lists {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin: 10px 0;
}
.lbl {
  font-family: var(--pawn-mono, monospace);
  font-size: 10px;
  letter-spacing: 0.1em;
  color: #8fa3b8;
  margin-bottom: 4px;
}
.pages {
  font-size: 12.5px;
  margin: 6px 0 10px;
}
.read {
  border-top: 1px solid rgba(92, 225, 255, 0.15);
  padding-top: 8px;
}
.site {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 12.5px;
}
.site .h {
  color: #7ab8ff;
  min-width: 160px;
}
.site .n {
  color: rgba(220, 230, 240, 0.75);
}
</style>
