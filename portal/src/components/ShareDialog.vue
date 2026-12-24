<script setup lang="ts">
// Make a public link to one thing. Safe choices are preselected: it expires,
// it has a password and it is frozen. Nothing is created until "Create link",
// and the preview renders exactly what the recipient will get.
import { computed, ref, watch } from "vue";
import { copyToClipboard, Notify, useQuasar } from "quasar";
import { api, type PasswordMode, type ShareDoc, type ShareLink, type ShareMode } from "@/api";
import { shareRequest } from "@/lib/share";
import { fullLink, remainingLabel, ttlChoices } from "@/lib/shareText";
import { useSharesStore } from "@/stores/shares";
import { notifyError } from "@/lib/errors";
import { openShares } from "@/router";
import SegmentedControl from "@/components/SegmentedControl.vue";
import ShareDocView from "@/share/ShareDocView.vue";

const $q = useQuasar();
const store = useSharesStore();

const ttl = ref("7d");
const mode = ref<ShareMode>("frozen");
const passwordMode = ref<PasswordMode>("generate");
const password = ref("");
const burn = ref<number | null>(null);
const anonymize = ref(false);
const preview = ref<{ doc: ShareDoc; warnings: string[] } | null>(null);
const problem = ref("");
const busy = ref(false);
const result = ref<ShareLink | null>(null);

const open = computed({
  get: () => shareRequest.value !== null,
  set: (v: boolean) => {
    if (!v) shareRequest.value = null;
  },
});
const existing = computed(() =>
  shareRequest.value ? store.activeFor(shareRequest.value.kind, shareRequest.value.ref) : [],
);
const ttls = computed(() => {
  const s = store.settings;
  return ttlChoices(s?.default_ttl ?? "7d", s?.max_ttl ?? "90d", s?.allow_no_expiry ?? false);
});
const PASSWORDS: { value: PasswordMode; label: string }[] = [
  { value: "generate", label: "Generate" },
  { value: "custom", label: "My own" },
  { value: "none", label: "Off" },
];
const MODES: { value: ShareMode; label: string; icon: string }[] = [
  { value: "frozen", label: "Frozen", icon: "ac_unit" },
  { value: "live", label: "Live", icon: "sensors" },
];
const link = computed(() => (result.value ? fullLink(result.value) : ""));
const ready = computed(
  () => !!preview.value && !busy.value && (passwordMode.value !== "custom" || password.value.length >= 8),
);

async function loadPreview(): Promise<void> {
  const req = shareRequest.value;
  if (!req) return;
  preview.value = null;
  problem.value = "";
  try {
    const res = await api().previewShare({ kind: req.kind, ref: req.ref, anonymize: anonymize.value });
    if (shareRequest.value === req) preview.value = res;
  } catch (e) {
    if (shareRequest.value === req) problem.value = e instanceof Error ? e.message : String(e);
  }
}

watch(shareRequest, (req) => {
  if (!req) return;
  result.value = null;
  password.value = "";
  burn.value = null;
  anonymize.value = false;
  mode.value = "frozen";
  ttl.value = store.settings?.default_ttl ?? "7d";
  passwordMode.value = store.settings?.default_password === false ? "none" : "generate";
  void loadPreview();
  void store.refresh().catch(() => undefined);
});

async function create(): Promise<void> {
  const req = shareRequest.value;
  if (!req) return;
  busy.value = true;
  try {
    result.value = await api().createShare({
      kind: req.kind,
      ref: req.ref,
      anonymize: anonymize.value,
      ttl: ttl.value,
      mode: mode.value,
      password_mode: passwordMode.value,
      password: passwordMode.value === "custom" ? password.value : undefined,
      max_opens: burn.value || null,
    });
    password.value = "";
    await store.refresh();
  } catch (e) {
    notifyError(e, "Could not create the link");
  } finally {
    busy.value = false;
  }
}

function copy(text: string, what: string): void {
  copyToClipboard(text)
    .then(() => Notify.create({ message: `${what} copied`, position: "bottom-right", timeout: 1800 }))
    .catch(() => notifyError(new Error("Clipboard unavailable"), "Copy failed"));
}

function manage(): void {
  open.value = false;
  openShares();
}
</script>

<template>
  <q-dialog v-model="open" :maximized="$q.screen.lt.sm">
    <q-card v-if="shareRequest" class="drop-dlg">
      <q-card-section class="drop-dlg__head">
        <q-icon name="vpn_key" size="18px" class="page-icon drop-dlg__key" />
        <div class="col ellipsis">
          <div class="sub-label drop-dlg__kicker">Dead drop</div>
          <div class="ellipsis text-subtitle1">{{ shareRequest.title }}</div>
        </div>
        <q-btn v-close-popup flat dense round size="sm" icon="close" aria-label="Close" />
      </q-card-section>

      <!-- the link, shown once -->
      <q-card-section v-if="result" class="column q-gutter-sm">
        <div class="text-body2">
          Link ready. It is shown <b>only now</b>: Pawn keeps a fingerprint, not the link.
        </div>
        <q-input :model-value="link" readonly outlined dense label="Link" class="drop-dlg__mono">
          <template #append>
            <q-btn flat dense round size="sm" icon="content_copy" aria-label="Copy link" @click="copy(link, 'Link')" />
          </template>
        </q-input>
        <q-input v-if="result.password" :model-value="result.password" readonly outlined dense label="Password" class="drop-dlg__mono">
          <template #append>
            <q-btn flat dense round size="sm" icon="content_copy" aria-label="Copy password" @click="copy(result.password!, 'Password')" />
          </template>
        </q-input>
        <div v-if="result.password" class="text-caption text-muted">
          Send the password on a different channel than the link.
        </div>
        <div class="drop-dlg__facts">
          <span :class="['pawn-status', { info: result.share.mode === 'live', busy: result.share.mode === 'live' }]">{{ result.share.mode }}</span>
          <span v-if="!result.password && !result.share.has_password" class="pawn-status warn">no password</span>
          <span>{{ remainingLabel(result.share) }}</span>
        </div>
        <div class="row justify-end q-gutter-sm">
          <q-btn flat no-caps label="Manage drops" @click="manage" />
          <q-btn v-close-popup unelevated no-caps color="primary" class="drop-dlg__go" label="Done" />
        </div>
      </q-card-section>

      <q-card-section v-else class="column q-gutter-md drop-dlg__body">
        <div v-if="existing.length" class="pawn-banner drop-dlg__note">
          Already shared with {{ existing.length }} live link{{ existing.length > 1 ? "s" : "" }}.
          <a href="#" @click.prevent="manage">Manage</a>
        </div>

        <div>
          <div class="sub-label drop-dlg__label">Expires after</div>
          <SegmentedControl v-model="ttl" :options="ttls" aria-label="Expires after" />
        </div>

        <div>
          <div class="sub-label drop-dlg__label">Password</div>
          <SegmentedControl v-model="passwordMode" :options="PASSWORDS" aria-label="Password" />
          <q-input
            v-if="passwordMode === 'custom'"
            v-model="password"
            class="q-mt-sm"
            outlined
            dense
            type="password"
            autocomplete="new-password"
            label="At least 8 characters"
          />
          <div v-if="passwordMode === 'none'" class="pawn-banner warn drop-dlg__note q-mt-sm">
            Anyone who gets the link can read this.
          </div>
        </div>

        <div>
          <div class="sub-label drop-dlg__label">When the original changes</div>
          <SegmentedControl v-model="mode" :options="MODES" aria-label="When the original changes" />
          <div class="text-caption text-muted q-mt-xs">
            {{
              mode === "live"
                ? "Whatever you add later is visible to the recipient until the link ends."
                : "The recipient keeps seeing it as it is now."
            }}
          </div>
        </div>

        <div class="drop-dlg__row">
          <q-input v-model.number="burn" outlined dense type="number" min="1" label="Burn after N opens" clearable class="drop-dlg__burn" />
          <q-toggle v-if="shareRequest.kind === 'session'" v-model="anonymize" label="Hide speaker names" @update:model-value="loadPreview" />
        </div>

        <div>
          <div class="sub-label drop-dlg__label">The recipient will see</div>
          <div v-if="problem" class="pawn-banner danger drop-dlg__note">{{ problem }}</div>
          <template v-else-if="preview">
            <div v-for="w in preview.warnings" :key="w" class="pawn-banner warn drop-dlg__note q-mb-sm">
              <q-icon name="warning" /> {{ w }}
            </div>
            <div :class="['dd', 'pawn-scroll', 'drop-dlg__preview', { 'dd-light': !$q.dark.isActive }]">
              <h3 class="dd-title drop-dlg__ptitle">{{ preview.doc.title }}</h3>
              <ShareDocView :doc="preview.doc" />
            </div>
          </template>
          <q-spinner-dots v-else size="24px" />
        </div>
      </q-card-section>

      <q-card-actions v-if="!result" align="right">
        <q-btn v-close-popup flat no-caps label="Cancel" />
        <q-btn unelevated no-caps color="primary" icon="vpn_key" class="drop-dlg__go" label="Create link" :disable="!ready" :loading="busy" @click="create" />
      </q-card-actions>
    </q-card>
  </q-dialog>
</template>

<style scoped>
.drop-dlg {
  width: 640px;
  max-width: 96vw;
  display: flex;
  flex-direction: column;
  flex-wrap: nowrap;
  border: 1px solid var(--pawn-border);
}
.drop-dlg__head {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 16px;
  border-bottom: 1px solid var(--pawn-border);
}
.drop-dlg__key {
  box-sizing: content-box;
  padding: 7px;
  border-radius: 6px;
  background: var(--pawn-chip);
  color: var(--pawn-neon, var(--q-primary));
}
.drop-dlg__kicker,
.drop-dlg__label {
  padding: 0;
  margin: 0 0 6px;
}
.drop-dlg__kicker {
  margin-bottom: 1px;
}
.drop-dlg__body {
  flex-wrap: nowrap;
  overflow-y: auto;
}
.drop-dlg__note {
  padding: 7px 12px;
  font-size: 13px;
}
.drop-dlg__note a {
  color: var(--pawn-neon, var(--q-primary));
}
.drop-dlg__row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 12px;
}
.drop-dlg__burn {
  width: 220px;
}
.drop-dlg__facts {
  display: flex;
  align-items: center;
  gap: 8px;
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
}
.drop-dlg__preview {
  max-height: 280px;
  overflow: auto;
  padding: 12px 14px;
  border: 1px solid var(--pawn-border);
  background: var(--dd-bg);
}
.drop-dlg__ptitle {
  margin: 0 0 10px;
  font-size: 16px;
}
.drop-dlg__mono :deep(input) {
  font-family: var(--pawn-mono);
  color: var(--pawn-neon, inherit);
}

/* ── Cyberpunk: lit head, notched key button ── */
body.pawn-skin-cyberpunk .drop-dlg__head {
  background: color-mix(in srgb, var(--pawn-neon) 7%, transparent);
}
body.pawn-skin-cyberpunk .drop-dlg__go {
  border-radius: 0;
  font-family: var(--pawn-mono);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  clip-path: polygon(8px 0, 100% 0, 100% calc(100% - 8px), calc(100% - 8px) 100%, 0 100%, 0 8px);
}
</style>
