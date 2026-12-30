<script setup lang="ts">
// Dead drops: every public link, what state it is in, and how to kill it.
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { copyToClipboard, Notify } from "quasar";
import { api, type Share, type ShareAccess, type ShareLink } from "@/api";
import { confirmAction } from "@/lib/dialogs";
import { notifyError } from "@/lib/errors";
import { fullLink, lifeLeft, remainingLabel, TTL_OPTIONS, ttlMs } from "@/lib/shareText";
import SegmentedControl from "@/components/SegmentedControl.vue";
import { useSharesStore } from "@/stores/shares";
import { openInbox, openTarget } from "@/router";

const store = useSharesStore();
const show = ref<"live" | "auto" | "dead">("live");
const now = ref(Date.now());
const logOf = ref<Share | null>(null);
const log = ref<ShareAccess[]>([]);
/** A reissued link or a new password, shown once. */
const secret = ref<{ label: string; value: string } | null>(null);

const isLive = (s: Share): boolean => s.state === "active" || s.state === "locked";
/** Made by Pawn for a notification: listed apart so they do not bury yours. */
const isAuto = (s: Share): boolean => s.options.origin === "notify";
const viewOf = (s: Share): "live" | "auto" | "dead" => (!isLive(s) ? "dead" : isAuto(s) ? "auto" : "live");
const rows = computed(() => store.shares.filter((s) => viewOf(s) === show.value));
const EMPTY = { live: "live", auto: "notification", dead: "dead" } as const;
const views = computed(() => [
  { value: "live" as const, label: "Live", count: store.live.filter((s) => !isAuto(s)).length },
  { value: "auto" as const, label: "Notifications", count: store.live.filter(isAuto).length },
  { value: "dead" as const, label: "Dead" },
]);
const extensions = computed(() =>
  TTL_OPTIONS.filter((o) => ttlMs(o.value) <= (ttlMs(store.settings?.max_ttl ?? "90d") || Infinity)),
);

const KIND_ICON = { chat: "forum", file: "description", library: "local_library", session: "graphic_eq", item: "inbox" } as const;

const reload = (): Promise<void> =>
  store.refresh().catch((e) => {
    notifyError(e, "Could not load shares");
  });

let tick: ReturnType<typeof setInterval>;
let ticks = 0;
onMounted(() => {
  void reload();
  tick = setInterval(() => {
    now.value = Date.now();
    if (++ticks % 30 === 0) void reload();
  }, 1000);
});
onBeforeUnmount(() => clearInterval(tick));

async function act(fn: () => Promise<unknown>, what: string): Promise<void> {
  try {
    await fn();
    await reload();
  } catch (e) {
    notifyError(e, what);
  }
}

const revoke = (s: Share): Promise<void> => act(() => api().revokeShare(s.id), "Could not revoke");

async function burnAll(): Promise<void> {
  if (await confirmAction("Burn all drops", "Revoke every live link, notifications included? Recipients lose access at once.", "Burn all"))
    await act(() => api().revokeAllShares(), "Could not revoke");
}

async function reissue(s: Share): Promise<void> {
  if (!(await confirmAction("New link", "The current link stops working. Continue?", "New link"))) return;
  await act(async () => {
    const res: ShareLink = await api().reissueShare(s.id);
    secret.value = { label: "New link", value: fullLink(res) };
  }, "Could not reissue");
}

async function newPassword(s: Share): Promise<void> {
  await act(async () => {
    const res = await api().patchShare(s.id, { password_mode: "generate" });
    if (res.password) secret.value = { label: "New password", value: res.password };
  }, "Could not change the password");
}

async function showLog(s: Share): Promise<void> {
  try {
    log.value = await api().shareAccess(s.id);
    logOf.value = s;
  } catch (e) {
    notifyError(e, "Could not load the log");
  }
}

function copy(text: string): void {
  void copyToClipboard(text).then(() => Notify.create({ message: "Copied", position: "bottom-right", timeout: 1500 }));
}

function openSource(s: Share): void {
  if (s.kind === "library") openTarget("library", "main", { pin: true });
  else if (s.kind === "item") openInbox({}, s.ref);
  else openTarget(s.kind, s.ref, { pin: true });
}
</script>

<template>
  <div class="drops column no-wrap">
    <header class="drops__bar">
      <span class="drops__title">DEAD DROPS</span>
      <SegmentedControl v-model="show" :options="views" size="sm" aria-label="Which drops" />
      <div class="col" />
      <q-btn flat dense round size="sm" icon="refresh" aria-label="Reload" @click="reload" />
      <q-btn outline dense no-caps size="sm" class="drops__burn" icon="local_fire_department" label="Burn all" :disable="!store.live.length" @click="burnAll" />
    </header>

    <div v-if="!store.enabled" class="pawn-banner warn drops__off">
      Sharing is off. Turn on <b>Allow sharing</b> in Settings → Sharing. Existing links do not work while it is off.
    </div>

    <div class="col pawn-scroll drops__list">
      <div v-if="!rows.length" class="drops__empty">&gt; no {{ EMPTY[show] }} drops<span class="drops__caret">_</span></div>
      <article v-for="s in rows" :key="s.id" :class="['drop pawn-tile', `drop--${s.state}`, { 'drop--open': !s.has_password }]">
        <q-icon :name="KIND_ICON[s.kind]" size="20px" class="drop__icon" />
        <div class="drop__main">
          <a href="#" class="drop__title ellipsis" @click.prevent="openSource(s)">{{ s.title }}</a>
          <div class="drop__meta">
            <span :class="['pawn-status', { info: s.mode === 'live', busy: s.mode === 'live' && s.state === 'active' }]">{{ s.mode }}</span>
            <span :class="['pawn-status', { warn: !s.has_password }]">{{ s.has_password ? "password" : "no password" }}</span>
            <span v-if="s.state === 'locked'" class="pawn-status danger">locked</span>
            <span>{{ remainingLabel(s, now) }}</span>
            <span>{{ s.opens }}{{ s.max_opens ? ` / ${s.max_opens}` : "" }} opens</span>
            <span v-if="s.failed_total">{{ s.failed_total }} wrong passwords</span>
          </div>
          <div v-if="isLive(s) && lifeLeft(s, now) !== null" class="drop__fuse" aria-hidden="true">
            <span :style="{ width: `${lifeLeft(s, now)}%` }" />
          </div>
        </div>
        <q-btn flat dense round size="sm" icon="history" aria-label="Access log" @click="showLog(s)">
          <q-tooltip>Who opened it</q-tooltip>
        </q-btn>
        <template v-if="isLive(s)">
          <q-btn flat dense round size="sm" icon="more_vert" aria-label="More">
            <q-menu auto-close>
              <q-list dense style="min-width: 220px">
                <q-item v-if="s.state === 'locked'" clickable @click="act(() => api().patchShare(s.id, { unlock: true }), 'Could not unlock')">
                  <q-item-section>Unlock</q-item-section>
                </q-item>
                <q-item v-for="o in extensions" :key="o.value" clickable @click="act(() => api().patchShare(s.id, { ttl: o.value }), 'Could not change the expiry')">
                  <q-item-section>Expire in {{ o.label }}</q-item-section>
                </q-item>
                <q-separator />
                <q-item clickable @click="act(() => api().patchShare(s.id, { mode: s.mode === 'live' ? 'frozen' : 'live' }), 'Could not switch')">
                  <q-item-section>{{ s.mode === "live" ? "Freeze as it is now" : "Make it live" }}</q-item-section>
                </q-item>
                <q-item clickable @click="newPassword(s)"><q-item-section>New password</q-item-section></q-item>
                <q-item clickable @click="reissue(s)"><q-item-section>New link</q-item-section></q-item>
              </q-list>
            </q-menu>
          </q-btn>
          <q-btn flat dense round size="sm" icon="local_fire_department" class="drop__kill" aria-label="Revoke" @click="revoke(s)">
            <q-tooltip>Revoke now</q-tooltip>
          </q-btn>
        </template>
      </article>
    </div>

    <q-dialog :model-value="!!logOf" @update:model-value="logOf = null">
      <q-card style="width: 620px; max-width: 96vw">
        <q-card-section class="drops__dhead">
          <div class="sub-label">Access log</div>
          <div class="ellipsis">{{ logOf?.title }}</div>
        </q-card-section>
        <q-card-section class="drops__log pawn-scroll">
          <div v-if="!log.length" class="drops__empty">&gt; nobody yet<span class="drops__caret">_</span></div>
          <div v-for="(e, i) in log" :key="i" class="drops__entry">
            <span>{{ new Date(e.at).toLocaleString() }}</span>
            <span :class="{ 'drops__bad': e.outcome !== 'opened' }">{{ e.outcome }}</span>
            <span>{{ e.ip }}</span>
            <span class="ellipsis text-muted" :title="e.user_agent">{{ e.user_agent }}</span>
          </div>
        </q-card-section>
      </q-card>
    </q-dialog>

    <q-dialog :model-value="!!secret" @update:model-value="secret = null">
      <q-card v-if="secret" style="width: 560px; max-width: 96vw">
        <q-card-section class="drops__dhead">
          <div class="sub-label">{{ secret.label }}</div>
          <div>Shown only now. Copy it before you close this.</div>
        </q-card-section>
        <q-card-section>
          <q-input :model-value="secret.value" readonly outlined dense :aria-label="secret.label" class="drops__secret">
            <template #append>
              <q-btn flat dense round size="sm" icon="content_copy" aria-label="Copy" @click="copy(secret!.value)" />
            </template>
          </q-input>
        </q-card-section>
      </q-card>
    </q-dialog>
  </div>
</template>

<style scoped>
.drops {
  height: 100%;
}
.drops__bar {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  padding: 6px 12px;
  border-bottom: 1px solid var(--pawn-border);
}
.drops__title {
  font: 600 12px var(--pawn-mono);
  letter-spacing: 0.16em;
  color: var(--pawn-neon, var(--q-primary));
}
.drops__burn,
.drop__kill {
  color: var(--pawn-danger);
}
.drops__off {
  padding: 8px 14px;
  font-size: 13px;
}
.drops__list {
  overflow-y: auto;
  padding: 10px 12px 24px;
}
.drops__empty {
  padding: 12px 4px;
  font: 12px var(--pawn-mono);
  color: var(--pawn-muted);
}
.drops__caret {
  animation: drops-blink 1s steps(1) infinite;
}
.drop {
  --tile-tone: var(--pawn-info);
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 10px 8px 12px;
  margin-bottom: 8px;
  border: 1px solid var(--pawn-border);
  border-left: 3px solid var(--tile-tone);
  border-radius: 6px;
  background: var(--pawn-card);
}
.drop--open {
  --tile-tone: var(--pawn-warn);
}
.drop--locked {
  --tile-tone: var(--pawn-danger);
}
.drop--revoked,
.drop--expired,
.drop--burnt {
  --tile-tone: var(--pawn-muted);
  opacity: 0.6;
}
.drop__icon {
  color: var(--tile-tone);
}
.drop__main {
  flex: 1;
  min-width: 0;
}
.drop__title {
  display: block;
  color: inherit;
  font-weight: 500;
  text-decoration: none;
}
.drop__title:hover {
  color: var(--pawn-neon, var(--q-primary));
}
.drop__meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 8px;
  margin-top: 3px;
  font: 11px var(--pawn-mono);
  color: var(--pawn-muted);
}
/* What is left of the link's lifetime. */
.drop__fuse {
  height: 3px;
  margin-top: 7px;
  background: var(--pawn-chip);
}
.drop__fuse span {
  display: block;
  height: 100%;
  background: var(--tile-tone);
}
.drops__dhead {
  padding-bottom: 8px;
  border-bottom: 1px solid var(--pawn-border);
}
.drops__secret :deep(input) {
  font-family: var(--pawn-mono);
  color: var(--pawn-neon, inherit);
}
.drops__log {
  max-height: 60vh;
  overflow: auto;
}
.drops__entry {
  display: grid;
  grid-template-columns: auto auto auto 1fr;
  gap: 12px;
  font: 12px var(--pawn-mono);
  padding: 3px 0;
}
.drops__bad {
  color: var(--pawn-danger);
}
@keyframes drops-blink {
  50% {
    opacity: 0;
  }
}
@media (prefers-reduced-motion: reduce) {
  .drops__caret {
    animation: none;
  }
}

/* ── Cyberpunk: lit title, segmented fuse, notched burn key ── */
body.pawn-skin-cyberpunk .drops__title::before {
  content: "//";
  margin-right: 6px;
  color: var(--pawn-hot);
}
body.pawn-skin-cyberpunk.body--dark .drops__title {
  text-shadow: 0 0 8px color-mix(in srgb, var(--pawn-neon) 60%, transparent);
}
body.pawn-skin-cyberpunk .drops__burn {
  font-family: var(--pawn-mono);
  text-transform: uppercase;
  letter-spacing: 0.08em;
}
body.pawn-skin-cyberpunk .drops__burn:not(.disabled):hover {
  background: color-mix(in srgb, var(--pawn-danger) 14%, transparent);
}
body.pawn-skin-cyberpunk .drop__fuse {
  background: repeating-linear-gradient(90deg, var(--pawn-chip) 0 5px, transparent 5px 7px);
}
body.pawn-skin-cyberpunk .drop__fuse span {
  background: repeating-linear-gradient(90deg, var(--tile-tone) 0 5px, transparent 5px 7px);
}
body.pawn-skin-cyberpunk.body--dark .drop__fuse span {
  filter: drop-shadow(0 0 4px var(--tile-tone));
}
</style>
